import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from graphframes import GraphFrame
from pyspark.sql import SparkSession, functions as F


CONTROL_LOCATIONS = ["москва", "moscow", "москва, россия", "moscow, russia",
                     "russia, moscow", "россия, москва"]


def read_csv(spark, path):
    return spark.read.options(header=True, escape='"', mode="FAILFAST").csv(path)


def profile_region(spark, location):
    # Названия стран берём из стандартных локалей Java, доступных в Spark.
    locale = spark.sparkContext._jvm.java.util.Locale
    languages = [locale.forLanguageTag(tag) for tag in ("en", "ru", "es", "de", "it", "ar", "uk", "nl")]
    russian = {"рф", "ru", "rus", "российская федерация", "russian federation"}
    foreign = {"сша", "us", "usa", "u.s.a", "u.s.a.", "the us", "uk", "england"}
    for code in locale.getISOCountries():
        country = locale.forLanguageTag("und-" + code)
        names = russian if code == "RU" else foreign
        names.update(country.getDisplayCountry(lang).lower() for lang in languages)

    moscow = ["москва", "moscow", "мск", "msk", "мsk", "moscow city", "moscow-city"]
    parts = F.split(location, r"\s*[,;/–—]\s*|\s+-\s+")
    has_russia = F.exists(parts, lambda part: part.isin(sorted(russian)))
    has_foreign = F.exists(parts, lambda part: part.isin(sorted(foreign)))
    has_moscow = F.exists(parts, lambda part: part.isin(moscow))
    only_moscow_or_russia = F.forall(parts, lambda part: part.isin(moscow + sorted(russian)))
    return (F.when(has_foreign & (has_russia | has_moscow), "unknown")
            .when(has_moscow & only_moscow_or_russia, "moscow")
            .when(has_russia, "russia")
            .when(has_foreign, "foreign")
            .otherwise("unknown"))


def load_profiles(spark):
    profiles = read_csv(spark, "tweets/ira_users_csv_hashed").select(
        F.col("userid").alias("id"),
        F.lower(F.trim(F.regexp_replace(F.coalesce("user_reported_location", F.lit("")),
                                        r"\s+", " "))).alias("location"),
    )
    # Отделяем правила географии от итеративного плана GraphFrames.
    profiles = profiles.withColumn("region", profile_region(spark, F.col("location"))).checkpoint()
    assert profiles.count() == profiles.select("id").distinct().count() == 3836
    assert profiles.filter("id is null OR region is null").count() == 0
    return profiles


def count_contacts(tweets):
    # В CSV массив упоминаний записан без кавычек вокруг хешированных ID.
    mentions = F.split(F.regexp_replace(F.coalesce("user_mentions", F.lit("")),
                                        r"[\[\]\s]", ""), ",")
    recipients = F.concat(mentions, F.array("in_reply_to_userid", "retweet_userid"))
    events = tweets.select("tweetid", F.col("userid").alias("src"),
                           F.explode(F.array_distinct(recipients)).alias("dst"))
    events = events.filter("dst <> '' AND src <> dst").dropDuplicates(["tweetid", "dst"])
    return events.groupBy("src", "dst").agg(F.count("*").alias("contacts"))


def group_edges(vertices, contacts):
    source_ids = vertices.select(F.col("id").alias("src"))
    target_ids = vertices.select(F.col("id").alias("dst"))
    pairs = contacts.join(F.broadcast(source_ids), "src", "left_semi").join(
        F.broadcast(target_ids), "dst", "left_semi")
    return pairs.select(F.least("src", "dst").alias("src"),
                        F.greatest("src", "dst").alias("dst")).distinct()


def analyze_group(label, profiles, contacts):
    vertices = profiles.select("id")
    edges = group_edges(vertices, contacts).cache()
    edge_count = edges.count()
    components = GraphFrame(vertices, edges).connectedComponents()
    sizes = components.groupBy("component").count()
    stats = sizes.agg(
        F.sum("count").alias("users"), F.count("*").alias("components"),
        F.count(F.when(F.col("count") == 1, 1)).alias("isolated"),
        F.max("count").alias("largest"),
    ).first()
    total, size = stats.users or 0, stats.largest or 0
    assert total == vertices.count()
    largest = sizes.filter(F.col("count") == size).select("component")
    groups = {}
    for row in components.join(largest, "component").select("component", "id").collect():
        groups.setdefault(row.component, []).append(row.id)
    components.unpersist()
    edges.unpersist()
    summary = dict(group=label, users=total, edges=edge_count, components=stats.components,
                   isolated=stats.isolated, largest=size,
                   largest_pct=round(100 * size / total, 2) if total else None)
    members, ratios = [], []
    for ids in sorted(sorted(ids) for ids in groups.values()):
        key = ids[0]  # Стабильная метка для экспорта при равенстве размеров.
        members.extend(dict(group=label, component=key, userid=uid) for uid in ids)
        member_ids = vertices.sparkSession.createDataFrame([(uid,) for uid in ids], ["id"])
        outgoing = contacts.join(F.broadcast(member_ids.withColumnRenamed("id", "src")), "src")
        marked = member_ids.select(F.col("id").alias("dst"), F.lit(True).alias("inside"))
        row = outgoing.join(F.broadcast(marked), "dst", "left").agg(
            F.sum("contacts").alias("total"),
            F.sum(F.when(F.col("inside"), F.col("contacts")).otherwise(0)).alias("internal"),
        ).first()
        denominator, numerator = row.total or 0, row.internal or 0
        ratios.append(dict(group=label, component=key, internal=numerator, outgoing=denominator,
                           internal_pct=round(100 * numerator / denominator, 2) if denominator else None))
    return summary, members, ratios


def check_example(spark):
    vertices = spark.createDataFrame([(x,) for x in "ABCD"], ["id"])
    pairs = spark.createDataFrame([("A", "B"), ("C", "B"), ("C", "X"), ("X", "D")],
                                  ["src", "dst"])
    components = GraphFrame(vertices, group_edges(vertices, pairs)).connectedComponents()
    labels = {row.id: row.component for row in components.collect()}
    assert labels["A"] == labels["B"] == labels["C"] != labels["D"]
    components.unpersist()


def check_contact_share(spark):
    tweets = spark.createDataFrame(
        [("1", "A", "[B]", "B", None), ("2", "A", None, None, "X")],
        "tweetid string, userid string, user_mentions string, retweet_userid string, in_reply_to_userid string",
    )
    profiles = spark.createDataFrame([("A",), ("B",)], ["id"])
    _, members, ratios = analyze_group("example", profiles, count_contacts(tweets))
    assert {row["userid"] for row in members} == {"A", "B"}, members
    ratio, = ratios
    assert (ratio["internal"], ratio["outgoing"], ratio["internal_pct"]) == (1, 2, 50.0), ratio


def export(name, rows):
    path = Path("results") / name
    with path.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    path.with_suffix(".tmp").replace(path)


def main(spark):
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir("/tmp")
    profiles = load_profiles(spark)
    check_example(spark)
    check_contact_share(spark)
    profiles.groupBy("region").count().orderBy("region").show()
    tweets = read_csv(spark, "tweets/ira_tweets_csv_hashed.csv")
    assert tweets.count() == 9041308

    with TemporaryDirectory() as work:
        pair_path = f"{work}/contacts"
        count_contacts(tweets).write.parquet(pair_path)
        contacts = spark.read.parquet(pair_path).cache()
        control = profiles.filter(F.col("location").isin(CONTROL_LOCATIONS))
        check, _, _ = analyze_group("control", control, contacts)
        assert [check[k] for k in ("users", "edges", "components", "largest", "isolated")] == [
            310, 7622, 10, 301, 9], check
        print("Контрольный московский срез:", check, flush=True)

        summaries, members, ratios = [], [], []
        for label, regions in [("Москва", ["moscow"]), ("Россия", ["moscow", "russia"]),
                               ("Зарубежье", ["foreign"])]:
            summary, people, shares = analyze_group(label, profiles.filter(F.col("region").isin(regions)), contacts)
            summaries.append(summary)
            members.extend(people)
            ratios.extend(shares)
        Path("results").mkdir(exist_ok=True)
        for name, rows in [("summary.csv", summaries), ("largest_members.csv", members),
                           ("internal_contacts.csv", ratios)]:
            export(name, rows)
        for rows in (summaries, ratios):
            print("\t".join(rows[0]))
            for row in rows:
                print("\t".join(map(str, row.values())))
        contacts.unpersist()


if __name__ == "__main__":
    session = (SparkSession.builder.appName("Twitter GraphFrames")
               .config("spark.sql.shuffle.partitions", "24").getOrCreate())
    try:
        main(session)
    finally:
        session.stop()

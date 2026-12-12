import csv
from pathlib import Path

from graphframes import GraphFrame
from pyspark.sql import SparkSession, functions as F

from geography import get_region, normalize


def read_csv(spark, path):
    return spark.read.csv(path, header=True, escape='"', mode="FAILFAST")


def load_profiles(spark):
    normalize_location = F.udf(normalize, "string")
    find_region = F.udf(get_region, "string")
    profiles = (
        read_csv(spark, "tweets/ira_users_csv_hashed")
        .selectExpr("userid AS id", "coalesce(user_reported_location, '') AS raw_location")
        .withColumn("location", normalize_location("raw_location"))
        .withColumn("region", find_region("location"))
        .cache()
    )
    assert profiles.groupBy("id").count().filter("count > 1").first() is None
    return profiles


def load_replies(spark):
    return (
        read_csv(spark, "tweets/ira_tweets_csv_hashed.csv")
        .selectExpr("tweetid", "userid AS src", "in_reply_to_userid AS dst")
        .filter("dst IS NOT NULL AND src != dst")
        .dropDuplicates(["tweetid"])
        .select("src", "dst")
        .cache()
    )


def reply_counts(members, replies):
    authors = members.selectExpr("userid AS src", "component")
    targets = members.selectExpr("userid AS dst", "component", "true AS inside")
    return (
        authors.join(replies, "src", "left")
        .join(targets, ["component", "dst"], "left")
        .groupBy("component")
        .agg(F.count("inside").alias("internal"), F.count("dst").alias("outgoing"))
        .orderBy("component")
        .collect()
    )


def analyze_group(name, vertices, replies):
    edges = (
        replies.join(vertices.selectExpr("id AS src"), "src", "left_semi")
        .join(vertices.selectExpr("id AS dst"), "dst", "left_semi")
        .selectExpr("least(src, dst) AS src", "greatest(src, dst) AS dst")
        .distinct()
        .cache()
    )
    components = GraphFrame(vertices, edges).connectedComponents()
    sizes = components.groupBy("component").agg(
        F.count("*").alias("size"),
        F.min("id").alias("label"),
    )
    users, component_count, isolated, largest = sizes.selectExpr(
        "coalesce(sum(size), 0)",
        "count(*)",
        "count_if(size = 1)",
        "coalesce(max(size), 0)",
    ).first()
    assert users == vertices.count()
    print(f"{name}: в крупнейшей компоненте {largest} из {users} пользователей")

    selected = sizes.filter(F.col("size") == largest)
    members = (
        components.join(selected, "component")
        .selectExpr("label AS component", "id AS userid")
        .cache()
    )
    people = [(name, component, uid) for component, uid in members.orderBy("component", "userid").collect()]
    shares = []
    for component, internal, outgoing in reply_counts(members, replies):
        assert 0 <= internal <= outgoing
        share = round(100 * internal / outgoing, 2) if outgoing else None
        shares.append((name, component, internal, outgoing, share))

    percent = round(100 * largest / users, 2) if users else None
    summary = (name, users, edges.count(), component_count, isolated, largest, percent)
    members.unpersist()
    components.unpersist()
    edges.unpersist()
    return summary, people, shares


def save_csv(name, rows):
    path = Path("results") / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)
    temp.replace(path)


def main(spark):
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir("/tmp")

    profiles = load_profiles(spark)
    replies = load_replies(spark)

    groups = {
        "Москва": "region = 'moscow'",
        "Россия": "region IN ('moscow', 'russia')",
        "Зарубежье": "region = 'foreign'",
    }

    summaries = [("group", "users", "edges", "components", "isolated", "largest", "largest_pct")]
    members = [("group", "component", "userid")]
    shares = [("group", "component", "internal", "outgoing", "internal_pct")]

    for name, condition in groups.items():
        vertices = profiles.filter(condition).select("id")
        summary, people, group_shares = analyze_group(name, vertices, replies)
        summaries.append(summary)
        members.extend(people)
        shares.extend(group_shares)

    locations = (
        profiles.groupBy("raw_location", "location", "region").count()
        .selectExpr("raw_location", "location", "count AS profiles", "region")
        .orderBy(F.desc("profiles"), "raw_location")
        .collect()
    )
    audit = [("raw_location", "location", "profiles", "region"), *locations]

    Path("results").mkdir(exist_ok=True)
    save_csv("summary.csv", summaries)
    save_csv("largest_members.csv", members)
    save_csv("internal_contacts.csv", shares)
    save_csv("location_audit.csv", audit)


if __name__ == "__main__":
    with (SparkSession.builder.appName("Twitter GraphFrames")
          .config("spark.sql.shuffle.partitions", "24").getOrCreate() as spark):
        main(spark)

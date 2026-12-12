import csv
from collections import Counter, defaultdict
from pathlib import Path

from graphframes import GraphFrame
from pyspark.sql import SparkSession

from geography import LocationResolver, normalize


def read_csv(spark, path):
    return spark.read.csv(path, header=True, escape='"', mode="FAILFAST")


def load_profiles(spark):
    users = read_csv(spark, "tweets/ira_users_csv_hashed")
    rows = users.select("userid", "user_reported_location").collect()
    counts = Counter(location or "" for uid, location in rows)
    resolver = LocationResolver(spark, {normalize(raw) for raw in counts})

    regions = {}
    audit = [("raw_location", "location", "profiles", "region")]
    for raw in sorted(counts, key=lambda name: (-counts[name], name)):
        location = normalize(raw)
        regions[raw] = resolver.resolve(location)
        audit.append((raw, location, counts[raw], regions[raw]))

    profiles = [(uid, regions[raw or ""]) for uid, raw in rows]
    assert len(profiles) == len({uid for uid, region in profiles})
    return spark.createDataFrame(profiles, ["id", "region"]), audit


def count_replies(tweets, user_ids):
    replies = tweets.select("tweetid", "userid", "in_reply_to_userid")
    replies = replies.filter("in_reply_to_userid IS NOT NULL AND userid != in_reply_to_userid")
    replies = replies.dropDuplicates(["tweetid"])

    outgoing = Counter()
    pairs = Counter()
    for author, target in replies.select("userid", "in_reply_to_userid").toLocalIterator():
        outgoing[author] += 1
        if author in user_ids and target in user_ids:
            a, b = sorted([author, target])
            pairs[a, b] += 1
    return pairs, outgoing


def analyze_group(name, vertices, pairs):
    ids = {row.id for row in vertices.collect()}
    links = [(a, b) for a, b in pairs if a in ids and b in ids]
    edges = vertices.sparkSession.createDataFrame(links, "src string, dst string")

    components = GraphFrame(vertices, edges).connectedComponents()
    groups = defaultdict(set)
    for uid, number in components.select("id", "component").collect():
        groups[number].add(uid)
    components.unpersist()

    sizes = [len(users) for users in groups.values()]
    assert sum(sizes) == len(ids)
    largest = max(sizes, default=0)
    largest_groups = [users for users in groups.values() if len(users) == largest]
    print(f"{name}: в крупнейшей компоненте {largest} из {len(ids)} пользователей")

    percent = round(100 * largest / len(ids), 2) if ids else None
    summary = (name, len(ids), len(links), len(groups), sizes.count(1), largest, percent)
    return summary, largest_groups


def reply_stats(users, pairs, outgoing):
    internal = 0
    for (a, b), count in pairs.items():
        if a in users and b in users:
            internal += count
    total = sum(outgoing[uid] for uid in users)
    assert 0 <= internal <= total
    share = round(100 * internal / total, 2) if total else None
    return internal, total, share


def save_csv(name, rows):
    path = Path("results") / name
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows(rows)
    temp.replace(path)


def main(spark):
    spark.sparkContext.setLogLevel("WARN")
    spark.sparkContext.setCheckpointDir("/tmp")

    profiles, audit = load_profiles(spark)
    tweets = read_csv(spark, "tweets/ira_tweets_csv_hashed.csv")
    user_ids = {row.id for row in profiles.select("id").collect()}
    pairs, outgoing = count_replies(tweets, user_ids)

    groups = {
        "Москва": profiles.filter("region = 'moscow'"),
        "Россия": profiles.filter("region IN ('moscow', 'russia')"),
        "Зарубежье": profiles.filter("region = 'foreign'"),
    }

    summaries = [("group", "users", "edges", "components", "isolated", "largest", "largest_pct")]
    members = [("group", "component", "userid")]
    shares = [("group", "component", "internal", "outgoing", "internal_pct")]

    for name, group in groups.items():
        summary, largest_groups = analyze_group(name, group.select("id"), pairs)
        summaries.append(summary)
        for users in sorted(largest_groups, key=min):
            key = min(users)
            for uid in sorted(users):
                members.append((name, key, uid))
            internal, total, share = reply_stats(users, pairs, outgoing)
            shares.append((name, key, internal, total, share))

    Path("results").mkdir(exist_ok=True)
    save_csv("summary.csv", summaries)
    save_csv("largest_members.csv", members)
    save_csv("internal_contacts.csv", shares)
    save_csv("location_audit.csv", audit)


if __name__ == "__main__":
    session = (SparkSession.builder.appName("Twitter GraphFrames")
               .config("spark.sql.shuffle.partitions", "24").getOrCreate())
    try:
        main(session)
    finally:
        session.stop()

import argparse
import re
from fractions import Fraction

from pyspark.sql import Row, SparkSession


MAX_BIGINT = 2**63 - 1
STATS_SCHEMA = "userid STRING, tweet_count BIGINT, tweets_at_least_m BIGINT, matches BOOLEAN"


def read_tweets(spark, path):
    source = spark.read.csv(path, header=True, multiLine=True, escape='"')
    missing = {"userid", "reply_count"} - set(source.columns)
    if missing:
        raise ValueError(f"В CSV отсутствуют поля {', '.join(sorted(missing))}")

    return source.selectExpr(
        "trim(userid) AS userid",
        "greatest(try_cast(trim(reply_count) AS BIGINT), 0) AS reply_count",
    ).where("userid <> ''")


def calculate_rdd(spark, tweets, share, m):
    numerator, denominator = share.numerator, share.denominator

    def tweet_to_pair(tweet):
        enough = int(tweet.reply_count >= m)
        return tweet.userid, (1, enough)

    def add_counts(first, second):
        first_total, first_enough = first
        second_total, second_enough = second
        return (first_total + second_total, first_enough + second_enough)

    pairs = tweets.rdd.map(tweet_to_pair)
    counts = pairs.reduceByKey(
        add_counts,
        numPartitions=spark.sparkContext.defaultParallelism,
    )

    def result(entry):
        userid, (total, enough) = entry
        matches = enough * denominator == total * numerator
        return Row(userid=userid, tweet_count=total, tweets_at_least_m=enough, matches=matches)

    return counts.map(result)


def calculate_sql(spark, tweets, share, m):
    tweets.createOrReplaceTempView("variant3_tweets")
    numerator, denominator = share.numerator, share.denominator

    match_condition = "FALSE"
    if denominator <= MAX_BIGINT:
        match_condition = (
            f"CAST(tweets_at_least_m AS DECIMAL(19, 0)) * {denominator} = "
            f"CAST(tweet_count AS DECIMAL(19, 0)) * {numerator}"
        )

    return spark.sql(f"""
        WITH author_counts AS (
            SELECT userid, COUNT(*) AS tweet_count,
                   SUM(CASE WHEN reply_count >= {m} THEN 1 ELSE 0 END) AS tweets_at_least_m
            FROM variant3_tweets
            GROUP BY userid
        )
        SELECT *, ({match_condition}) AS matches FROM author_counts
    """)


def verify_agreement(rdd_result, sql_result):
    only_in_rdd = rdd_result.exceptAll(sql_result)
    only_in_sql = sql_result.exceptAll(rdd_result)
    difference = only_in_rdd.first() or only_in_sql.first()
    if difference:
        raise RuntimeError(f"Результаты RDD и SparkSQL различаются. Пример строки {difference}")


def is_matching_author(author):
    return author.matches


def main():
    parser = argparse.ArgumentParser(description="Вариант № 3. Сравнение RDD и SparkSQL.")
    parser.add_argument("--input", required=True, help="Путь к распакованному CSV или CSV.GZ")
    parser.add_argument("--n", required=True, help="Точная доля, в процентах")
    parser.add_argument("--m", required=True, type=int, help="Минимальное число ответов на твит")
    args = parser.parse_args()
    percent = args.n.replace(",", ".")
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", percent) or Fraction(percent) > 100:
        parser.error("n должен быть числом от 0 до 100")
    if not 0 <= args.m <= MAX_BIGINT:
        parser.error(f"m должен быть целым числом от 0 до {MAX_BIGINT}")
    if args.input.lower().endswith(".zip"):
        parser.error("сначала распакуйте ZIP и передайте путь к CSV внутри архива")

    share = Fraction(percent) / 100
    with SparkSession.builder.appName("Twitter variant 3").getOrCreate() as spark:
        spark.sparkContext.setLogLevel("WARN")
        tweets = read_tweets(spark, args.input).cache()
        rdd_stats = calculate_rdd(spark, tweets, share, args.m).cache()
        rdd_result = spark.createDataFrame(rdd_stats, schema=STATS_SCHEMA)
        sql_result = calculate_sql(spark, tweets, share, args.m).cache()
        matching_authors = rdd_stats.filter(is_matching_author).count()
        verify_agreement(rdd_result, sql_result)

        summary = sql_result.selectExpr(
            "count(*) AS authors", "coalesce(sum(tweet_count), 0) AS tweets"
        ).first()
        print(f"n={percent}%, m={args.m}")
        print(f"RDD и SparkSQL совпали. Авторов в расчёте — {summary.authors}, твитов — {summary.tweets}.")
        print("В каждой разности EXCEPT ALL по 0 строк.")
        print(f"Подходящих авторов — {matching_authors}.")
        if matching_authors:
            columns = ["userid", "tweet_count", "tweets_at_least_m"]
            rdd_rows = rdd_result.where("matches").selectExpr("'RDD' AS method", *columns)
            sql_rows = sql_result.where("matches").selectExpr("'SparkSQL' AS method", *columns)
            comparison = rdd_rows.unionByName(sql_rows)
            comparison.orderBy("userid", "method").show(40, truncate=False)


if __name__ == "__main__":
    main()

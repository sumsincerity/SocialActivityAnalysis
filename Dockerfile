FROM python:3.11-slim-bookworm AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-17-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pyspark==3.5.8 graphframes-py==0.12.3 typing-extensions
ENV PYSPARK_PYTHON=python3 SPARK_LOCAL_IP=127.0.0.1
WORKDIR /app
# Resolve the JVM package and its transitive dependencies into the image's Ivy cache.
RUN echo 'from pyspark.sql import SparkSession; s = SparkSession.builder.getOrCreate(); s.stop()' > /tmp/warmup.py \
    && spark-submit --master 'local[1]' --repositories https://repo.maven.apache.org/maven2 \
       --packages io.graphframes:graphframes-spark3_2.12:0.12.3 /tmp/warmup.py \
    && rm /tmp/warmup.py
FROM runtime
RUN pip install --no-cache-dir numpy==1.26.4
COPY analysis.py ./
CMD ["spark-submit", "--master", "local[4]", "--packages", "io.graphframes:graphframes-spark3_2.12:0.12.3", "analysis.py"]

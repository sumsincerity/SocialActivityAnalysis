FROM apache/spark:3.5.10-java17-python3

ENV SPARK_LOCAL_IP=127.0.0.1
WORKDIR /tmp
COPY variant3_pyspark.py /opt/variant3/variant3_pyspark.py

ENTRYPOINT ["/opt/spark/bin/spark-submit", \
  "--master", "local[2]", \
  "--conf", "spark.ui.enabled=false", \
  "--conf", "spark.ui.showConsoleProgress=false", \
  "--conf", "spark.sql.shuffle.partitions=4", \
  "/opt/variant3/variant3_pyspark.py"]

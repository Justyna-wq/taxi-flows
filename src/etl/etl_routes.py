from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("etl-routes-silver-gold").getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print(">>> [1/4] Test połączenia i odczytu RAW z MinIO...", flush=True)
raw = spark.read.parquet("s3a://taxi/parquet/").select(
    "tpep_pickup_datetime", "tpep_dropoff_datetime",
    "PULocationID", "DOLocationID", "trip_distance", "total_amount",
)
print(">>> Połączono z MinIO! Testowy rekord:", raw.limit(1).count(), flush=True)

print(">>> [2/4] Przetwarzanie i zapis warstwy Silver...", flush=True)
silver_df = (
    raw.withColumn(
        "duration_min",
        (F.unix_timestamp("tpep_dropoff_datetime") - F.unix_timestamp("tpep_pickup_datetime")) / 60.0,
    )
    .withColumn("year", F.year("tpep_pickup_datetime"))
    .withColumn("month", F.month("tpep_pickup_datetime"))
    .withColumn("hour", F.hour("tpep_pickup_datetime"))
    .withColumn(
        "day_type",
        F.when(F.dayofweek("tpep_pickup_datetime").isin(1, 7), "weekend").otherwise("weekday"),
    )
    .filter(
        (F.col("year") == 2024)
        & F.col("PULocationID").isNotNull()
        & F.col("DOLocationID").isNotNull()
        & (F.col("trip_distance") > 0)
        & (F.col("trip_distance") < 200)
        & (F.col("duration_min") >= 1)
        & (F.col("duration_min") <= 240)
    )
    .select(
        "PULocationID", "DOLocationID", "month", "day_type", "hour",
        "trip_distance", "duration_min", "total_amount",
    )
)

silver_df.write.mode("overwrite").partitionBy("month").parquet("s3a://taxi/silver/trips/")

print(">>> [3/4] Agregacja i zapis warstwy Gold...", flush=True)
silver = spark.read.parquet("s3a://taxi/silver/trips/")
zones = spark.read.csv("s3a://taxi/zones/taxi_zone_lookup.csv", header=True, inferSchema=True)
pu = zones.select(F.col("LocationID").alias("PULocationID"), F.col("Borough").alias("pu_borough"), F.col("Zone").alias("pu_zone"))
do = zones.select(F.col("LocationID").alias("DOLocationID"), F.col("Borough").alias("do_borough"), F.col("Zone").alias("do_zone"))

gold_df = (
    silver.groupBy("PULocationID", "DOLocationID", "month", "day_type", "hour")
    .agg(
        F.count("*").alias("trip_count"),
        F.percentile_approx("duration_min", 0.5).alias("median_duration_min"),
        F.avg("trip_distance").alias("avg_distance"),
    )
    .join(F.broadcast(pu), "PULocationID", "left")
    .join(F.broadcast(do), "DOLocationID", "left")
    .coalesce(2)
)

gold_df.write.mode("overwrite").partitionBy("month").parquet("s3a://taxi/gold/route_hourly/")

print(">>> [4/4] Gotowe! Zliczanie wierszy...", flush=True)
print("Silver rows:", silver.count(), flush=True)
print("Gold rows:", spark.read.parquet("s3a://taxi/gold/route_hourly/").count(), flush=True)
spark.stop()

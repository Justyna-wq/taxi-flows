from pyspark.sql import SparkSession, functions as F

spark = SparkSession.builder.appName("etl-routes-silver-gold").getOrCreate()

# 1. RAW -> SILVER
raw = spark.read.parquet("s3a://taxi/parquet/")

silver = (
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
        & (F.col("PULocationID").isNotNull())
        & (F.col("DOLocationID").isNotNull())
        & (F.col("trip_distance") > 0)
        & (F.col("trip_distance") < 200)
        & (F.col("duration_min") >= 1)
        & (F.col("duration_min") <= 240)
    )
    .select(
        "PULocationID",
        "DOLocationID",
        "month",
        "day_type",
        "hour",
        "trip_distance",
        "duration_min",
        "total_amount",
    )
)

silver.write.mode("overwrite").partitionBy("month").parquet("s3a://taxi/silver/trips/")

# 2. SILVER -> GOLD
zones = spark.read.csv("s3a://taxi/zones/taxi_zone_lookup.csv", header=True, inferSchema=True)
pu = zones.select(
    F.col("LocationID").alias("PULocationID"),
    F.col("Borough").alias("pu_borough"),
    F.col("Zone").alias("pu_zone"),
)
do = zones.select(
    F.col("LocationID").alias("DOLocationID"),
    F.col("Borough").alias("do_borough"),
    F.col("Zone").alias("do_zone"),
)

gold = (
    silver.groupBy("PULocationID", "DOLocationID", "month", "day_type", "hour")
    .agg(
        F.count("*").alias("trip_count"),
        F.percentile_approx("duration_min", 0.5).alias("median_duration_min"),
        F.avg("trip_distance").alias("avg_distance"),
    )
    .join(F.broadcast(pu), "PULocationID", "left")
    .join(F.broadcast(do), "DOLocationID", "left")
)

gold.write.mode("overwrite").partitionBy("month").parquet("s3a://taxi/gold/route_hourly/")

print("Silver rows:", spark.read.parquet("s3a://taxi/silver/trips/").count())
print("Gold rows:", spark.read.parquet("s3a://taxi/gold/route_hourly/").count())
spark.stop()

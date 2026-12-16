import argparse
import json
import math
from datetime import datetime
from pyspark.sql import SparkSession, functions as F
from pyspark.ml.feature import VectorAssembler, Normalizer
from pyspark.ml.clustering import KMeans, KMeansModel

MODEL_PATH = "s3a://taxi/models/route_kmeans"
CLUSTERS_OUT_PATH = "s3a://taxi/gold/route_clusters/"
SUMMARY_JSON_PATH = "/out/ml_summary.json"


def parse_args():
    parser = argparse.ArgumentParser(description="Klasteryzacja rytmu dobowego tras (Spark MLlib KMeans)")
    parser.add_argument("--months", type=str, default="1,2,3", help="Miesiące oddzielone przecinkiem, np. 1,2,3")
    parser.add_argument("--day-type", type=str, default="all", choices=["all", "weekday", "weekend"], help="Rodzaj dnia")
    parser.add_argument("--k", type=int, default=4, help="Liczba grup (klastrów) w KMeans")
    parser.add_argument("--min-trips", type=int, default=20, help="Minimalna liczba kursów na trasie")
    parser.add_argument("--retrain", action="store_true", help="Trenuj model od nowa i nadpisz w MinIO")
    return parser.parse_args()


def main():
    args = parse_args()
    months = [int(m.strip()) for m in args.months.split(",") if m.strip()]

    spark = SparkSession.builder.appName("ml-route-clustering").getOrCreate()
    spark.sparkContext.setLogLevel("WARN")

    print(f">>> [1/4] Wczytywanie danych Gold (miesiące={months}, day_type={args.day_type})...", flush=True)
    gold = spark.read.parquet("s3a://taxi/gold/route_hourly/").filter(F.col("month").isin(months))
    if args.day_type != "all":
        gold = gold.filter(F.col("day_type") == args.day_type)


    import csv
    gold_rows = (
        gold.groupBy("pu_borough", "pu_zone", "do_borough", "do_zone", "hour")
        .agg(F.sum("trip_count").alias("trip_count"), F.avg("median_duration_min").alias("median_duration_min"))
        .collect()
    )
    with open("/out/routes_gold.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pu_borough", "pu_zone", "do_borough", "do_zone", "hour", "trip_count", "median_duration_min"])
        for r in gold_rows:
            w.writerow([r["pu_borough"], r["pu_zone"], r["do_borough"], r["do_zone"], r["hour"], r["trip_count"], round(float(r["median_duration_min"]), 1)])

    hourly = gold.groupBy("PULocationID", "DOLocationID", "hour").agg(F.sum("trip_count").alias("cnt"))
    pivoted = (
        hourly.groupBy("PULocationID", "DOLocationID")
        .pivot("hour", list(range(24)))
        .agg(F.first("cnt"))
        .na.fill(0)
    )

    total_expr = sum([F.col(str(h)) for h in range(24)])
    df = pivoted.withColumn("total_trips", total_expr).filter(F.col("total_trips") >= args.min_trips)

    hour_cols = [str(h) for h in range(24)]
    assembler = VectorAssembler(inputCols=hour_cols, outputCol="raw_features")
    normalizer = Normalizer(p=1.0, inputCol="raw_features", outputCol="features")
    df = normalizer.transform(assembler.transform(df)).cache()

    route_count = df.count()
    print(f">>> Aktywne trasy: {route_count}", flush=True)
    if route_count == 0:
        raise ValueError("Brak tras spełniających kryteria — zmniejsz parametr --min-trips.")

    if args.retrain:
        k_eff = min(args.k, route_count)
        print(f">>> [2/4] Trening modelu KMeans (k={k_eff}) i zapis w MinIO...", flush=True)
        kmeans = KMeans(k=k_eff, seed=42, featuresCol="features", predictionCol="cluster", maxIter=15)
        model = kmeans.fit(df)
        model.write().overwrite().save(MODEL_PATH)
        mode_used = "trained_new"
    else:
        print(f">>> [2/4] Wczytywanie zapisanego modelu KMeans z {MODEL_PATH}...", flush=True)
        model = KMeansModel.load(MODEL_PATH)
        mode_used = "loaded_existing"

    predictions = model.transform(df)
    centers = model.clusterCenters()
    actual_k = len(centers)

    print(">>> [3/4] Porównanie KMeans z punktem odniesienia (rano 6-14 vs wieczór/noc)...", flush=True)
    prof_exprs = [(F.col(str(h)) / F.col("total_trips")).alias(f"h_{h}") for h in range(24)]
    morning_expr = sum([F.col(str(h)) for h in range(6, 15)]) / F.col("total_trips")

    eval_df = predictions.select(
        "PULocationID",
        "DOLocationID",
        "cluster",
        "total_trips",
        F.when(morning_expr >= 0.5, 0).otherwise(1).alias("baseline_cluster"),
        *prof_exprs,
    ).cache()

    centers_rows = [(int(i), *[float(x) for x in c]) for i, c in enumerate(centers)]
    centers_df = spark.createDataFrame(centers_rows, ["cluster"] + [f"c_{h}" for h in range(24)])
    km_err_expr = sum([(F.col(f"h_{h}") - F.col(f"c_{h}")) ** 2 for h in range(24)]) / F.lit(24.0)
    kmeans_mse = float(
        eval_df.join(F.broadcast(centers_df), "cluster")
        .select(F.avg(km_err_expr).alias("mse"))
        .collect()[0]["mse"]
    )

    base_centers = eval_df.groupBy("baseline_cluster").agg(
        *[F.avg(f"h_{h}").alias(f"b_{h}") for h in range(24)]
    )
    base_err_expr = sum([(F.col(f"h_{h}") - F.col(f"b_{h}")) ** 2 for h in range(24)]) / F.lit(24.0)
    baseline_mse = float(
        eval_df.join(F.broadcast(base_centers), "baseline_cluster")
        .select(F.avg(base_err_expr).alias("mse"))
        .collect()[0]["mse"]
    )
    improvement_pct = ((baseline_mse - kmeans_mse) / baseline_mse * 100.0) if baseline_mse > 0 else 0.0

    print(">>> [4/4] Zapis wyników do MinIO i src/ml/ml_summary.json...", flush=True)
    zones = spark.read.csv("s3a://taxi/zones/taxi_zone_lookup.csv", header=True, inferSchema=True)
    pu = zones.select(F.col("LocationID").alias("PULocationID"), F.col("Borough").alias("pu_borough"), F.col("Zone").alias("pu_zone"))
    do = zones.select(F.col("LocationID").alias("DOLocationID"), F.col("Borough").alias("do_borough"), F.col("Zone").alias("do_zone"))

    result_df = (
        eval_df.join(F.broadcast(pu), "PULocationID", "left")
        .join(F.broadcast(do), "DOLocationID", "left")
        .cache()
    )
    result_df.coalesce(1).write.mode("overwrite").parquet(CLUSTERS_OUT_PATH)

    cluster_stats_rows = (
        result_df.groupBy("cluster")
        .agg(
            F.count("*").alias("routes_count"),
            F.sum("total_trips").alias("trips_sum"),
            *[F.avg(f"h_{h}").alias(f"avg_h_{h}") for h in range(24)],
        )
        .orderBy("cluster")
        .collect()
    )

    clusters_summary = []
    for r in cluster_stats_rows:
        cid = int(r["cluster"])
        profile = [round(float(r[f"avg_h_{h}"]), 4) for h in range(24)]
        peak_hour = int(max(range(24), key=lambda h: profile[h]))
        top_examples = (
            result_df.filter(F.col("cluster") == cid)
            .orderBy(F.desc("total_trips"))
            .select("pu_zone", "do_zone", "total_trips")
            .limit(3)
            .collect()
        )
        clusters_summary.append({
            "cluster": cid,
            "routes_count": int(r["routes_count"]),
            "trips_sum": int(r["trips_sum"]),
            "peak_hour": peak_hour,
            "hourly_profile": profile,
            "top_routes": [
                {"from": ex["pu_zone"], "to": ex["do_zone"], "trips": int(ex["total_trips"])}
                for ex in top_examples
            ],
        })

    summary = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "mode": mode_used,
        "params": {
            "months": months,
            "day_type": args.day_type,
            "k": actual_k,
            "min_trips": args.min_trips,
        },
        "routes_evaluated": int(route_count),
        "metrics": {
            "kmeans_mse": round(kmeans_mse, 6),
            "kmeans_rmse": round(math.sqrt(kmeans_mse), 5),
            "baseline_mse": round(baseline_mse, 6),
            "baseline_rmse": round(math.sqrt(baseline_mse), 5),
            "mse_improvement_pct": round(improvement_pct, 2),
        },
        "clusters": clusters_summary,
    }

    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f">>> Gotowe! KMeans MSE={kmeans_mse:.6f} vs Baseline MSE={baseline_mse:.6f} (poprawa: {improvement_pct:.1f}%)", flush=True)
    result_df.unpersist()
    eval_df.unpersist()
    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    main()

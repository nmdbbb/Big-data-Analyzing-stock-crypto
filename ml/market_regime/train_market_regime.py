import os
import sys
from datetime import datetime

import yaml
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_date, lit, udf
from pyspark.sql.types import DoubleType

# Allow running as script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(os.path.dirname(CURRENT_DIR))

from ml.market_regime.features import FEATURE_COLS, add_batch_features  # type: ignore # noqa: E402
from ml.market_regime.model_io import save_pipeline, save_metadata  # type: ignore # noqa: E402


def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_spark(config):
    gcp_project = config["gcp_project"]
    creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not creds:
        raise ValueError("GOOGLE_APPLICATION_CREDENTIALS is required for BigQuery access")

    gcs_connector = "/opt/spark/jars/gcs-connector-hadoop3-latest.jar"
    bq_connector = "/opt/spark/jars/spark-bigquery-with-dependencies_2.12-0.36.1.jar"

    return (
        SparkSession.builder
        .appName("train_market_regime")
        .config("spark.hadoop.google.cloud.auth.service.account.enable", "true")
        .config("spark.hadoop.google.cloud.auth.service.account.json.keyfile", creds)
        .config("spark.hadoop.google.cloud.project.id", gcp_project)
        .config("spark.jars", f"{gcs_connector},{bq_connector}")
        .getOrCreate()
    )


def compute_confidence_udf(centers_broadcast):
    def _conf(vector, cluster_id):
        center = centers_broadcast.value[int(cluster_id)]
        # Euclidean distance
        dist = float(vector.squared_distance(center)) ** 0.5
        return 1.0 / (1.0 + dist)
    return udf(_conf, DoubleType())


def main():
    config = load_config()
    spark = create_spark(config)
    spark.sparkContext.setLogLevel("WARN")

    table = config["features_table"]
    start_date = config["train"]["start_date"]
    end_date = config["train"]["end_date"]
    symbols = config["symbols"]

    print(f"Reading features from {table} for {start_date} -> {end_date}, symbols={symbols}")
    df_raw = (
        spark.read.format("bigquery")
        .option("table", table)
        .load()
        .filter((col("partition_date") >= start_date) & (col("partition_date") <= end_date))
        .filter(col("symbol").isin(symbols))
    )

    df_feat = add_batch_features(df_raw)

    assembler = VectorAssembler(inputCols=FEATURE_COLS, outputCol="features_raw")
    scaler = StandardScaler(
        inputCol="features_raw",
        outputCol="features",
        withMean=True,
        withStd=True
    )

    km_cfg = config["train"]
    kmeans = KMeans(
        k=km_cfg.get("k", 4),
        seed=km_cfg.get("seed", 42),
        maxIter=km_cfg.get("max_iter", 50),
        initMode="k-means||",
        featuresCol="features",
        predictionCol="regime_id",
    )

    pipeline = Pipeline(stages=[assembler, scaler, kmeans])
    model = pipeline.fit(df_feat)

    # Evaluate
    transformed = model.transform(df_feat)
    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="regime_id",
        metricName="silhouette"
    )
    silhouette = evaluator.evaluate(transformed)
    print(f"Silhouette: {silhouette}")

    # Save artifacts
    model_path = config["model_bucket"]
    save_pipeline(model, model_path)

    metadata = {
        "model_name": "market_regime",
        "algorithm": "kmeans",
        "k": km_cfg.get("k", 4),
        "feature_version": config["feature_version"],
        "train_start": start_date,
        "train_end": end_date,
        "metrics": {"silhouette": silhouette},
        "model_version": config["model_version"],
    }
    save_metadata(model_path, metadata)

    # Prepare offline output
    centers = model.stages[-1].clusterCenters()
    centers_bc = spark.sparkContext.broadcast(centers)
    conf_udf = compute_confidence_udf(centers_bc)

    with_conf = transformed.withColumn(
        "regime_confidence",
        conf_udf(col("features"), col("regime_id"))
    ).withColumn(
        "model_version", lit(config["model_version"])
    ).withColumn(
        "feature_version", lit(config["feature_version"])
    ).withColumn(
        "partition_date", to_date(col("window_start"))
    )

    output = with_conf.select(
        "symbol",
        "window_start",
        "window_end",
        "regime_id",
        "regime_confidence",
        "model_version",
        "feature_version",
        "partition_date"
    )

    print("Writing offline regimes to BigQuery...")
    output.write.format("bigquery") \
        .option("table", config["offline_output_table"]) \
        .option("temporaryGcsBucket", model_path.split("/")[2]) \
        .option("partitionField", "partition_date") \
        .option("partitionType", "DAY") \
        .mode("overwrite") \
        .save()

    spark.stop()


if __name__ == "__main__":
    main()

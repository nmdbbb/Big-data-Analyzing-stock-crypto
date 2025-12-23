import os
import sys
import yaml
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    from_json,
    to_timestamp,
    expr,
    lit,
)
from pyspark.sql.types import StructType, StructField, StringType, LongType, BooleanType, DoubleType
from pyspark.sql.types import DoubleType as SparkDoubleType
from pyspark.ml import PipelineModel
from pyspark.sql.functions import udf

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.append(os.path.dirname(CURRENT_DIR))

from ml.market_regime.features import add_regime_features  # type: ignore # noqa: E402


def load_config():
    config_path = os.path.join(os.path.dirname(__file__), "config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_spark(config):
    creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not creds:
        raise ValueError("GOOGLE_APPLICATION_CREDENTIALS is required to read model from GCS")

    gcs_connector = "/opt/spark/jars/gcs-connector-hadoop3-latest.jar"

    return (
        SparkSession.builder
        .appName("stream_market_regime")
        .config("spark.hadoop.google.cloud.auth.service.account.enable", "true")
        .config("spark.hadoop.google.cloud.auth.service.account.json.keyfile", creds)
        .config("spark.jars", gcs_connector)
        .config("spark.sql.shuffle.partitions", "200")
        .getOrCreate()
    )


def main():
    config = load_config()
    spark = create_spark(config)
    spark.sparkContext.setLogLevel("WARN")

    kafka_bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS", config["stream"]["kafka_bootstrap"])
    # Load model
    model_path = os.path.join(config["model_bucket"], "model")
    pipeline_model = PipelineModel.load(model_path)
    kmeans_stage = pipeline_model.stages[-1]
    centers_bc = spark.sparkContext.broadcast(kmeans_stage.clusterCenters())

    # Kafka schema
    data_schema = StructType([
        StructField("e", StringType()),
        StructField("E", LongType()),
        StructField("s", StringType()),
        StructField("t", LongType()),
        StructField("p", StringType()),
        StructField("q", StringType()),
        StructField("T", LongType()),
        StructField("m", BooleanType()),
        StructField("M", BooleanType()),
    ])
    binance_schema = StructType([
        StructField("stream", StringType()),
        StructField("data", data_schema),
    ])

    kafka_df = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", kafka_bootstrap)
        .option("subscribe", config["stream"]["kafka_topic"])
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed = (
        kafka_df
        .selectExpr("CAST(value AS STRING) AS json")
        .select(from_json(col("json"), binance_schema).alias("r"))
        .select("r.*")
    )

    trades = (
        parsed.select(
            col("data.s").alias("symbol"),
            col("data.p").cast(DoubleType()).alias("price"),
            col("data.q").cast(DoubleType()).alias("quantity"),
            col("data.m").alias("is_buyer_maker"),
            to_timestamp(col("data.T") / 1000).alias("timestamp")
        )
    )

    feature_df = add_regime_features(trades)

    predictions = pipeline_model.transform(feature_df)

    def _confidence(vector, cluster_id):
        center = centers_bc.value[int(cluster_id)]
        dist = float(vector.squared_distance(center)) ** 0.5
        return 1.0 / (1.0 + dist)

    confidence_udf = udf(_confidence, SparkDoubleType())

    output = predictions.select(
        "symbol",
        "window_start",
        "window_end",
        col("regime_id"),
        confidence_udf(col("features"), col("regime_id")).alias("confidence"),
    ).withColumn("model_version", lit(config["model_version"])) \
     .withColumn("feature_version", lit(config["feature_version"])) \
     .withColumn("partition_date", expr("date(window_start)"))

    mongo_cfg = config["stream"]
    mongo_uri = os.getenv("MONGO_URI", mongo_cfg["mongo_uri"])
    mongo_db = os.getenv("MONGO_DB", mongo_cfg["mongo_db"])
    mongo_collection = os.getenv("MONGO_REGIME_COLLECTION", mongo_cfg["mongo_collection"])
    query = (
        output.writeStream
        .format("mongodb")
        .option("uri", mongo_uri)
        .option("database", mongo_db)
        .option("collection", mongo_collection)
        .option("checkpointLocation", "/checkpoint/market_regime_rt")
        .outputMode("append")
        .start()
    )

    query.awaitTermination()


if __name__ == "__main__":
    main()

# ============================================================
# Batch Feature ETL aligned with market_regime contract
# Reads from BigQuery: crypto_data.binance_klines
# Writes to BigQuery: crypto_data.binance_features
# ============================================================

import os
from dotenv import load_dotenv
from pyspark.sql import SparkSession, Window
from pyspark.sql.functions import (
    col,
    stddev,
    lag,
    log,
    when,
    expr,
    lit,
)

# ------------------------------------------------------------
# ENV & CONFIG
# ------------------------------------------------------------
load_dotenv()

GCP_PROJECT_ID = "decoded-tribute-474915-u9"
GOOGLE_APPLICATION_CREDENTIALS = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
GCS_BUCKET_NAME = "my-project-binance-data-lake"

SOURCE_TABLE = f"{GCP_PROJECT_ID}.crypto_data.binance_klines"
TARGET_TABLE = f"{GCP_PROJECT_ID}.crypto_data.binance_features"

GCS_CONNECTOR_JAR = "/opt/spark/jars/gcs-connector-hadoop3-latest.jar"
BIGQUERY_JAR = "/opt/spark/jars/spark-bigquery-with-dependencies_2.12-0.36.1.jar"

if not GOOGLE_APPLICATION_CREDENTIALS:
    raise ValueError("Missing GOOGLE_APPLICATION_CREDENTIALS")

# ------------------------------------------------------------
# SPARK SESSION
# ------------------------------------------------------------
spark = SparkSession.builder \
    .appName("CryptoBatchFeatureETL") \
    .config("spark.hadoop.google.cloud.auth.service.account.enable", "true") \
    .config("spark.hadoop.google.cloud.auth.service.account.json.keyfile", GOOGLE_APPLICATION_CREDENTIALS) \
    .config("spark.hadoop.google.cloud.project.id", GCP_PROJECT_ID) \
    .config("spark.jars", f"{GCS_CONNECTOR_JAR},{BIGQUERY_JAR}") \
    .getOrCreate()

spark.conf.set("spark.sql.shuffle.partitions", "200")

# ------------------------------------------------------------
# 1. READ DATA WITH PARTITION PRUNING
# ------------------------------------------------------------
print("Reading source data with partition pruning...")

df = spark.read.format("bigquery") \
    .option("table", SOURCE_TABLE) \
    .load() \
    .filter(col("partition_date") >= "2024-01-01")   # <-- partition pruning

df.cache()
print(f"Source count: {df.count()}")

# ------------------------------------------------------------
# 2. FEATURE ENGINEERING TO MATCH ML CONTRACT
# ------------------------------------------------------------
window_symbol = Window.partitionBy("symbol").orderBy("open_datetime")
window_vol = window_symbol.rowsBetween(-24, 0)  # moving window for volatility

df_features = (
    df
    .withColumn("window_start", col("open_datetime"))
    .withColumn("window_end", expr("window_start + interval 1 minute"))
    .withColumn("log_return", log(col("close")) - log(lag("close", 1).over(window_symbol)))
    .withColumn("volatility", stddev("log_return").over(window_vol))
    .withColumn("volume", col("volume"))
    .withColumn("trade_count", col("number_of_trades"))
    .withColumn(
        "buy_sell_imbalance",
        when(
            col("volume") > 0,
            (2 * col("taker_buy_base_asset_volume") - col("volume")) / col("volume")
        ).otherwise(lit(0.0))
    )
    .withColumn(
        "range_over_close",
        when(col("close") != 0, (col("high") - col("low")) / col("close")).otherwise(lit(None))
    )
)

# ------------------------------------------------------------
# 3. SELECT CONTRACT COLUMNS
# ------------------------------------------------------------
df_out = df_features.select(
    "symbol",
    "window_start",
    "window_end",
    "log_return",
    "volatility",
    "volume",
    "trade_count",
    "buy_sell_imbalance",
    col("partition_date").cast("date").alias("partition_date"),
    "high",
    "low",
    "close"
)

df_out.cache()

print("\n===== EXECUTION PLAN =====")
df_out.explain(mode="formatted")
print(f"Final feature count: {df_out.count()}")

# ------------------------------------------------------------
# 4. WRITE TO BIGQUERY (SERVING / ANALYTICS LAYER)
# ------------------------------------------------------------
print("Writing features to BigQuery...")

df_out.write.format("bigquery") \
    .option("table", TARGET_TABLE) \
    .option("temporaryGcsBucket", GCS_BUCKET_NAME) \
    .option("partitionField", "partition_date") \
    .option("partitionType", "DAY") \
    .mode("overwrite") \
    .save()

print("Batch feature ETL completed successfully.")

spark.stop()

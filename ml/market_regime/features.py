from pyspark.sql import DataFrame, Window
from pyspark.sql.functions import (
    col,
    log,
    when,
    stddev,
    lag,
    abs,
    sum as _sum,
    first,
    last,
    max as _max,
    min as _min,
    count as _count,
    to_timestamp,
    to_date,
    expr,
)

# Feature columns in order for vector assembler
FEATURE_COLS = [
    "f_abs_log_return",   # F1
    "f_volatility",       # F2
    "f_log_volume",       # F3
    "f_trade_count",      # F4
    "f_buy_sell_imbalance",  # F5
    "f_range_over_close",    # F6
]


def add_regime_features(df: DataFrame, window_duration: str = "1 minute", slide_duration: str = "30 seconds") -> DataFrame:
    """
    Build features F1-F6 for streaming inference from raw trades.
    Assumes df has columns: symbol, price, quantity, is_buyer_maker (boolean), timestamp.
    """
    windowed = (
        df.withWatermark("timestamp", "5 seconds")
        .groupBy(
            expr(f"window(timestamp, '{window_duration}', '{slide_duration}')").alias("w"),
            col("symbol")
        )
        .agg(
            first("price").alias("open"),
            _max("price").alias("high"),
            _min("price").alias("low"),
            last("price").alias("close"),
            _sum("quantity").alias("volume"),
            _count("*").alias("trade_count"),
            _sum(when(col("is_buyer_maker") == False, col("quantity")).otherwise(0.0)).alias("buy_vol"),
            _sum(when(col("is_buyer_maker") == True, col("quantity")).otherwise(0.0)).alias("sell_vol"),
        )
        .withColumn("window_start", col("w.start"))
        .withColumn("window_end", col("w.end"))
        .drop("w")
    )

    # Compute buy/sell imbalance from buyer_maker flag
    with_imbalance = windowed.withColumn(
        "buy_sell_imbalance",
        when(
            (col("buy_vol") + col("sell_vol")) > 0,
            (col("buy_vol") - col("sell_vol")) / (col("buy_vol") + col("sell_vol"))
        ).otherwise(0.0)
    )

    # Log return within window (approx)
    with_returns = with_imbalance.withColumn(
        "log_return",
        when((col("open") > 0) & (col("close") > 0), log(col("close") / col("open"))).otherwise(0.0)
    )

    # Price volatility within window using per-window stddev on close/open values (fallback to 0)
    vol_win = Window.partitionBy("symbol").orderBy("window_start").rowsBetween(-24, 0)
    with_vol = with_returns.withColumn("volatility", stddev("log_return").over(vol_win))

    return (
        with_vol
        .withColumn("f_abs_log_return", abs(col("log_return")))
        .withColumn("f_volatility", col("volatility"))
        .withColumn("f_log_volume", log(col("volume") + 1))
        .withColumn("f_trade_count", col("trade_count").cast("double"))
        .withColumn("f_buy_sell_imbalance", col("buy_sell_imbalance"))
        .withColumn("f_range_over_close", (col("high") - col("low")) / col("close"))
        .withColumn("partition_date", to_date(col("window_start")))
    )


def add_batch_features(df: DataFrame) -> DataFrame:
    """
    Build F1-F6 for batch training from the binance_features table.
    Expects columns: symbol, window_start, window_end, log_return, volatility, volume, trade_count, buy_sell_imbalance, high, low, close.
    """
    return (
        df
        .withColumn("f_abs_log_return", abs(col("log_return")))
        .withColumn("f_volatility", col("volatility"))
        .withColumn("f_log_volume", log(col("volume") + 1))
        .withColumn("f_trade_count", col("trade_count").cast("double"))
        .withColumn("f_buy_sell_imbalance", col("buy_sell_imbalance"))
        .withColumn(
            "f_range_over_close",
            when(col("close") != 0, (col("high") - col("low")) / col("close")).otherwise(0.0)
        )
    )

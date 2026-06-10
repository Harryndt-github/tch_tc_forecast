from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


SOURCE_SQL = """
SELECT *
FROM lakehouse_tch.main_tch.ds_fact_master_bill_detail_txn
WHERE state = 'paid'
"""


def read_transactions(
    input_path: str | Path | None = None,
    *,
    use_spark: bool = False,
    spark: Any | None = None,
) -> pd.DataFrame:
    if use_spark:
        spark_session = spark or _get_active_spark()
        return spark_session.sql(SOURCE_SQL).toPandas()

    if input_path is None:
        raise ValueError("input_path is required when use_spark=False.")

    path = Path(input_path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported input format: {suffix}")


def read_hourly_aggregates_from_spark(config: dict, spark: Any | None = None) -> pd.DataFrame:
    spark_session = spark or _get_active_spark()
    query = build_hourly_aggregate_sql(config)
    return spark_session.sql(query).toPandas()


def read_hourly_aggregates_from_starrocks(
    config: dict,
    *,
    user: str | None = None,
    password: str | None = None,
) -> pd.DataFrame:
    try:
        import pymysql
    except ImportError as exc:
        raise RuntimeError("pymysql is required for StarRocks connection. Run: pip install -e .") from exc

    import os

    starrocks = config["starrocks"]
    username = user or starrocks.get("user") or os.getenv(starrocks["user_env"])
    secret = password or starrocks.get("password") or os.getenv(starrocks["password_env"])
    if not username and starrocks.get("user_env") != "STARROCKS_USER":
        username = starrocks.get("user_env")
    if not secret and starrocks.get("password_env") != "STARROCKS_PASSWORD":
        secret = starrocks.get("password_env")
    if not username or not secret:
        raise ValueError(
            "Missing StarRocks credentials. Set STARROCKS_USER and STARROCKS_PASSWORD, "
            "add starrocks.user/starrocks.password in config, or pass user/password from CLI."
        )

    query = build_hourly_aggregate_sql(config)
    connection = pymysql.connect(
        host=starrocks["host"],
        port=int(starrocks["port"]),
        user=username,
        password=secret,
        connect_timeout=int(starrocks.get("connect_timeout_seconds", 30)),
        read_timeout=3600,
        write_timeout=3600,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        with connection.cursor() as cursor:
            cursor.execute(query)
            rows = cursor.fetchall()
        return pd.DataFrame.from_records(rows)
    finally:
        connection.close()


def build_hourly_aggregate_sql(config: dict) -> str:
    source = config["source"]
    columns = config["columns"]
    order_id = columns.get("order_id")
    if order_id:
        order_id_select = f"{order_id} AS order_id,"
        order_count_expr = "COUNT(DISTINCT order_id)"
    else:
        order_id_select = ""
        order_count_expr = "COUNT(*)"
    history_filter = ""
    if source.get("history_days"):
        history_filter = f"\n      AND {columns['order_time']} >= DATE_SUB(CURRENT_DATE(), INTERVAL {int(source['history_days'])} DAY)"

    return f"""
WITH base AS (
    SELECT
        {columns["order_time"]} AS order_time,
        CASE
            WHEN {columns["order_source"]} = '{source["in_store_source"]}' THEN 'in_store'
            WHEN {columns["order_source"]} = '{source["delivery_source"]}' THEN 'delivery'
            ELSE 'other'
        END AS channel,
        {columns["store_id"]} AS store_id,
        {columns["store_name"]} AS store_name,
        {columns["district"]} AS district,
        {columns["store_city"]} AS store_city,
        {order_id_select}
        {columns["qty"]} AS qty,
        {columns["gross_sales"]} AS gross_sales
    FROM {source["table"]}
    WHERE LOWER({columns["state"]}) = LOWER('{source["paid_state"]}')
      {history_filter}
)
SELECT
    DATE_TRUNC('hour', order_time) AS order_hour,
    store_id,
    store_name,
    district,
    store_city,
    channel,
    SUM(qty) AS qty_sum,
    SUM(gross_sales) AS gross_sales_sum,
    {order_count_expr} AS order_count
FROM base
WHERE channel IN ('in_store', 'delivery')
GROUP BY
    DATE_TRUNC('hour', order_time),
    store_id,
    store_name,
    district,
    store_city,
    channel
"""


def _get_active_spark() -> Any:
    try:
        from pyspark.sql import SparkSession
    except ImportError as exc:
        raise RuntimeError("pyspark is required for use_spark=True.") from exc

    spark = SparkSession.getActiveSession()
    if spark is None:
        spark = SparkSession.builder.getOrCreate()
    return spark

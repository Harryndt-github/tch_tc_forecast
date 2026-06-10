CREATE SCHEMA IF NOT EXISTS lakehouse_tch.ai_forecast;

CREATE TABLE IF NOT EXISTS lakehouse_tch.ai_forecast.store_hourly_forecast_30d (
    forecast_date DATE,
    forecast_hour INT,
    store_id STRING,
    store_name STRING,
    district STRING,
    store_city STRING,
    channel STRING,
    forecast_qty_sum DOUBLE,
    forecast_gross_sales_sum DOUBLE,
    forecast_order_count DOUBLE,
    model_version STRING,
    created_at STRING
)
USING DELTA;


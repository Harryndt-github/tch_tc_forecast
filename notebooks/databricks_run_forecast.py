# Databricks notebook source
# MAGIC %md
# MAGIC # TCH Forecast 30 Days
# MAGIC
# MAGIC Notebook này chạy pipeline forecast trực tiếp trên Databricks/Lakehouse.
# MAGIC Kết quả được lưu tại:
# MAGIC
# MAGIC - `/dbfs/tmp/tch_forecast_outputs/forecast_30d.csv`
# MAGIC - `/dbfs/tmp/tch_forecast_outputs/backtest_metrics.csv`
# MAGIC - Spark table `lakehouse_tch.ai_forecast.store_hourly_forecast_30d`

# COMMAND ----------

# MAGIC %pip install scikit-learn pyyaml joblib

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys

repo_src_path = "/Workspace/Repos/tch_forecast/src"
if repo_src_path not in sys.path:
    sys.path.insert(0, repo_src_path)

# Nếu upload project vào DBFS thay vì Repo, đổi thành:
# sys.path.insert(0, "/dbfs/path/to/tch_forecast/src")

# COMMAND ----------

from tch_forecast.pipeline import run_train_forecast

outputs = run_train_forecast(
    input_path=None,
    output_dir="/dbfs/tmp/tch_forecast_outputs",
    horizon_days=30,
    config_path="/Workspace/Repos/tch_forecast/configs/config.yaml",
    use_spark=True,
    spark=spark,
)

outputs

# COMMAND ----------

forecast_pdf = spark.read.option("header", True).option("inferSchema", True).csv(
    "/tmp/tch_forecast_outputs/forecast_30d.csv"
)

spark.sql("CREATE SCHEMA IF NOT EXISTS lakehouse_tch.ai_forecast")

(
    forecast_pdf.write
    .mode("overwrite")
    .format("delta")
    .saveAsTable("lakehouse_tch.ai_forecast.store_hourly_forecast_30d")
)

display(forecast_pdf)

# COMMAND ----------

metrics_pdf = spark.read.option("header", True).option("inferSchema", True).csv(
    "/tmp/tch_forecast_outputs/backtest_metrics.csv"
)

display(metrics_pdf)


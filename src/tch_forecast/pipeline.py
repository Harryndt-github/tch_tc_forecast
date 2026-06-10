from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tch_forecast.backtest import run_holdout_backtest
from tch_forecast.cluster_ml import run_cluster_ml_forecast
from tch_forecast.config import load_config
from tch_forecast.data import (
    read_hourly_aggregates_from_spark,
    read_hourly_aggregates_from_starrocks,
    read_transactions,
)
from tch_forecast.features import (
    GROUP_COLUMNS,
    TARGET_COLUMNS,
    TIME_COLUMN,
    FeatureSpec,
    build_future_frame,
    make_supervised_features,
    prepare_hourly_frame,
)
from tch_forecast.modeling import apply_residual_correction, predict_recursive, train_models
from tch_forecast.seasonal import forecast_with_seasonal_profile, run_seasonal_backtest


def run_train_forecast(
    *,
    input_path: str | None,
    output_dir: str,
    horizon_days: int = 30,
    config_path: str | None = None,
    use_spark: bool = False,
    use_starrocks: bool = False,
    starrocks_user: str | None = None,
    starrocks_password: str | None = None,
    model_type: str = "seasonal",
    spark=None,
) -> dict[str, str]:
    config = load_config(config_path)
    model_version = datetime.now(timezone.utc).strftime("tch_forecast_%Y%m%d_%H%M%S")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    if use_starrocks:
        aggregate = read_hourly_aggregates_from_starrocks(
            config,
            user=starrocks_user,
            password=starrocks_password,
        )
        print(f"Loaded hourly aggregate rows from StarRocks: {len(aggregate):,}")
        hourly = prepare_hourly_frame_from_aggregate(
            aggregate
        )
    elif use_spark:
        hourly = prepare_hourly_frame_from_aggregate(read_hourly_aggregates_from_spark(config, spark=spark))
    else:
        raw = read_transactions(input_path, use_spark=False)
        hourly = prepare_hourly_frame(raw, config)
    hourly.to_csv(output / "hourly_training_frame.csv", index=False)
    hourly_parquet = _write_optional_parquet(hourly, output / "hourly_training_frame.parquet")

    if model_type == "cluster_ml":
        future_frame = build_future_frame(hourly, horizon_days=horizon_days)
        cluster_result = run_cluster_ml_forecast(hourly, future_frame, config)
        metrics = cluster_result.metrics
        errors = cluster_result.errors
    elif model_type == "seasonal":
        metrics, errors = run_seasonal_backtest(hourly, int(config["model"]["validation_days"]))
    else:
        metrics, errors = run_holdout_backtest(hourly, config, model_version)
    metrics.to_csv(output / "backtest_metrics.csv", index=False)
    errors.to_csv(output / "forecast_error_tracking.csv", index=False)

    if model_type == "cluster_ml":
        forecast = cluster_result.forecast
        (output / "model").mkdir(parents=True, exist_ok=True)
    elif model_type == "seasonal":
        future_frame = build_future_frame(hourly, horizon_days=horizon_days)
        forecast = forecast_with_seasonal_profile(hourly, future_frame)
        (output / "model").mkdir(parents=True, exist_ok=True)
    else:
        future_frame = build_future_frame(hourly, horizon_days=horizon_days)
        spec = FeatureSpec(
            lag_hours=tuple(config["model"]["lag_hours"]),
            rolling_windows=tuple(config["model"]["rolling_windows"]),
        )
        train_features = make_supervised_features(hourly, spec)
        bundle = train_models(train_features, config, model_version=model_version)
        bundle.save(output / "model")
        forecast = predict_recursive(hourly, future_frame, bundle)
    forecast = apply_residual_correction(forecast, errors)
    forecast = format_forecast_output(forecast, model_version)

    forecast.to_csv(output / "forecast_30d.csv", index=False)
    forecast_parquet = _write_optional_parquet(forecast, output / "forecast_30d.parquet")

    return {
        "hourly_training_frame": str(output / "hourly_training_frame.csv"),
        "hourly_training_frame_parquet": str(hourly_parquet) if hourly_parquet else "",
        "backtest_metrics": str(output / "backtest_metrics.csv"),
        "forecast_error_tracking": str(output / "forecast_error_tracking.csv"),
        "forecast_csv": str(output / "forecast_30d.csv"),
        "forecast_parquet": str(forecast_parquet) if forecast_parquet else "",
        "model_dir": str(output / "model"),
    }


def format_forecast_output(forecast: pd.DataFrame, model_version: str) -> pd.DataFrame:
    output = forecast.copy()
    order_hour = pd.to_datetime(output[TIME_COLUMN])
    output["forecast_date"] = order_hour.dt.date
    output["forecast_hour"] = order_hour.dt.hour
    output["model_version"] = model_version
    output["created_at"] = datetime.now(timezone.utc).isoformat()

    rename_map = {target: f"forecast_{target}" for target in TARGET_COLUMNS}
    output = output.rename(columns=rename_map)
    columns = [
        "forecast_date",
        "forecast_hour",
        *GROUP_COLUMNS,
        *rename_map.values(),
        "model_version",
        "created_at",
    ]
    return output[columns]


def _write_optional_parquet(df: pd.DataFrame, path: Path) -> Path | None:
    try:
        df.to_parquet(path, index=False)
    except ImportError:
        return None
    return path


def prepare_hourly_frame_from_aggregate(hourly: pd.DataFrame) -> pd.DataFrame:
    from tch_forecast.features import complete_hourly_grid

    prepared = hourly.copy()
    prepared[TIME_COLUMN] = pd.to_datetime(prepared[TIME_COLUMN], errors="coerce")
    prepared = prepared.dropna(subset=[TIME_COLUMN, "store_id"])
    for target in TARGET_COLUMNS:
        prepared[target] = pd.to_numeric(prepared[target], errors="coerce").fillna(0.0)
    return complete_hourly_grid(prepared)

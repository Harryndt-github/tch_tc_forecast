from __future__ import annotations

import pandas as pd

from tch_forecast.features import GROUP_COLUMNS, TARGET_COLUMNS, TIME_COLUMN, FeatureSpec, make_supervised_features
from tch_forecast.modeling import compute_metrics, predict_recursive, train_models


def run_holdout_backtest(hourly: pd.DataFrame, config: dict, model_version: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_days = int(config["model"]["validation_days"])
    cutoff = pd.to_datetime(hourly[TIME_COLUMN]).max() - pd.Timedelta(days=validation_days)

    train_hourly = hourly[pd.to_datetime(hourly[TIME_COLUMN]) <= cutoff].copy()
    valid_hourly = hourly[pd.to_datetime(hourly[TIME_COLUMN]) > cutoff].copy()
    if train_hourly.empty or valid_hourly.empty:
        raise ValueError("Not enough data for holdout backtest.")

    spec = FeatureSpec(
        lag_hours=tuple(config["model"]["lag_hours"]),
        rolling_windows=tuple(config["model"]["rolling_windows"]),
    )
    train_features = make_supervised_features(train_hourly, spec)
    bundle = train_models(train_features, config, model_version=f"{model_version}_backtest")

    future_frame = valid_hourly[[TIME_COLUMN, *GROUP_COLUMNS]].copy()
    pred = predict_recursive(train_hourly, future_frame, bundle)

    actual = valid_hourly[[TIME_COLUMN, *GROUP_COLUMNS, *TARGET_COLUMNS]]
    joined = actual.merge(pred, on=[TIME_COLUMN, *GROUP_COLUMNS], suffixes=("_actual", "_forecast"))

    metrics = []
    for target in TARGET_COLUMNS:
        target_metrics = compute_metrics(joined[f"{target}_actual"], joined[f"{target}_forecast"])
        metrics.append({"target": target, **target_metrics})
        joined[f"{target}_residual"] = joined[f"{target}_actual"] - joined[f"{target}_forecast"]
        joined[f"{target}_error_pct"] = (
            (joined[f"{target}_forecast"] - joined[f"{target}_actual"])
            / joined[f"{target}_actual"].abs().clip(lower=1.0)
        )

    joined["hour"] = pd.to_datetime(joined[TIME_COLUMN]).dt.hour
    return pd.DataFrame(metrics), joined


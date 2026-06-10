from __future__ import annotations

import numpy as np
import pandas as pd

from tch_forecast.features import GROUP_COLUMNS, TARGET_COLUMNS, TIME_COLUMN
from tch_forecast.modeling import compute_metrics


def forecast_with_seasonal_profile(train_hourly: pd.DataFrame, future_frame: pd.DataFrame) -> pd.DataFrame:
    train = _with_calendar(train_hourly)
    future = _with_calendar(future_frame)
    keys = [*GROUP_COLUMNS, "day_of_week", "hour"]

    profile = train.groupby(keys, dropna=False)[list(TARGET_COLUMNS)].mean().reset_index()
    fallback_hour = train.groupby([*GROUP_COLUMNS, "hour"], dropna=False)[list(TARGET_COLUMNS)].mean().reset_index()
    fallback_group = train.groupby(list(GROUP_COLUMNS), dropna=False)[list(TARGET_COLUMNS)].mean().reset_index()
    fallback_channel = train.groupby(["channel", "day_of_week", "hour"], dropna=False)[list(TARGET_COLUMNS)].mean().reset_index()
    global_fallback = train[list(TARGET_COLUMNS)].mean()

    pred = future.merge(profile, on=keys, how="left")

    missing = pred[list(TARGET_COLUMNS)].isna().any(axis=1)
    if missing.any():
        pred = _fill_from_fallback(pred, fallback_hour, [*GROUP_COLUMNS, "hour"])

    missing = pred[list(TARGET_COLUMNS)].isna().any(axis=1)
    if missing.any():
        pred = _fill_from_fallback(pred, fallback_group, list(GROUP_COLUMNS))

    missing = pred[list(TARGET_COLUMNS)].isna().any(axis=1)
    if missing.any():
        pred = _fill_from_fallback(pred, fallback_channel, ["channel", "day_of_week", "hour"])

    for target in TARGET_COLUMNS:
        pred[target] = pred[target].fillna(global_fallback[target]).clip(lower=0)

    return pred[[TIME_COLUMN, *GROUP_COLUMNS, *TARGET_COLUMNS]]


def run_seasonal_backtest(hourly: pd.DataFrame, validation_days: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = pd.to_datetime(hourly[TIME_COLUMN]).max() - pd.Timedelta(days=validation_days)
    train = hourly[pd.to_datetime(hourly[TIME_COLUMN]) <= cutoff].copy()
    valid = hourly[pd.to_datetime(hourly[TIME_COLUMN]) > cutoff].copy()
    if train.empty or valid.empty:
        raise ValueError("Not enough data for seasonal backtest.")

    future = valid[[TIME_COLUMN, *GROUP_COLUMNS]].copy()
    pred = forecast_with_seasonal_profile(train, future)
    joined = valid[[TIME_COLUMN, *GROUP_COLUMNS, *TARGET_COLUMNS]].merge(
        pred,
        on=[TIME_COLUMN, *GROUP_COLUMNS],
        suffixes=("_actual", "_forecast"),
    )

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


def _with_calendar(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    dt = pd.to_datetime(output[TIME_COLUMN])
    output["day_of_week"] = dt.dt.dayofweek
    output["hour"] = dt.dt.hour
    return output


def _fill_from_fallback(pred: pd.DataFrame, fallback: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    fb = fallback.rename(columns={target: f"{target}_fallback" for target in TARGET_COLUMNS})
    merged = pred.merge(fb, on=keys, how="left")
    for target in TARGET_COLUMNS:
        merged[target] = np.where(merged[target].isna(), merged[f"{target}_fallback"], merged[target])
        merged = merged.drop(columns=[f"{target}_fallback"])
    return merged


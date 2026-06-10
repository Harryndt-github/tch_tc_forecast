from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tch_forecast.features import GROUP_COLUMNS, TARGET_COLUMNS, TIME_COLUMN
from tch_forecast.modeling import build_model, compute_metrics
from tch_forecast.seasonal import forecast_with_seasonal_profile


FEATURE_EXCLUDE = {TIME_COLUMN, "date", *TARGET_COLUMNS}


@dataclass
class ClusterResult:
    forecast: pd.DataFrame
    metrics: pd.DataFrame
    errors: pd.DataFrame


def run_cluster_ml_forecast(
    hourly: pd.DataFrame,
    future_frame: pd.DataFrame,
    config: dict,
) -> ClusterResult:
    validation_days = int(config["model"]["validation_days"])
    cutoff = pd.to_datetime(hourly[TIME_COLUMN]).max() - pd.Timedelta(days=validation_days)
    train = hourly[pd.to_datetime(hourly[TIME_COLUMN]) <= cutoff].copy()
    valid = hourly[pd.to_datetime(hourly[TIME_COLUMN]) > cutoff].copy()
    if train.empty or valid.empty:
        raise ValueError("Not enough data for cluster ML backtest.")

    backtest_pred = _predict_by_city(train, valid[[TIME_COLUMN, *GROUP_COLUMNS]], config)
    errors, metrics = _score_backtest(valid, backtest_pred)

    forecast = _predict_by_city(hourly, future_frame, config)
    return ClusterResult(forecast=forecast, metrics=metrics, errors=errors)


def _predict_by_city(train: pd.DataFrame, future: pd.DataFrame, config: dict) -> pd.DataFrame:
    forecasts = []
    cities = sorted(future["store_city"].dropna().astype(str).unique())
    for city in cities:
        train_city = train[train["store_city"].astype(str) == city].copy()
        future_city = future[future["store_city"].astype(str) == city].copy()
        if train_city.empty or future_city.empty:
            continue

        min_rows = int(config["model"].get("min_training_rows", 100))
        if len(train_city) < min_rows:
            forecasts.append(forecast_with_seasonal_profile(train, future_city))
            continue

        try:
            forecasts.append(_fit_predict_city(train_city, future_city, config))
        except Exception as exc:
            print(f"Cluster ML fallback to seasonal for city={city!r}: {exc}")
            forecasts.append(forecast_with_seasonal_profile(train_city, future_city))

    if not forecasts:
        raise ValueError("No city clusters were available for forecast.")
    return pd.concat(forecasts, ignore_index=True)


def _fit_predict_city(train_city: pd.DataFrame, future_city: pd.DataFrame, config: dict) -> pd.DataFrame:
    feature_builder = ProfileFeatureBuilder(train_city)
    train_features = feature_builder.transform(train_city, include_targets=True)
    future_features = feature_builder.transform(future_city, include_targets=False)

    max_rows = int(config["model"].get("max_rows_per_cluster", 0) or 0)
    if max_rows and len(train_features) > max_rows:
        train_features = (
            train_features.sort_values(TIME_COLUMN)
            .tail(max_rows)
            .reset_index(drop=True)
        )

    feature_columns = [col for col in train_features.columns if col not in FEATURE_EXCLUDE]
    output = future_features[[TIME_COLUMN, *GROUP_COLUMNS]].copy()
    for target in TARGET_COLUMNS:
        model = build_model(
            train_features[feature_columns],
            max_iter=int(config["model"].get("max_iter", 80)),
            random_state=int(config["model"].get("random_state", 42)),
        )
        model.fit(train_features[feature_columns], np.clip(train_features[target].astype(float), 0, None))
        output[target] = np.clip(model.predict(future_features[feature_columns]), 0, None)
    return output


def _score_backtest(valid: pd.DataFrame, pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    joined = valid[[TIME_COLUMN, *GROUP_COLUMNS, *TARGET_COLUMNS]].merge(
        pred,
        on=[TIME_COLUMN, *GROUP_COLUMNS],
        suffixes=("_actual", "_forecast"),
    )
    joined["hour"] = pd.to_datetime(joined[TIME_COLUMN]).dt.hour

    metric_rows = []
    for target in TARGET_COLUMNS:
        all_metrics = compute_metrics(joined[f"{target}_actual"], joined[f"{target}_forecast"])
        metric_rows.append({"cluster": "ALL", "target": target, **all_metrics})

    for city, city_df in joined.groupby("store_city", dropna=False):
        for target in TARGET_COLUMNS:
            city_metrics = compute_metrics(city_df[f"{target}_actual"], city_df[f"{target}_forecast"])
            metric_rows.append({"cluster": city, "target": target, **city_metrics})

    for target in TARGET_COLUMNS:
        joined[f"{target}_residual"] = joined[f"{target}_actual"] - joined[f"{target}_forecast"]
        joined[f"{target}_error_pct"] = (
            (joined[f"{target}_forecast"] - joined[f"{target}_actual"])
            / joined[f"{target}_actual"].abs().clip(lower=1.0)
        )

    return joined, pd.DataFrame(metric_rows)


class ProfileFeatureBuilder:
    def __init__(self, train: pd.DataFrame) -> None:
        self.train = _with_calendar(train)
        self.global_means = self.train[list(TARGET_COLUMNS)].mean()
        self.profile_store_dow_hour = self._profile([*GROUP_COLUMNS, "day_of_week", "hour"], "profile_store_dow_hour")
        self.profile_store_hour = self._profile([*GROUP_COLUMNS, "hour"], "profile_store_hour")
        self.profile_store = self._profile(list(GROUP_COLUMNS), "profile_store")
        self.profile_channel_dow_hour = self._profile(["channel", "day_of_week", "hour"], "profile_channel_dow_hour")
        self.recent_7d = self._recent(days=7, prefix="recent_7d")
        self.recent_28d = self._recent(days=28, prefix="recent_28d")

    def transform(self, frame: pd.DataFrame, *, include_targets: bool) -> pd.DataFrame:
        output = _with_calendar(frame)
        output = self._merge_profile(output, self.profile_store_dow_hour, [*GROUP_COLUMNS, "day_of_week", "hour"])
        output = self._merge_profile(output, self.profile_store_hour, [*GROUP_COLUMNS, "hour"])
        output = self._merge_profile(output, self.profile_store, list(GROUP_COLUMNS))
        output = self._merge_profile(output, self.profile_channel_dow_hour, ["channel", "day_of_week", "hour"])
        output = self._merge_profile(output, self.recent_7d, list(GROUP_COLUMNS))
        output = self._merge_profile(output, self.recent_28d, list(GROUP_COLUMNS))

        for col in output.columns:
            if col.endswith(tuple(f"_{target}" for target in TARGET_COLUMNS)):
                output[col] = pd.to_numeric(output[col], errors="coerce")

        for target in TARGET_COLUMNS:
            profile_cols = [col for col in output.columns if col.endswith(f"_{target}")]
            for col in profile_cols:
                output[col] = output[col].fillna(self.global_means[target])

        if include_targets:
            return output.dropna(subset=list(TARGET_COLUMNS)).reset_index(drop=True)
        return output.reset_index(drop=True)

    def _profile(self, keys: list[str], prefix: str) -> pd.DataFrame:
        profile = self.train.groupby(keys, dropna=False)[list(TARGET_COLUMNS)].mean().reset_index()
        return profile.rename(columns={target: f"{prefix}_{target}" for target in TARGET_COLUMNS})

    def _recent(self, *, days: int, prefix: str) -> pd.DataFrame:
        cutoff = pd.to_datetime(self.train[TIME_COLUMN]).max() - pd.Timedelta(days=days)
        recent = self.train[pd.to_datetime(self.train[TIME_COLUMN]) > cutoff]
        if recent.empty:
            recent = self.train
        profile = recent.groupby(list(GROUP_COLUMNS), dropna=False)[list(TARGET_COLUMNS)].mean().reset_index()
        return profile.rename(columns={target: f"{prefix}_{target}" for target in TARGET_COLUMNS})

    @staticmethod
    def _merge_profile(output: pd.DataFrame, profile: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
        return output.merge(profile, on=keys, how="left")


def _with_calendar(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()
    dt = pd.to_datetime(output[TIME_COLUMN])
    output["hour"] = dt.dt.hour
    output["day_of_week"] = dt.dt.dayofweek
    output["day_of_month"] = dt.dt.day
    output["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    output["month"] = dt.dt.month
    output["is_weekend"] = output["day_of_week"].isin([5, 6]).astype(int)
    output["is_month_start"] = dt.dt.is_month_start.astype(int)
    output["is_month_end"] = dt.dt.is_month_end.astype(int)
    output["is_payday_period"] = output["day_of_month"].isin([28, 29, 30, 31, 1, 2, 3, 14, 15]).astype(int)
    return output


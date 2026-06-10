from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureSpec:
    lag_hours: tuple[int, ...] = (1, 2, 24, 48, 168)
    rolling_windows: tuple[int, ...] = (3, 6, 24, 168)


TARGET_COLUMNS = ("qty_sum", "gross_sales_sum", "order_count")
GROUP_COLUMNS = ("store_id", "store_name", "district", "store_city", "channel")
TIME_COLUMN = "order_hour"


def prepare_hourly_frame(raw: pd.DataFrame, config: dict) -> pd.DataFrame:
    columns = config["columns"]
    df = raw.copy()

    required = [
        columns["order_time"],
        columns["order_source"],
        columns["store_id"],
        columns["store_name"],
        columns["district"],
        columns["store_city"],
        columns["qty"],
        columns["gross_sales"],
        columns["state"],
    ]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[df[columns["state"]].astype(str).str.lower() == config["source"]["paid_state"].lower()].copy()
    df[columns["order_time"]] = pd.to_datetime(df[columns["order_time"]], errors="coerce")
    df = df.dropna(subset=[columns["order_time"], columns["store_id"]])

    df["channel"] = np.select(
        [
            df[columns["order_source"]].eq(config["source"]["in_store_source"]),
            df[columns["order_source"]].eq(config["source"]["delivery_source"]),
        ],
        ["in_store", "delivery"],
        default="other",
    )
    df = df[df["channel"].isin(["in_store", "delivery"])].copy()
    df[TIME_COLUMN] = df[columns["order_time"]].dt.floor("h")

    bill_col = _find_bill_column(df, columns.get("bill_id_candidates", []))
    if bill_col is None:
        warnings.warn(
            "No bill/order id column found. order_count will fallback to detail line count.",
            stacklevel=2,
        )
        df["_order_id_for_count"] = np.arange(len(df))
        bill_col = "_order_id_for_count"

    agg = (
        df.groupby([TIME_COLUMN, *GROUP_COLUMNS], dropna=False)
        .agg(
            qty_sum=(columns["qty"], "sum"),
            gross_sales_sum=(columns["gross_sales"], "sum"),
            order_count=(bill_col, "nunique"),
        )
        .reset_index()
    )

    return complete_hourly_grid(agg)


def complete_hourly_grid(hourly: pd.DataFrame) -> pd.DataFrame:
    if hourly.empty:
        raise ValueError("No paid in-store/delivery transactions available after filtering.")

    min_hour = hourly[TIME_COLUMN].min()
    max_hour = hourly[TIME_COLUMN].max()
    all_hours = pd.date_range(min_hour, max_hour, freq="h")
    groups = hourly[list(GROUP_COLUMNS)].drop_duplicates()

    grid = groups.merge(pd.DataFrame({TIME_COLUMN: all_hours}), how="cross")
    complete = grid.merge(hourly, on=[TIME_COLUMN, *GROUP_COLUMNS], how="left")
    for target in TARGET_COLUMNS:
        complete[target] = complete[target].fillna(0.0)
    return complete.sort_values([*GROUP_COLUMNS, TIME_COLUMN]).reset_index(drop=True)


def make_supervised_features(
    hourly: pd.DataFrame,
    spec: FeatureSpec | None = None,
    *,
    include_targets: bool = True,
) -> pd.DataFrame:
    spec = spec or FeatureSpec()
    df = hourly.sort_values([*GROUP_COLUMNS, TIME_COLUMN]).copy()
    add_calendar_features(df)

    grouped = df.groupby(list(GROUP_COLUMNS), dropna=False, sort=False)
    for target in TARGET_COLUMNS:
        for lag in spec.lag_hours:
            df[f"{target}_lag_{lag}h"] = grouped[target].shift(lag)
        for window in spec.rolling_windows:
            df[f"{target}_roll_mean_{window}h"] = grouped[target].transform(
                lambda series: series.shift(1).rolling(window).mean()
            )
            df[f"{target}_roll_std_{window}h"] = grouped[target].transform(
                lambda series: series.shift(1).rolling(window).std()
            )

    feature_df = df
    if include_targets:
        return feature_df.dropna().reset_index(drop=True)
    return feature_df.reset_index(drop=True)


def add_calendar_features(df: pd.DataFrame) -> None:
    dt = pd.to_datetime(df[TIME_COLUMN])
    df["date"] = dt.dt.date
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["day_of_month"] = dt.dt.day
    df["week_of_year"] = dt.dt.isocalendar().week.astype(int)
    df["month"] = dt.dt.month
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_month_start"] = dt.dt.is_month_start.astype(int)
    df["is_month_end"] = dt.dt.is_month_end.astype(int)
    df["is_payday_period"] = df["day_of_month"].isin([28, 29, 30, 31, 1, 2, 3, 14, 15]).astype(int)


def build_future_frame(hourly: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    last_hour = pd.to_datetime(hourly[TIME_COLUMN]).max()
    future_hours = pd.date_range(last_hour + pd.Timedelta(hours=1), periods=horizon_days * 24, freq="h")
    groups = hourly[list(GROUP_COLUMNS)].drop_duplicates()
    return groups.merge(pd.DataFrame({TIME_COLUMN: future_hours}), how="cross")


def append_future_history(hourly: pd.DataFrame, future: pd.DataFrame) -> pd.DataFrame:
    future_values = future.copy()
    for target in TARGET_COLUMNS:
        future_values[target] = np.nan
    return pd.concat([hourly, future_values], ignore_index=True, sort=False)


def _find_bill_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    return None

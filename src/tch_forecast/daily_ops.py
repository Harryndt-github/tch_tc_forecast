from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from tch_forecast.config import load_config
from tch_forecast.data import read_hourly_aggregates_from_starrocks
from tch_forecast.features import GROUP_COLUMNS, TARGET_COLUMNS, TIME_COLUMN
from tch_forecast.model_self_improvement import (
    apply_strategy_to_forecast_file,
    update_self_improvement_strategy,
)
from tch_forecast.pipeline import run_train_forecast


FORECAST_METRIC_COLUMNS = {
    "qty_sum": "forecast_qty_sum",
    "gross_sales_sum": "forecast_gross_sales_sum",
    "order_count": "forecast_order_count",
}


def run_daily_update(
    *,
    output_dir: str,
    horizon_days: int = 30,
    config_path: str | None = None,
    model_type: str = "cluster_ml",
    use_starrocks: bool = True,
    starrocks_user: str | None = None,
    starrocks_password: str | None = None,
    min_qty: float = 1.0,
    min_gross_sales: float = 1000.0,
    min_order_count: float = 0.5,
) -> dict[str, str]:
    if not use_starrocks:
        raise ValueError("daily-update currently requires --use-starrocks to load actuals.")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)

    actuals = read_hourly_aggregates_from_starrocks(
        config,
        user=starrocks_user,
        password=starrocks_password,
    )
    actuals = _prepare_actuals(actuals)

    evaluation_outputs = evaluate_existing_forecast(output, actuals)

    forecast_outputs = run_train_forecast(
        input_path=None,
        output_dir=str(output),
        horizon_days=horizon_days,
        config_path=config_path,
        use_starrocks=True,
        starrocks_user=starrocks_user,
        starrocks_password=starrocks_password,
        model_type=model_type,
    )

    improvement_outputs = update_self_improvement_strategy(output, config)
    improved_forecast_outputs = apply_strategy_to_forecast_file(output)

    clean_outputs = clean_and_summarize_forecast(
        output,
        min_qty=min_qty,
        min_gross_sales=min_gross_sales,
        min_order_count=min_order_count,
    )

    return {
        **evaluation_outputs,
        **forecast_outputs,
        **improvement_outputs,
        **improved_forecast_outputs,
        **clean_outputs,
    }


def evaluate_existing_forecast(output: Path, actuals: pd.DataFrame) -> dict[str, str]:
    forecast_path = _resolve_existing_forecast(output)
    if forecast_path is None:
        return {}

    forecast = pd.read_csv(forecast_path)
    if forecast.empty:
        return {}

    forecast = _prepare_forecast_for_join(forecast)
    actuals = actuals.copy()

    min_hour = forecast[TIME_COLUMN].min()
    max_hour = min(forecast[TIME_COLUMN].max(), actuals[TIME_COLUMN].max())
    forecast = forecast[(forecast[TIME_COLUMN] >= min_hour) & (forecast[TIME_COLUMN] <= max_hour)].copy()
    actuals = actuals[(actuals[TIME_COLUMN] >= min_hour) & (actuals[TIME_COLUMN] <= max_hour)].copy()

    if forecast.empty or actuals.empty:
        return {}

    join_keys = [TIME_COLUMN, "store_id", "channel"]
    actual_cols = [TIME_COLUMN, "store_id", "channel", *TARGET_COLUMNS]
    comparison = forecast.merge(
        actuals[actual_cols],
        on=join_keys,
        how="left",
    )
    for target in TARGET_COLUMNS:
        comparison[target] = pd.to_numeric(comparison[target], errors="coerce").fillna(0.0)
        forecast_col = FORECAST_METRIC_COLUMNS[target]
        comparison[f"{target}_error"] = comparison[forecast_col] - comparison[target]
        comparison[f"{target}_abs_error"] = comparison[f"{target}_error"].abs()
        comparison[f"{target}_error_pct"] = comparison[f"{target}_error"] / comparison[target].abs().clip(lower=1.0)

    comparison["evaluated_at"] = datetime.now(timezone.utc).isoformat()
    comparison_path = output / "actual_vs_forecast_hourly.csv"
    _append_dedup(comparison, comparison_path, dedup_keys=[TIME_COLUMN, "store_id", "channel", "model_version"])

    accuracy = build_accuracy_by_level(comparison)
    accuracy_path = output / "actual_vs_forecast_accuracy_by_level.csv"
    _append_dedup(accuracy, accuracy_path, dedup_keys=["evaluated_at", "level", "target", "model_version"])

    return {
        "actual_vs_forecast_hourly": str(comparison_path),
        "actual_vs_forecast_accuracy_by_level": str(accuracy_path),
    }


def clean_and_summarize_forecast(
    output: Path,
    *,
    min_qty: float,
    min_gross_sales: float,
    min_order_count: float,
) -> dict[str, str]:
    forecast_path = output / "forecast_30d.csv"
    raw_path = output / "cluster_ml_forecast_30d_raw.csv"
    clean_path = output / "cluster_ml_forecast_30d.csv"
    removed_path = output / "cluster_ml_forecast_removed_low_signal.csv"
    filter_summary_path = output / "cluster_ml_forecast_filter_summary.csv"

    forecast = pd.read_csv(forecast_path)
    forecast.to_csv(raw_path, index=False)

    for col in FORECAST_METRIC_COLUMNS.values():
        forecast[col] = pd.to_numeric(forecast[col], errors="coerce").fillna(0.0)

    forecast["filter_reason"] = ""
    forecast.loc[forecast["forecast_qty_sum"] < min_qty, "filter_reason"] += "qty_below_threshold;"
    forecast.loc[forecast["forecast_gross_sales_sum"] < min_gross_sales, "filter_reason"] += "gross_below_threshold;"
    forecast.loc[forecast["forecast_order_count"] < min_order_count, "filter_reason"] += "order_below_threshold;"

    removed = forecast[forecast["filter_reason"].ne("")].copy()
    clean = forecast[forecast["filter_reason"].eq("")].drop(columns=["filter_reason"]).copy()
    removed.to_csv(removed_path, index=False)
    clean.to_csv(clean_path, index=False)
    clean.to_csv(forecast_path, index=False)
    clean.to_csv(output / "forecast_30d_clean.csv", index=False)

    _write_forecast_summaries(output, clean)

    summary = pd.DataFrame(
        [
            {"metric": "raw_rows", "value": len(forecast)},
            {"metric": "clean_rows", "value": len(clean)},
            {"metric": "removed_rows", "value": len(removed)},
            {"metric": "all_3_metrics_zero", "value": int(forecast[list(FORECAST_METRIC_COLUMNS.values())].eq(0).all(axis=1).sum())},
            {"metric": "qty_below_threshold", "value": int((forecast["forecast_qty_sum"] < min_qty).sum())},
            {"metric": "gross_below_threshold", "value": int((forecast["forecast_gross_sales_sum"] < min_gross_sales).sum())},
            {"metric": "order_below_threshold", "value": int((forecast["forecast_order_count"] < min_order_count).sum())},
        ]
    )
    summary.to_csv(filter_summary_path, index=False)

    return {
        "cluster_ml_forecast_30d_raw": str(raw_path),
        "cluster_ml_forecast_30d_clean": str(clean_path),
        "cluster_ml_forecast_removed_low_signal": str(removed_path),
        "cluster_ml_forecast_filter_summary": str(filter_summary_path),
    }


def build_accuracy_by_level(comparison: pd.DataFrame) -> pd.DataFrame:
    frame = comparison.copy()
    frame["forecast_date"] = pd.to_datetime(frame[TIME_COLUMN]).dt.date
    levels = {
        "daily_total": ["forecast_date"],
        "daily_channel": ["forecast_date", "channel"],
        "store_daily_channel": ["forecast_date", "store_id", "channel"],
        "store_hour_channel": [TIME_COLUMN, "store_id", "channel"],
    }

    rows = []
    model_version = frame["model_version"].iloc[0] if "model_version" in frame.columns and not frame.empty else ""
    evaluated_at = datetime.now(timezone.utc).isoformat()
    for level, columns in levels.items():
        for target, forecast_col in FORECAST_METRIC_COLUMNS.items():
            grouped = frame.groupby(columns, dropna=False)[[target, forecast_col]].sum()
            actual = grouped[target]
            forecast = grouped[forecast_col]
            diff = forecast - actual
            denom = max(actual.abs().sum(), 1.0)
            wape = diff.abs().sum() / denom
            rows.append(
                {
                    "evaluated_at": evaluated_at,
                    "model_version": model_version,
                    "level": level,
                    "target": target,
                    "wape": wape,
                    "bias": diff.sum() / denom,
                    "accuracy_1_minus_wape": 1 - wape,
                }
            )
    return pd.DataFrame(rows)


def _prepare_actuals(actuals: pd.DataFrame) -> pd.DataFrame:
    frame = actuals.copy()
    frame[TIME_COLUMN] = pd.to_datetime(frame[TIME_COLUMN], errors="coerce")
    frame = frame.dropna(subset=[TIME_COLUMN, "store_id", "channel"])
    frame["store_id"] = frame["store_id"].astype(str)
    for target in TARGET_COLUMNS:
        frame[target] = pd.to_numeric(frame[target], errors="coerce").fillna(0.0)
    return frame


def _prepare_forecast_for_join(forecast: pd.DataFrame) -> pd.DataFrame:
    frame = forecast.copy()
    frame[TIME_COLUMN] = pd.to_datetime(frame["forecast_date"].astype(str)) + pd.to_timedelta(frame["forecast_hour"], unit="h")
    frame["store_id"] = frame["store_id"].astype(str)
    for col in FORECAST_METRIC_COLUMNS.values():
        frame[col] = pd.to_numeric(frame[col], errors="coerce").fillna(0.0)
    return frame


def _resolve_existing_forecast(output: Path) -> Path | None:
    for name in ["cluster_ml_forecast_30d.csv", "forecast_30d.csv"]:
        path = output / name
        if path.exists():
            return path
    return None


def _append_dedup(frame: pd.DataFrame, path: Path, *, dedup_keys: list[str]) -> None:
    if path.exists():
        existing = pd.read_csv(path)
        combined = pd.concat([existing, frame], ignore_index=True, sort=False)
    else:
        combined = frame
    existing_keys = [key for key in dedup_keys if key in combined.columns]
    if existing_keys:
        combined = combined.drop_duplicates(subset=existing_keys, keep="last")
    combined.to_csv(path, index=False)


def _write_forecast_summaries(output: Path, forecast: pd.DataFrame) -> None:
    metric_cols = list(FORECAST_METRIC_COLUMNS.values())
    forecast.groupby("channel", as_index=False)[metric_cols].sum().to_csv(
        output / "cluster_ml_forecast_channel_summary.csv",
        index=False,
    )
    forecast.groupby(["forecast_date", "channel"], as_index=False)[metric_cols].sum().to_csv(
        output / "cluster_ml_forecast_daily_channel_summary.csv",
        index=False,
    )
    forecast.groupby(["store_id", "store_name", "store_city", "channel"], as_index=False)[metric_cols].sum().sort_values(
        "forecast_gross_sales_sum",
        ascending=False,
    ).to_csv(output / "cluster_ml_forecast_top_store_channel_summary.csv", index=False)

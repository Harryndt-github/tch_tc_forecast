from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


FORECAST_COLUMNS = {
    "qty_sum": "forecast_qty_sum",
    "gross_sales_sum": "forecast_gross_sales_sum",
    "order_count": "forecast_order_count",
}


def update_self_improvement_strategy(output_dir: str | Path, config: dict[str, Any]) -> dict[str, str]:
    output = Path(output_dir)
    settings = config.get("self_improvement", {})
    if not settings.get("enabled", True):
        return {}

    error_frame, source_name = _load_error_source(output)
    if error_frame.empty:
        return {}

    metrics = _build_cluster_metrics(
        error_frame,
        min_actual_sum=float(settings.get("min_actual_sum", 100.0)),
        target_wape=float(settings.get("target_wape", 0.05)),
    )
    strategy = _build_strategy(metrics, settings)
    strategy_path = output / "model_self_improvement_strategy.json"
    strategy_path.write_text(json.dumps(strategy, ensure_ascii=False, indent=2), encoding="utf-8")

    log_path = output / "model_self_improvement_log.csv"
    log_rows = _build_log_rows(strategy, metrics, source_name)
    _append_log(log_rows, log_path)

    metrics_path = output / "model_self_improvement_cluster_metrics.csv"
    metrics.to_csv(metrics_path, index=False)

    return {
        "model_self_improvement_strategy": str(strategy_path),
        "model_self_improvement_log": str(log_path),
        "model_self_improvement_cluster_metrics": str(metrics_path),
    }


def apply_strategy_to_forecast_file(output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    strategy_path = output / "model_self_improvement_strategy.json"
    forecast_path = output / "forecast_30d.csv"
    if not strategy_path.exists() or not forecast_path.exists():
        return {}

    strategy = json.loads(strategy_path.read_text(encoding="utf-8"))
    adjustments = strategy.get("adjustments", [])
    if not adjustments:
        return {}

    forecast = pd.read_csv(forecast_path)
    adjusted = apply_strategy_to_forecast(forecast, strategy)
    adjusted.to_csv(forecast_path, index=False)
    adjusted.to_csv(output / "forecast_30d_self_improved.csv", index=False)
    return {"forecast_30d_self_improved": str(output / "forecast_30d_self_improved.csv")}


def apply_strategy_to_forecast(forecast: pd.DataFrame, strategy: dict[str, Any]) -> pd.DataFrame:
    adjusted = forecast.copy()
    for forecast_col in FORECAST_COLUMNS.values():
        adjusted[forecast_col] = pd.to_numeric(adjusted[forecast_col], errors="coerce").fillna(0.0)

    for rule in strategy.get("adjustments", []):
        mask = (
            adjusted["store_city"].astype(str).eq(str(rule["store_city"]))
            & adjusted["channel"].astype(str).eq(str(rule["channel"]))
        )
        if not mask.any():
            continue

        for target, forecast_col in FORECAST_COLUMNS.items():
            factor = float(rule.get(f"{target}_factor", 1.0))
            adjusted.loc[mask, forecast_col] = adjusted.loc[mask, forecast_col] * factor

    adjusted["self_improvement_version"] = strategy.get("strategy_version", "")
    return adjusted


def _load_error_source(output: Path) -> tuple[pd.DataFrame, str]:
    actual_vs_path = output / "actual_vs_forecast_hourly.csv"
    if actual_vs_path.exists():
        frame = pd.read_csv(actual_vs_path)
        if not frame.empty:
            return frame, "actual_vs_forecast_hourly"

    backtest_path = output / "forecast_error_tracking.csv"
    if backtest_path.exists():
        frame = pd.read_csv(backtest_path)
        if not frame.empty:
            return frame, "forecast_error_tracking"

    return pd.DataFrame(), ""


def _build_cluster_metrics(error_frame: pd.DataFrame, *, min_actual_sum: float, target_wape: float) -> pd.DataFrame:
    frame = error_frame.copy()
    if "store_city" not in frame.columns or "channel" not in frame.columns:
        return pd.DataFrame()

    metric_rows = []
    for (store_city, channel), group in frame.groupby(["store_city", "channel"], dropna=False):
        row: dict[str, Any] = {
            "store_city": store_city,
            "channel": channel,
        }
        high_error = False
        for target, forecast_col in FORECAST_COLUMNS.items():
            actual_col = _resolve_actual_col(group, target)
            pred_col = _resolve_forecast_col(group, target, forecast_col)
            if actual_col is None or pred_col is None:
                continue

            actual = pd.to_numeric(group[actual_col], errors="coerce").fillna(0.0)
            pred = pd.to_numeric(group[pred_col], errors="coerce").fillna(0.0)
            diff = pred - actual
            actual_sum = float(actual.abs().sum())
            pred_sum = float(pred.sum())
            denom = max(actual_sum, 1.0)
            wape = float(diff.abs().sum() / denom)
            bias = float(diff.sum() / denom)
            factor = _safe_factor(actual_sum, pred_sum)

            row[f"{target}_actual_sum"] = actual_sum
            row[f"{target}_forecast_sum"] = pred_sum
            row[f"{target}_wape"] = wape
            row[f"{target}_bias"] = bias
            row[f"{target}_factor"] = factor
            if actual_sum >= min_actual_sum and wape > target_wape:
                high_error = True

        row["high_error_cluster"] = high_error
        metric_rows.append(row)

    return pd.DataFrame(metric_rows)


def _build_strategy(metrics: pd.DataFrame, settings: dict[str, Any]) -> dict[str, Any]:
    now = datetime.now(timezone.utc)
    max_adjustment = float(settings.get("max_adjustment", 0.2))
    min_factor = 1.0 - max_adjustment
    max_factor = 1.0 + max_adjustment

    adjustments = []
    if not metrics.empty:
        for _, row in metrics[metrics["high_error_cluster"].fillna(False)].iterrows():
            rule: dict[str, Any] = {
                "store_city": row["store_city"],
                "channel": row["channel"],
            }
            for target in FORECAST_COLUMNS:
                factor = float(row.get(f"{target}_factor", 1.0))
                rule[f"{target}_factor"] = min(max(factor, min_factor), max_factor)
            rule["reason"] = "high_wape_cluster_bias_correction"
            adjustments.append(rule)

    return {
        "strategy_version": f"self_improvement_{now.strftime('%Y%m%d_%H%M%S')}",
        "created_at": now.isoformat(),
        "target_wape": float(settings.get("target_wape", 0.05)),
        "max_adjustment": max_adjustment,
        "strategy": "city_channel_bias_factor",
        "adjustments": adjustments,
    }


def _build_log_rows(strategy: dict[str, Any], metrics: pd.DataFrame, source_name: str) -> pd.DataFrame:
    rows = []
    version = strategy["strategy_version"]
    created_at = strategy["created_at"]
    metric_lookup = {
        (str(row["store_city"]), str(row["channel"])): row
        for _, row in metrics.iterrows()
    } if not metrics.empty else {}

    if not strategy.get("adjustments"):
        rows.append(
            {
                "created_at": created_at,
                "strategy_version": version,
                "source": source_name,
                "store_city": "ALL",
                "channel": "ALL",
                "action": "no_adjustment_needed",
                "details": "No high-error cluster met the adjustment rule.",
            }
        )
        return pd.DataFrame(rows)

    for rule in strategy["adjustments"]:
        key = (str(rule["store_city"]), str(rule["channel"]))
        metric = metric_lookup.get(key, {})
        rows.append(
            {
                "created_at": created_at,
                "strategy_version": version,
                "source": source_name,
                "store_city": rule["store_city"],
                "channel": rule["channel"],
                "action": "apply_city_channel_bias_factor",
                "qty_sum_factor": rule.get("qty_sum_factor", 1.0),
                "gross_sales_sum_factor": rule.get("gross_sales_sum_factor", 1.0),
                "order_count_factor": rule.get("order_count_factor", 1.0),
                "qty_sum_wape": metric.get("qty_sum_wape", ""),
                "gross_sales_sum_wape": metric.get("gross_sales_sum_wape", ""),
                "order_count_wape": metric.get("order_count_wape", ""),
                "details": rule.get("reason", ""),
            }
        )
    return pd.DataFrame(rows)


def _append_log(rows: pd.DataFrame, log_path: Path) -> None:
    if log_path.exists():
        existing = pd.read_csv(log_path)
        rows = pd.concat([existing, rows], ignore_index=True, sort=False)
    rows.to_csv(log_path, index=False)


def _resolve_actual_col(frame: pd.DataFrame, target: str) -> str | None:
    candidates = [target, f"{target}_actual"]
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def _resolve_forecast_col(frame: pd.DataFrame, target: str, forecast_col: str) -> str | None:
    candidates = [forecast_col, f"{target}_forecast"]
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    return None


def _safe_factor(actual_sum: float, forecast_sum: float) -> float:
    if forecast_sum <= 0:
        return 1.0
    return actual_sum / forecast_sum


from __future__ import annotations

import argparse

from tch_forecast.daily_ops import run_daily_update
from tch_forecast.pipeline import run_train_forecast


def main() -> None:
    parser = argparse.ArgumentParser(description="TCH 30-day forecasting pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_forecast = subparsers.add_parser("train-forecast")
    train_forecast.add_argument("--input", dest="input_path", default=None)
    train_forecast.add_argument("--output", dest="output_dir", required=True)
    train_forecast.add_argument("--horizon-days", type=int, default=30)
    train_forecast.add_argument("--config", dest="config_path", default=None)
    train_forecast.add_argument("--use-spark", action="store_true")
    train_forecast.add_argument("--use-starrocks", action="store_true")
    train_forecast.add_argument("--starrocks-user", default=None)
    train_forecast.add_argument("--starrocks-password", default=None)
    train_forecast.add_argument("--model-type", choices=["seasonal", "ml", "cluster_ml"], default="seasonal")

    daily_update = subparsers.add_parser("daily-update")
    daily_update.add_argument("--output", dest="output_dir", required=True)
    daily_update.add_argument("--horizon-days", type=int, default=30)
    daily_update.add_argument("--config", dest="config_path", default=None)
    daily_update.add_argument("--use-starrocks", action="store_true")
    daily_update.add_argument("--starrocks-user", default=None)
    daily_update.add_argument("--starrocks-password", default=None)
    daily_update.add_argument("--model-type", choices=["cluster_ml"], default="cluster_ml")
    daily_update.add_argument("--min-qty", type=float, default=1.0)
    daily_update.add_argument("--min-gross-sales", type=float, default=1000.0)
    daily_update.add_argument("--min-order-count", type=float, default=0.5)

    args = parser.parse_args()
    if args.command == "train-forecast":
        outputs = run_train_forecast(
            input_path=args.input_path,
            output_dir=args.output_dir,
            horizon_days=args.horizon_days,
            config_path=args.config_path,
            use_spark=args.use_spark,
            use_starrocks=args.use_starrocks,
            starrocks_user=args.starrocks_user,
            starrocks_password=args.starrocks_password,
            model_type=args.model_type,
        )
        for name, path in outputs.items():
            print(f"{name}: {path}")
    elif args.command == "daily-update":
        outputs = run_daily_update(
            output_dir=args.output_dir,
            horizon_days=args.horizon_days,
            config_path=args.config_path,
            use_starrocks=args.use_starrocks,
            starrocks_user=args.starrocks_user,
            starrocks_password=args.starrocks_password,
            model_type=args.model_type,
            min_qty=args.min_qty,
            min_gross_sales=args.min_gross_sales,
            min_order_count=args.min_order_count,
        )
        for name, path in outputs.items():
            print(f"{name}: {path}")


if __name__ == "__main__":
    main()

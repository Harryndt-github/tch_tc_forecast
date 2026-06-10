from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from tch_forecast.features import GROUP_COLUMNS, TARGET_COLUMNS, TIME_COLUMN, FeatureSpec, add_calendar_features


EXCLUDE_COLUMNS = {TIME_COLUMN, "date", *TARGET_COLUMNS}


@dataclass
class ForecastModelBundle:
    models: dict[str, Pipeline]
    feature_columns: list[str]
    spec: FeatureSpec
    model_version: str

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "model_bundle.joblib")

    @classmethod
    def load(cls, path: str | Path) -> "ForecastModelBundle":
        return joblib.load(Path(path) / "model_bundle.joblib")


def train_models(feature_df: pd.DataFrame, config: dict, model_version: str) -> ForecastModelBundle:
    min_rows = int(config["model"]["min_training_rows"])
    if len(feature_df) < min_rows:
        raise ValueError(f"Not enough training rows. Required {min_rows}, got {len(feature_df)}.")

    feature_columns = infer_feature_columns(feature_df)
    models: dict[str, Pipeline] = {}
    for target in TARGET_COLUMNS:
        y = np.clip(feature_df[target].astype(float), a_min=0, a_max=None)
        model = build_model(
            feature_df[feature_columns],
            max_iter=int(config["model"].get("max_iter", 120)),
            random_state=int(config["model"].get("random_state", 42)),
        )
        model.fit(feature_df[feature_columns], y)
        models[target] = model

    spec = FeatureSpec(
        lag_hours=tuple(config["model"]["lag_hours"]),
        rolling_windows=tuple(config["model"]["rolling_windows"]),
    )
    return ForecastModelBundle(models=models, feature_columns=feature_columns, spec=spec, model_version=model_version)


def build_model(X: pd.DataFrame, *, max_iter: int = 120, random_state: int = 42) -> Pipeline:
    categorical_columns = [
        col
        for col in X.columns
        if col in GROUP_COLUMNS or X[col].dtype == "object" or str(X[col].dtype) == "category"
    ]
    numeric_columns = [col for col in X.columns if col not in categorical_columns]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                ),
                categorical_columns,
            ),
            ("num", SimpleImputer(strategy="median"), numeric_columns),
        ],
        remainder="drop",
    )
    regressor = HistGradientBoostingRegressor(
        learning_rate=0.06,
        max_iter=max_iter,
        max_leaf_nodes=31,
        l2_regularization=0.05,
        random_state=random_state,
    )
    return Pipeline([("preprocess", preprocessor), ("model", regressor)])


def predict_recursive(
    hourly_history: pd.DataFrame,
    future_frame: pd.DataFrame,
    bundle: ForecastModelBundle,
) -> pd.DataFrame:
    history = hourly_history.copy()
    predictions = []

    future_hours = sorted(pd.to_datetime(future_frame[TIME_COLUMN]).unique())
    group_keys = list(GROUP_COLUMNS)

    for hour in future_hours:
        current = future_frame[pd.to_datetime(future_frame[TIME_COLUMN]) == hour].copy()
        for target in TARGET_COLUMNS:
            current[target] = np.nan

        combined = pd.concat([history, current], ignore_index=True, sort=False)
        rows = _features_for_last_hour(combined, bundle.spec, hour)

        for target, model in bundle.models.items():
            pred = model.predict(rows[bundle.feature_columns])
            rows[target] = np.clip(pred, a_min=0, a_max=None)

        output_cols = [TIME_COLUMN, *group_keys, *TARGET_COLUMNS]
        predictions.append(rows[output_cols])
        history = pd.concat([history, rows[output_cols]], ignore_index=True, sort=False)

    forecast = pd.concat(predictions, ignore_index=True)
    return forecast


def apply_residual_correction(forecast: pd.DataFrame, errors: pd.DataFrame) -> pd.DataFrame:
    if errors.empty:
        return forecast

    corrected = forecast.copy()
    keys = ["store_id", "channel", "hour"]
    corrected["hour"] = pd.to_datetime(corrected[TIME_COLUMN]).dt.hour

    residuals = (
        errors.groupby(keys, dropna=False)[[f"{target}_residual" for target in TARGET_COLUMNS]]
        .mean()
        .reset_index()
    )
    corrected = corrected.merge(residuals, on=keys, how="left")

    for target in TARGET_COLUMNS:
        residual_col = f"{target}_residual"
        corrected[target] = np.clip(corrected[target] + corrected[residual_col].fillna(0), a_min=0, a_max=None)
        corrected = corrected.drop(columns=[residual_col])

    return corrected.drop(columns=["hour"])


def compute_metrics(actual: pd.Series, forecast: pd.Series) -> dict[str, float]:
    actual = actual.astype(float)
    forecast = forecast.astype(float)
    error = forecast - actual
    denom = np.maximum(np.abs(actual).sum(), 1.0)
    non_zero = actual.abs() > 1e-9
    mape = np.mean(np.abs(error[non_zero] / actual[non_zero])) if non_zero.any() else np.nan
    return {
        "mae": float(mean_absolute_error(actual, forecast)),
        "rmse": float(np.sqrt(mean_squared_error(actual, forecast))),
        "wape": float(np.abs(error).sum() / denom),
        "mape": float(mape) if not np.isnan(mape) else np.nan,
        "bias": float(error.sum() / denom),
    }


def infer_feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in df.columns if col not in EXCLUDE_COLUMNS]


def _features_for_last_hour(combined: pd.DataFrame, spec: FeatureSpec, hour: pd.Timestamp) -> pd.DataFrame:
    df = combined.sort_values([*GROUP_COLUMNS, TIME_COLUMN]).copy()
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
    return df[pd.to_datetime(df[TIME_COLUMN]) == hour].reset_index(drop=True)

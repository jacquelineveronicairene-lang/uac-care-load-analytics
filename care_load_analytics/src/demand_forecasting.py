"""Time-series demand forecasting module for UAC System Care Load.

Implements chronological train/test validation (zero data leakage) across
four interpretable forecasting models:
1. Moving Average (7-day baseline)
2. Exponential Smoothing (Holt-Winters additive damped trend + weekly seasonality)
3. SARIMA (Seasonal ARIMA with weekly cycle)
4. Lagged Ridge Regression (recursive multi-step forecast with calendar features)

Selects the best model by out-of-sample RMSE and generates future horizon
forecasts with 95% confidence intervals.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.model_evaluation import evaluate_models_table


def _forecast_moving_average(train: pd.Series, steps: int, window: int = 7) -> np.ndarray:
    """Iterative moving average baseline forecast."""
    history = list(train.astype(float).values)
    preds = []
    for _ in range(steps):
        val = float(np.mean(history[-window:]))
        preds.append(val)
        history.append(val)
    return np.asarray(preds, dtype=float)


def _forecast_holt_winters(train: pd.Series, steps: int) -> np.ndarray:
    """Holt-Winters Exponential Smoothing with damped additive trend and 7-day seasonality."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            train.astype(float).values,
            trend="add",
            damped_trend=True,
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
    return np.asarray(model.forecast(steps), dtype=float)


def _forecast_sarima(train: pd.Series, steps: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seasonal ARIMA(1,1,1)(1,0,1,7) forecast with 95% confidence bounds."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(
            train.astype(float).values,
            order=(1, 1, 1),
            seasonal_order=(1, 0, 1, 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit(disp=False)
        res = model.get_forecast(steps=steps)
        mean_fc = np.asarray(res.predicted_mean, dtype=float)
        ci = np.asarray(res.conf_int(alpha=0.05), dtype=float)
    return mean_fc, ci[:, 0], ci[:, 1]


def _build_lag_features_from_history(history: list[float], date_val: pd.Timestamp) -> np.ndarray:
    """Construct leakage-free lag and calendar features for a single date."""
    lag_1 = history[-1]
    lag_2 = history[-2]
    lag_7 = history[-7]
    lag_14 = history[-14]
    roll_7 = float(np.mean(history[-7:]))
    roll_14 = float(np.mean(history[-14:]))
    dow = float(date_val.day_of_week)
    month = float(date_val.month)
    return np.array([lag_1, lag_2, lag_7, lag_14, roll_7, roll_14, dow, month], dtype=float)


def _forecast_lagged_ridge(
    train_df: pd.DataFrame,
    target_col: str,
    future_dates: pd.DatetimeIndex,
) -> np.ndarray:
    """Train Ridge Regression on strictly past lags and forecast recursively."""
    values = train_df[target_col].astype(float).tolist()
    dates = pd.to_datetime(train_df["date"]).tolist()

    X_rows, y_rows = [], []
    for i in range(14, len(values)):
        X_rows.append(_build_lag_features_from_history(values[:i], dates[i]))
        y_rows.append(values[i])

    X_train = np.vstack(X_rows)
    y_train = np.asarray(y_rows, dtype=float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    reg = Ridge(alpha=10.0, random_state=42)
    reg.fit(X_scaled, y_train)

    history = list(values)
    preds = []
    for dt in future_dates:
        feat = _build_lag_features_from_history(history, pd.Timestamp(dt)).reshape(1, -1)
        pred = float(reg.predict(scaler.transform(feat))[0])
        pred = max(0.0, pred)
        preds.append(pred)
        history.append(pred)

    return np.asarray(preds, dtype=float)


def run_forecasting_pipeline(
    daily_df: pd.DataFrame,
    target_col: str = "total_system_load",
    test_days: int = 90,
    forecast_horizon: int = 30,
    save_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Run chronological validation, model comparison, and future forecasting.

    Parameters
    ----------
    daily_df : pd.DataFrame
        Complete calendar-indexed daily dataframe.
    target_col : str, default "total_system_load"
        Target series to forecast (e.g., ``total_system_load``, ``hhs_care``,
        ``cbp_apprehended``).
    test_days : int, default 90
        Number of trailing days held out for chronological out-of-sample testing.
    forecast_horizon : int, default 30
        Number of future days to forecast beyond the last observed date.
    save_dir : str or Path, optional
        If provided, persists the evaluation summary and forecast artifact via joblib.

    Returns
    -------
    dict
        Contains ``evaluation_table``, ``best_model``, ``test_comparison_df``,
        ``future_forecast_df``, and ``split_info``.
    """
    df = daily_df.sort_values("date").reset_index(drop=True)
    if len(df) <= test_days + 30:
        raise ValueError("Dataset too short for the requested test_days split.")

    train_df = df.iloc[:-test_days].copy()
    test_df = df.iloc[-test_days:].copy()

    train_series = train_df[target_col].astype(float)
    test_series = test_df[target_col].astype(float)
    test_dates = pd.DatetimeIndex(test_df["date"])

    # 1. Generate out-of-sample test predictions for all 4 models
    pred_ma = _forecast_moving_average(train_series, steps=test_days, window=7)
    pred_hw = _forecast_holt_winters(train_series, steps=test_days)
    pred_sarima, _, _ = _forecast_sarima(train_series, steps=test_days)
    pred_ridge = _forecast_lagged_ridge(train_df, target_col, test_dates)

    predictions_map = {
        "Moving Average (7-Day)": np.clip(pred_ma, 0, None),
        "Holt-Winters (Exp. Smoothing)": np.clip(pred_hw, 0, None),
        "SARIMA (1,1,1)(1,0,1,7)": np.clip(pred_sarima, 0, None),
        "Ridge Regression (Lagged)": np.clip(pred_ridge, 0, None),
    }

    eval_table = evaluate_models_table(test_series.values, predictions_map)
    best_model_name = str(eval_table.iloc[0]["model"])
    best_rmse = float(eval_table.iloc[0]["rmse"])

    test_comparison_df = pd.DataFrame(
        {
            "date": test_df["date"].values,
            "actual": test_series.values,
            **predictions_map,
        }
    )

    # 2. Refit best model on full series and forecast future_horizon days
    full_series = df[target_col].astype(float)
    last_date = df["date"].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=forecast_horizon,
        freq="D",
    )

    if best_model_name == "Moving Average (7-Day)":
        future_mean = _forecast_moving_average(full_series, steps=forecast_horizon, window=7)
        half_width = 1.96 * best_rmse * np.sqrt(np.arange(1, forecast_horizon + 1) / 7.0)
        lower_ci = future_mean - half_width
        upper_ci = future_mean + half_width
    elif best_model_name == "Holt-Winters (Exp. Smoothing)":
        future_mean = _forecast_holt_winters(full_series, steps=forecast_horizon)
        half_width = 1.96 * best_rmse * np.sqrt(np.arange(1, forecast_horizon + 1) / 7.0)
        lower_ci = future_mean - half_width
        upper_ci = future_mean + half_width
    elif best_model_name == "SARIMA (1,1,1)(1,0,1,7)":
        future_mean, lower_ci, upper_ci = _forecast_sarima(full_series, steps=forecast_horizon)
    else:
        future_mean = _forecast_lagged_ridge(df, target_col, future_dates)
        half_width = 1.96 * best_rmse * np.sqrt(np.arange(1, forecast_horizon + 1) / 7.0)
        lower_ci = future_mean - half_width
        upper_ci = future_mean + half_width

    future_forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast": np.clip(np.round(future_mean, 1), 0, None),
            "lower_95": np.clip(np.round(lower_ci, 1), 0, None),
            "upper_95": np.clip(np.round(upper_ci, 1), 0, None),
        }
    )

    result = {
        "target_col": target_col,
        "best_model": best_model_name,
        "evaluation_table": eval_table,
        "test_comparison_df": test_comparison_df,
        "future_forecast_df": future_forecast_df,
        "split_info": {
            "train_rows": len(train_df),
            "test_rows": len(test_df),
            "train_start": str(train_df["date"].min().date()),
            "train_end": str(train_df["date"].max().date()),
            "test_start": str(test_df["date"].min().date()),
            "test_end": str(test_df["date"].max().date()),
            "forecast_horizon": forecast_horizon,
        },
    }

    if save_dir is not None:
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(result, out_dir / f"forecast_bundle_{target_col}.joblib")

    return result

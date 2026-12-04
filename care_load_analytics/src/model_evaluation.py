"""Forecasting evaluation metrics and residual error diagnostics module."""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_forecast_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    model_name: str = "Model",
) -> Dict[str, float | str]:
    """Compute MAE, RMSE, MAPE, R2, and bias for time-series forecasts.

    Parameters
    ----------
    y_true : array-like
        Actual observed values in the chronological test set.
    y_pred : array-like
        Predicted values aligned with ``y_true``.
    model_name : str
        Display name of the evaluated model.

    Returns
    -------
    dict
        Dictionary containing evaluation metrics and residual summaries.
    """
    actual = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    errors = actual - pred

    mae = float(mean_absolute_error(actual, pred))
    rmse = float(np.sqrt(mean_squared_error(actual, pred)))

    nonzero_mask = actual != 0
    if np.any(nonzero_mask):
        mape = float(
            np.mean(np.abs((actual[nonzero_mask] - pred[nonzero_mask]) / actual[nonzero_mask]))
            * 100.0
        )
    else:
        mape = np.nan

    r2 = float(r2_score(actual, pred)) if len(actual) > 1 else np.nan
    bias = float(np.mean(errors))
    error_std = float(np.std(errors))

    return {
        "model": model_name,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape_pct": round(mape, 2) if not np.isnan(mape) else np.nan,
        "r2": round(r2, 4) if not np.isnan(r2) else np.nan,
        "mean_error_bias": round(bias, 2),
        "error_std": round(error_std, 2),
    }


def evaluate_models_table(
    y_true: np.ndarray | pd.Series,
    predictions_by_model: Dict[str, np.ndarray],
) -> pd.DataFrame:
    """Compare multiple forecasting models on the same test set, sorted by RMSE."""
    rows = [
        compute_forecast_metrics(y_true, preds, model_name=name)
        for name, preds in predictions_by_model.items()
    ]
    df = pd.DataFrame(rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    return df

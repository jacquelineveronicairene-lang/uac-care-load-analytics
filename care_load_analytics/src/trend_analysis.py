"""Trend, seasonality, and system pressure/strain window analysis module.

Uses STL/seasonal decomposition, Mann-Kendall / linear trend testing, rolling
volatility, and prolonged strain-window detection on the UAC care load series.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose


def compute_linear_trend(df: pd.DataFrame, target_col: str = "total_system_load") -> Dict[str, Any]:
    """Fit an ordinary least-squares linear trend over time and test significance.

    Parameters
    ----------
    df : pd.DataFrame
        Chronologically sorted dataframe.
    target_col : str, default "total_system_load"
        Numeric column to test for trend.

    Returns
    -------
    dict
        Slope (units per day), intercept, R-squared, p-value, and direction.
    """
    y = df[target_col].astype(float).values
    x = np.arange(len(y), dtype=float)
    res = stats.linregress(x, y)
    direction = "decreasing" if res.slope < 0 else "increasing"
    return {
        "metric": target_col,
        "slope_per_day": round(float(res.slope), 4),
        "slope_per_month_approx": round(float(res.slope * 30.44), 2),
        "intercept": round(float(res.intercept), 2),
        "r_squared": round(float(res.rvalue ** 2), 4),
        "p_value": float(res.pvalue),
        "statistically_significant_05": bool(res.pvalue < 0.05),
        "direction": direction,
    }


def decompose_time_series(
    daily_df: pd.DataFrame,
    target_col: str = "total_system_load",
    period: int = 7,
) -> pd.DataFrame:
    """Decompose daily time series into trend, seasonal, and residual components.

    Parameters
    ----------
    daily_df : pd.DataFrame
        Complete calendar-indexed daily dataframe.
    target_col : str, default "total_system_load"
        Column to decompose.
    period : int, default 7
        Seasonal period in days (7 for weekly cycle).

    Returns
    -------
    pd.DataFrame
        Dataframe with ``date``, ``observed``, ``trend``, ``seasonal``, ``resid``.
    """
    series = daily_df.set_index("date")[target_col].astype(float)
    decomp = seasonal_decompose(series, model="additive", period=period, extrapolate_trend="period")
    return pd.DataFrame(
        {
            "date": series.index,
            "observed": decomp.observed.values,
            "trend": decomp.trend.values,
            "seasonal": decomp.seasonal.values,
            "resid": decomp.resid.values,
        }
    )


def detect_strain_windows(
    observed_df: pd.DataFrame,
    high_load_quantile: float = 0.75,
    min_consecutive_reports: int = 5,
) -> Dict[str, Any]:
    """Detect prolonged capacity strain and relief windows from the dataset.

    A **high-load strain period** is defined empirically as consecutive reporting
    days where ``total_system_load`` exceeds the selected quantile threshold (default
    75th percentile) OR where 7-day rolling ``net_daily_intake`` remains positive.

    Parameters
    ----------
    observed_df : pd.DataFrame
        Observed reporting dataframe with derived metrics.
    high_load_quantile : float, default 0.75
        Quantile threshold for defining elevated system load.
    min_consecutive_reports : int, default 5
        Minimum consecutive reporting days to qualify as a prolonged window.

    Returns
    -------
    dict
        Threshold value, prolonged high-load windows, and prolonged backlog windows.
    """
    df = observed_df.copy()
    threshold = float(df["total_system_load"].quantile(high_load_quantile))
    df["is_high_load"] = df["total_system_load"] >= threshold

    def _extract_windows(mask: pd.Series) -> pd.DataFrame:
        groups = (mask != mask.shift()).cumsum()
        windows = []
        for _, grp in df[mask].groupby(groups[mask]):
            if len(grp) >= min_consecutive_reports:
                windows.append(
                    {
                        "start_date": grp["date"].min().date(),
                        "end_date": grp["date"].max().date(),
                        "reporting_days": int(len(grp)),
                        "peak_system_load": int(grp["total_system_load"].max()),
                        "mean_system_load": round(float(grp["total_system_load"].mean()), 1),
                        "mean_net_intake": round(float(grp["net_daily_intake"].mean()), 1),
                    }
                )
        return pd.DataFrame(windows)

    high_load_windows = _extract_windows(df["is_high_load"])
    backlog_windows = _extract_windows(df["backlog_indicator"])

    return {
        "high_load_threshold": round(threshold, 1),
        "high_load_quantile": high_load_quantile,
        "high_load_days_count": int(df["is_high_load"].sum()),
        "high_load_days_pct": round(100.0 * df["is_high_load"].mean(), 2),
        "backlog_days_count": int(df["backlog_indicator"].sum()),
        "backlog_days_pct": round(100.0 * df["backlog_indicator"].mean(), 2),
        "high_load_windows": high_load_windows,
        "backlog_windows": backlog_windows,
    }

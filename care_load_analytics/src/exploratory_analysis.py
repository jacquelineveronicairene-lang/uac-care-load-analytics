"""Exploratory Data Analysis (EDA) module for UAC Care Load Analytics.

Provides descriptive statistics, correlation analysis, distribution summaries,
and comparative breakdowns across years, months, and weekdays.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from src.data_preprocessing import NUMERIC_BASE_COLUMNS


def compute_descriptive_stats(observed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for core and derived metrics.

    Parameters
    ----------
    observed_df : pd.DataFrame
        Cleaned observed dataframe with derived metrics.

    Returns
    -------
    pd.DataFrame
        Table with count, mean, std, min, Q1, median, Q3, max, IQR, skewness,
        and coefficient of variation (CV %).
    """
    cols = NUMERIC_BASE_COLUMNS + [
        "total_system_load",
        "net_daily_intake",
        "care_load_growth_rate",
        "discharge_offset_ratio",
    ]
    records = []
    for col in cols:
        s = observed_df[col].dropna()
        mean_val = float(s.mean())
        std_val = float(s.std())
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        cv = (std_val / abs(mean_val) * 100.0) if mean_val != 0 else np.nan
        records.append(
            {
                "metric": col,
                "count": int(len(s)),
                "mean": round(mean_val, 2),
                "std": round(std_val, 2),
                "min": round(float(s.min()), 2),
                "q1": round(q1, 2),
                "median": round(float(s.median()), 2),
                "q3": round(q3, 2),
                "max": round(float(s.max()), 2),
                "iqr": round(q3 - q1, 2),
                "skewness": round(float(s.skew()), 3),
                "cv_pct": round(cv, 2) if not np.isnan(cv) else np.nan,
            }
        )
    return pd.DataFrame(records)


def compute_correlation_matrix(observed_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Pearson correlation matrix among core and derived care load metrics."""
    cols = NUMERIC_BASE_COLUMNS + [
        "total_system_load",
        "net_daily_intake",
    ]
    return observed_df[cols].corr(method="pearson").round(4)


def compute_yearly_summary(observed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate care load and flow metrics by calendar year."""
    grouped = (
        observed_df.groupby("year", as_index=False)
        .agg(
            reporting_days=("date", "count"),
            total_apprehended=("cbp_apprehended", "sum"),
            mean_cbp_custody=("cbp_custody", "mean"),
            total_transfers=("cbp_transfers", "sum"),
            mean_hhs_care=("hhs_care", "mean"),
            peak_hhs_care=("hhs_care", "max"),
            total_discharges=("hhs_discharges", "sum"),
            mean_total_load=("total_system_load", "mean"),
            mean_net_intake=("net_daily_intake", "mean"),
        )
    )
    grouped["discharge_offset_ratio"] = np.where(
        grouped["total_transfers"] > 0,
        grouped["total_discharges"] / grouped["total_transfers"],
        np.nan,
    )
    return grouped.round(2)


def compute_monthly_summary(observed_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate care load and flow metrics by year-month."""
    grouped = (
        observed_df.groupby("year_month", as_index=False)
        .agg(
            reporting_days=("date", "count"),
            total_apprehended=("cbp_apprehended", "sum"),
            mean_cbp_custody=("cbp_custody", "mean"),
            total_transfers=("cbp_transfers", "sum"),
            mean_hhs_care=("hhs_care", "mean"),
            total_discharges=("hhs_discharges", "sum"),
            mean_total_load=("total_system_load", "mean"),
            mean_net_intake=("net_daily_intake", "mean"),
        )
    )
    grouped["discharge_offset_ratio"] = np.where(
        grouped["total_transfers"] > 0,
        grouped["total_discharges"] / grouped["total_transfers"],
        np.nan,
    )
    return grouped.round(2)


def compute_weekday_profile(observed_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze operational reporting patterns by day of week."""
    day_order = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ]
    grouped = (
        observed_df.groupby("day_of_week", as_index=False)
        .agg(
            reporting_days=("date", "count"),
            mean_apprehended=("cbp_apprehended", "mean"),
            mean_cbp_custody=("cbp_custody", "mean"),
            mean_transfers=("cbp_transfers", "mean"),
            mean_hhs_care=("hhs_care", "mean"),
            mean_discharges=("hhs_discharges", "mean"),
            mean_net_intake=("net_daily_intake", "mean"),
        )
    )
    grouped["day_of_week"] = pd.Categorical(
        grouped["day_of_week"], categories=day_order, ordered=True
    )
    return grouped.sort_values("day_of_week").reset_index(drop=True).round(2)


def compare_early_vs_late_timeline(observed_df: pd.DataFrame) -> Dict[str, pd.DataFrame | Dict[str, float]]:
    """Compare first half (early timeline) vs second half (late timeline)."""
    mid_idx = len(observed_df) // 2
    early = observed_df.iloc[:mid_idx]
    late = observed_df.iloc[mid_idx:]

    summary = pd.DataFrame(
        [
            {
                "period": f"Early ({early['date'].min().date()} to {early['date'].max().date()})",
                "observations": len(early),
                "mean_total_load": round(float(early["total_system_load"].mean()), 2),
                "mean_hhs_care": round(float(early["hhs_care"].mean()), 2),
                "mean_cbp_custody": round(float(early["cbp_custody"].mean()), 2),
                "mean_apprehended": round(float(early["cbp_apprehended"].mean()), 2),
                "mean_transfers": round(float(early["cbp_transfers"].mean()), 2),
                "mean_discharges": round(float(early["hhs_discharges"].mean()), 2),
                "mean_net_intake": round(float(early["net_daily_intake"].mean()), 2),
            },
            {
                "period": f"Late ({late['date'].min().date()} to {late['date'].max().date()})",
                "observations": len(late),
                "mean_total_load": round(float(late["total_system_load"].mean()), 2),
                "mean_hhs_care": round(float(late["hhs_care"].mean()), 2),
                "mean_cbp_custody": round(float(late["cbp_custody"].mean()), 2),
                "mean_apprehended": round(float(late["cbp_apprehended"].mean()), 2),
                "mean_transfers": round(float(late["cbp_transfers"].mean()), 2),
                "mean_discharges": round(float(late["hhs_discharges"].mean()), 2),
                "mean_net_intake": round(float(late["net_daily_intake"].mean()), 2),
            },
        ]
    )
    pct_change_load = (
        (late["total_system_load"].mean() - early["total_system_load"].mean())
        / early["total_system_load"].mean()
        * 100.0
    )
    return {
        "comparison_table": summary,
        "load_pct_change_early_to_late": round(float(pct_change_load), 2),
    }

"""Data quality checks, logical constraint validation, and outlier detection.

Validates the UAC care load dataset against structural, temporal, and
domain-specific logical constraints without altering or fabricating records.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from src.data_preprocessing import NUMERIC_BASE_COLUMNS


def check_missing_and_duplicates(raw_df: pd.DataFrame, observed_df: pd.DataFrame) -> Dict[str, Any]:
    """Inspect missing values, duplicate dates, and calendar reporting gaps.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw loaded dataframe (after dropping blank trailing rows).
    observed_df : pd.DataFrame
        Cleaned dataframe of observed reporting dates.

    Returns
    -------
    dict
        Summary of missing values, duplicates, and calendar gap counts.
    """
    raw_nulls = raw_df.isna().sum().to_dict()
    dup_dates = int(raw_df.duplicated(subset=["Date"]).sum()) if "Date" in raw_df.columns else 0

    min_date = observed_df["date"].min()
    max_date = observed_df["date"].max()
    total_calendar_days = int((max_date - min_date).days + 1)
    observed_days = int(len(observed_df))
    missing_calendar_days = total_calendar_days - observed_days

    full_range = pd.date_range(min_date, max_date, freq="D")
    missing_dates = full_range.difference(pd.DatetimeIndex(observed_df["date"]))
    missing_by_dow = pd.Series(missing_dates.day_name()).value_counts().to_dict()

    return {
        "raw_row_count": int(len(raw_df)),
        "observed_row_count": observed_days,
        "date_start": str(min_date.date()),
        "date_end": str(max_date.date()),
        "total_calendar_days": total_calendar_days,
        "missing_calendar_days": missing_calendar_days,
        "reporting_coverage_pct": round(100.0 * observed_days / total_calendar_days, 2),
        "duplicate_dates": dup_dates,
        "raw_null_counts": raw_nulls,
        "missing_dates_by_weekday": missing_by_dow,
    }


def validate_logical_constraints(observed_df: pd.DataFrame) -> Dict[str, Any]:
    """Validate domain-specific logical constraints on observed reporting days.

    Checks:
    1. Non-negativity of all count columns.
    2. ``cbp_transfers <= cbp_custody`` (flow out of CBP vs end-of-day CBP stock).
       Note: In daily operational reporting, transfers occur throughout a 24-hour
       window while CBP custody is an end-of-day snapshot; hence transfers can
       occasionally exceed end-of-day custody when turnover is high.
    3. ``hhs_discharges <= hhs_care`` (discharges vs active HHS care population).

    Returns
    -------
    dict
        Violation counts, percentages, and sample anomaly rows.
    """
    neg_counts = {
        col: int((observed_df[col] < 0).sum()) for col in NUMERIC_BASE_COLUMNS
    }

    transfers_gt_custody = observed_df[
        observed_df["cbp_transfers"] > observed_df["cbp_custody"]
    ].copy()
    discharges_gt_hhs = observed_df[
        observed_df["hhs_discharges"] > observed_df["hhs_care"]
    ].copy()

    return {
        "negative_value_counts": neg_counts,
        "transfers_gt_cbp_custody_count": int(len(transfers_gt_custody)),
        "transfers_gt_cbp_custody_pct": round(
            100.0 * len(transfers_gt_custody) / len(observed_df), 2
        ),
        "discharges_gt_hhs_care_count": int(len(discharges_gt_hhs)),
        "discharges_gt_hhs_care_pct": round(
            100.0 * len(discharges_gt_hhs) / len(observed_df), 2
        ),
        "transfer_anomaly_dates": transfers_gt_custody[
            ["date", "cbp_custody", "cbp_transfers", "cbp_apprehended"]
        ].head(15),
    }


def detect_outliers(observed_df: pd.DataFrame) -> pd.DataFrame:
    """Identify statistical outliers using IQR (1.5x) and Z-score (|z| > 3) rules.

    Parameters
    ----------
    observed_df : pd.DataFrame
        Cleaned observed dataframe with derived metrics.

    Returns
    -------
    pd.DataFrame
        Summary table of outlier counts and bounds per metric.
    """
    cols = NUMERIC_BASE_COLUMNS + ["total_system_load", "net_daily_intake"]
    rows = []
    for col in cols:
        s = observed_df[col].dropna()
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        iqr_outliers = int(((s < lower) | (s > upper)).sum())

        mean = float(s.mean())
        std = float(s.std())
        z_outliers = int((np.abs((s - mean) / std) > 3.0).sum()) if std > 0 else 0

        rows.append(
            {
                "metric": col,
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "iqr": round(iqr, 2),
                "iqr_lower_bound": round(lower, 2),
                "iqr_upper_bound": round(upper, 2),
                "iqr_outlier_count": iqr_outliers,
                "z_score_outlier_count": z_outliers,
            }
        )
    return pd.DataFrame(rows)


def run_full_validation(raw_df: pd.DataFrame, observed_df: pd.DataFrame) -> Dict[str, Any]:
    """Run all data quality, constraint, and outlier checks."""
    return {
        "completeness": check_missing_and_duplicates(raw_df, observed_df),
        "constraints": validate_logical_constraints(observed_df),
        "outliers": detect_outliers(observed_df),
    }

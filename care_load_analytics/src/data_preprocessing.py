"""Data ingestion, cleaning, daily indexing, and feature engineering for UAC data.

This module loads the raw U.S. Department of Health and Human Services (HHS)
and Customs and Border Protection (CBP) Unaccompanied Children daily dataset,
standardizes column names, parses comma-formatted numbers and dates, creates
a complete daily time-series index, and computes derived healthcare capacity
metrics.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

# Mapping from raw CSV column headers to clean, Python-friendly identifiers
RAW_TO_CLEAN_COLUMNS: Dict[str, str] = {
    "Date": "date",
    "Children apprehended and placed in CBP custody*": "cbp_apprehended",
    "Children in CBP custody": "cbp_custody",
    "Children transferred out of CBP custody": "cbp_transfers",
    "Children in HHS Care": "hhs_care",
    "Children discharged from HHS Care": "hhs_discharges",
}

CLEAN_TO_DISPLAY_NAMES: Dict[str, str] = {
    "date": "Date",
    "cbp_apprehended": "CBP Apprehensions (Daily Intake)",
    "cbp_custody": "Children in CBP Custody",
    "cbp_transfers": "Transfers out of CBP (to HHS)",
    "hhs_care": "Children in HHS Care",
    "hhs_discharges": "Discharges from HHS Care",
    "total_system_load": "Total System Load (CBP + HHS)",
    "net_daily_intake": "Net Daily HHS Intake (Transfers - Discharges)",
    "care_load_growth_rate": "Care Load Growth Rate (%)",
    "discharge_offset_ratio": "Discharge Offset Ratio",
}

NUMERIC_BASE_COLUMNS = [
    "cbp_apprehended",
    "cbp_custody",
    "cbp_transfers",
    "hhs_care",
    "hhs_discharges",
]


def load_raw_data(csv_path: str | Path) -> pd.DataFrame:
    """Load raw CSV file and drop completely blank trailing rows.

    Parameters
    ----------
    csv_path : str or Path
        Path to the raw UAC CSV file.

    Returns
    -------
    pd.DataFrame
        Raw dataframe with blank rows removed.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    # Remove trailing empty rows (e.g., ',,,,,') if present
    df = df.dropna(how="all").reset_index(drop=True)
    return df


def clean_and_standardize(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Clean dates, strip thousands separators, and sort chronologically.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw dataframe returned by ``load_raw_data``.

    Returns
    -------
    pd.DataFrame
        Cleaned, chronologically ordered dataframe on observed reporting dates.
    """
    df = raw_df.rename(columns=RAW_TO_CLEAN_COLUMNS).copy()

    expected_cols = ["date"] + NUMERIC_BASE_COLUMNS
    missing_cols = [c for c in expected_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()

    for col in NUMERIC_BASE_COLUMNS:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.sort_values("date").reset_index(drop=True)
    # Deduplicate if any duplicate dates exist, keeping the last reported value
    df = df.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    df["is_observed"] = True
    return df


def build_complete_daily_series(
    observed_df: pd.DataFrame,
    stock_interp_method: str = "linear",
    flow_fill_method: str = "ffill",
) -> pd.DataFrame:
    """Reindex observed dates onto a complete daily calendar (2023-2025).

    HHS UAC data is typically reported ~5 days per week (skipping Fridays/Saturdays
    and certain holidays). Continuous time-series models (ARIMA, Exponential
    Smoothing) require an evenly spaced daily index. Stock variables
    (``cbp_custody``, ``hhs_care``) are interpolated linearly across short gaps,
    while flow variables (``cbp_apprehended``, ``cbp_transfers``,
    ``hhs_discharges``) are forward-filled (or optionally interpolated) with an
    explicit ``is_observed`` flag so downstream analytics can distinguish real
    reports from imputed calendar days.

    Parameters
    ----------
    observed_df : pd.DataFrame
        Cleaned dataframe of observed reporting dates.
    stock_interp_method : str, default "linear"
        Interpolation method for stock counts (e.g., "linear", "ffill").
    flow_fill_method : str, default "ffill"
        Fill method for daily flow counts ("ffill" or "linear").

    Returns
    -------
    pd.DataFrame
        Complete daily dataframe with no calendar gaps.
    """
    full_idx = pd.date_range(
        start=observed_df["date"].min(),
        end=observed_df["date"].max(),
        freq="D",
    )
    daily = observed_df.set_index("date").reindex(full_idx)
    daily.index.name = "date"
    daily["is_observed"] = daily["is_observed"].fillna(False).astype(bool)

    stock_cols = ["cbp_custody", "hhs_care"]
    flow_cols = ["cbp_apprehended", "cbp_transfers", "hhs_discharges"]

    for col in stock_cols:
        if stock_interp_method == "linear":
            daily[col] = daily[col].interpolate(method="linear")
        else:
            daily[col] = daily[col].ffill()

    for col in flow_cols:
        if flow_fill_method == "linear":
            daily[col] = daily[col].interpolate(method="linear")
        else:
            daily[col] = daily[col].ffill()

    daily = daily.reset_index()
    for col in NUMERIC_BASE_COLUMNS:
        daily[col] = daily[col].round().astype(int)

    return daily


def add_derived_capacity_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute healthcare system capacity, flow balance, and rolling metrics.

    Derived Metrics
    ---------------
    - ``total_system_load``: ``cbp_custody + hhs_care``
    - ``cbp_share_pct``: ``100 * cbp_custody / total_system_load``
    - ``hhs_share_pct``: ``100 * hhs_care / total_system_load``
    - ``net_daily_intake``: ``cbp_transfers - hhs_discharges``
    - ``cumulative_net_intake``: cumulative sum of ``net_daily_intake``
    - ``care_load_growth_rate``: day-over-day percentage change in ``total_system_load``
    - ``discharge_offset_ratio``: ``hhs_discharges / cbp_transfers`` (NaN if transfers == 0)
    - ``rolling_7d_load`` / ``rolling_14d_load``: rolling means of ``total_system_load``
    - ``rolling_7d_std``: 7-day rolling standard deviation of ``total_system_load``
    - ``rolling_7d_net_intake``: 7-day rolling mean of ``net_daily_intake``
    - ``backlog_indicator``: ``True`` when 7-day rolling net intake > 0 (sustained build-up)

    Parameters
    ----------
    df : pd.DataFrame
        Chronologically ordered dataframe (observed or complete daily).

    Returns
    -------
    pd.DataFrame
        Dataframe enriched with derived capacity and temporal features.
    """
    out = df.copy()

    out["total_system_load"] = out["cbp_custody"] + out["hhs_care"]
    out["cbp_share_pct"] = np.where(
        out["total_system_load"] > 0,
        (out["cbp_custody"] / out["total_system_load"]) * 100.0,
        0.0,
    )
    out["hhs_share_pct"] = np.where(
        out["total_system_load"] > 0,
        (out["hhs_care"] / out["total_system_load"]) * 100.0,
        0.0,
    )

    out["net_daily_intake"] = out["cbp_transfers"] - out["hhs_discharges"]
    out["cumulative_net_intake"] = out["net_daily_intake"].cumsum()

    out["care_load_growth_rate"] = out["total_system_load"].pct_change() * 100.0
    out["discharge_offset_ratio"] = np.where(
        out["cbp_transfers"] > 0,
        out["hhs_discharges"] / out["cbp_transfers"],
        np.nan,
    )

    # Rolling temporal indicators (window=7 and 14 rows)
    out["rolling_7d_load"] = out["total_system_load"].rolling(7, min_periods=1).mean()
    out["rolling_14d_load"] = out["total_system_load"].rolling(14, min_periods=1).mean()
    out["rolling_7d_std"] = out["total_system_load"].rolling(7, min_periods=2).std().fillna(0.0)
    out["rolling_7d_net_intake"] = out["net_daily_intake"].rolling(7, min_periods=1).mean()
    out["backlog_indicator"] = out["rolling_7d_net_intake"] > 0

    # Calendar features for seasonality & regression
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["year_month"] = out["date"].dt.to_period("M").astype(str)
    out["day_of_week"] = out["date"].dt.day_name()
    out["day_of_week_num"] = out["date"].dt.day_of_week
    out["quarter"] = out["date"].dt.to_period("Q").astype(str)

    return out


def prepare_datasets(
    csv_path: str | Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """End-to-end preprocessing pipeline returning observed and daily datasets.

    Parameters
    ----------
    csv_path : str or Path
        Path to raw CSV file.

    Returns
    -------
    tuple of (observed_df, daily_df)
        ``observed_df`` contains only actual reported dates with derived metrics.
        ``daily_df`` contains the complete calendar-indexed daily series with derived metrics.
    """
    raw = load_raw_data(csv_path)
    cleaned = clean_and_standardize(raw)
    observed_df = add_derived_capacity_metrics(cleaned)
    daily_base = build_complete_daily_series(cleaned)
    daily_df = add_derived_capacity_metrics(daily_base)
    return observed_df, daily_df

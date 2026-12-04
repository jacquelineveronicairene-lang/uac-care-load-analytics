"""Shared cached data loaders and filtering helpers for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd
import streamlit as st

from src.data_preprocessing import load_raw_data, prepare_datasets
from src.data_validation import run_full_validation
from src.demand_forecasting import run_forecasting_pipeline

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "uac_raw_data.csv"


@st.cache_data(ttl="1h")
def get_datasets() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and cache raw, observed, and complete daily datasets."""
    raw_df = load_raw_data(DATA_PATH)
    observed_df, daily_df = prepare_datasets(DATA_PATH)
    return raw_df, observed_df, daily_df


@st.cache_data(ttl="1h")
def get_validation_report():
    """Run and cache the data quality and constraint validation report."""
    raw_df, observed_df, _ = get_datasets()
    return run_full_validation(raw_df, observed_df)


@st.cache_data(ttl="1h")
def get_forecast_results(target_col: str, test_days: int, forecast_horizon: int):
    """Run and cache the forecasting pipeline for a given target and horizon."""
    _, _, daily_df = get_datasets()
    return run_forecasting_pipeline(
        daily_df,
        target_col=target_col,
        test_days=test_days,
        forecast_horizon=forecast_horizon,
    )


def filter_by_date_range(
    df: pd.DataFrame,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Filter a dataframe inclusively between ``start_date`` and ``end_date``."""
    mask = (df["date"] >= pd.Timestamp(start_date)) & (df["date"] <= pd.Timestamp(end_date))
    return df.loc[mask].copy()


def aggregate_granularity(df: pd.DataFrame, granularity: str) -> pd.DataFrame:
    """Aggregate time-series dataframe to Daily, Weekly, or Monthly granularity."""
    if granularity == "Daily":
        return df.copy()

    rule = "W-SUN" if granularity == "Weekly" else "MS"
    agg = (
        df.set_index("date")
        .resample(rule)
        .agg(
            cbp_apprehended=("cbp_apprehended", "sum"),
            cbp_custody=("cbp_custody", "mean"),
            cbp_transfers=("cbp_transfers", "sum"),
            hhs_care=("hhs_care", "mean"),
            hhs_discharges=("hhs_discharges", "sum"),
            total_system_load=("total_system_load", "mean"),
            net_daily_intake=("net_daily_intake", "mean"),
            rolling_7d_load=("rolling_7d_load", "mean"),
            rolling_14d_load=("rolling_14d_load", "mean"),
        )
        .dropna(subset=["total_system_load"])
        .reset_index()
    )
    num_cols = [c for c in agg.columns if c != "date"]
    agg[num_cols] = agg[num_cols].round(2)
    return agg

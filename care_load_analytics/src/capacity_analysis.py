"""System capacity analytics and Key Performance Indicators (KPIs) module.

Computes policy-aligned healthcare capacity KPIs strictly from observed UAC
variables, without inventing unavailable capacity ceilings. Where an occupancy
or stress index is reported, it is explicitly benchmarked against the observed
historical peak load in the dataset.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def compute_kpis(observed_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate core system capacity and flow KPIs from the observed dataset.

    KPI Definitions
    ---------------
    - **Total Children Under Care (Latest)**: ``cbp_custody + hhs_care`` on the
      most recent reporting date.
    - **Average Total System Load**: Mean ``total_system_load`` across all reports.
    - **Peak Total System Load**: Maximum observed ``total_system_load`` and its date.
    - **Net Intake Pressure**: Mean daily ``cbp_transfers - hhs_discharges``.
    - **Care Load Volatility Index**: Coefficient of variation (``std / mean * 100``)
      of ``total_system_load``.
    - **Backlog Accumulation Rate**: Percentage of reporting days where the
      7-day rolling net intake is strictly positive.
    - **Discharge Offset Ratio**: Aggregate ``sum(hhs_discharges) / sum(cbp_transfers)``.
    - **Empirical Peak Utilization (%)**: Latest ``total_system_load`` divided by
      historical peak ``total_system_load`` (explicitly an empirical benchmark, not
      a statutory bed-count).

    Parameters
    ----------
    observed_df : pd.DataFrame
        Cleaned observed dataframe with derived metrics.

    Returns
    -------
    dict
        Dictionary of computed KPI values and metadata.
    """
    latest = observed_df.iloc[-1]
    peak_idx = observed_df["total_system_load"].idxmax()
    peak_row = observed_df.loc[peak_idx]
    min_idx = observed_df["total_system_load"].idxmin()
    min_row = observed_df.loc[min_idx]

    total_apprehended = int(observed_df["cbp_apprehended"].sum())
    total_transfers = int(observed_df["cbp_transfers"].sum())
    total_discharges = int(observed_df["hhs_discharges"].sum())

    mean_load = float(observed_df["total_system_load"].mean())
    std_load = float(observed_df["total_system_load"].std())
    volatility_index = (std_load / mean_load * 100.0) if mean_load > 0 else 0.0

    discharge_offset_ratio = (
        total_discharges / total_transfers if total_transfers > 0 else np.nan
    )
    backlog_rate_pct = float(observed_df["backlog_indicator"].mean() * 100.0)
    peak_load = int(peak_row["total_system_load"])
    latest_load = int(latest["total_system_load"])
    empirical_peak_util_pct = (latest_load / peak_load * 100.0) if peak_load > 0 else 0.0

    # Recent 30-report vs prior 30-report delta for operational awareness
    recent_30 = observed_df.tail(30)
    prior_30 = observed_df.iloc[-60:-30] if len(observed_df) >= 60 else observed_df.head(30)
    recent_mean_load = float(recent_30["total_system_load"].mean())
    prior_mean_load = float(prior_30["total_system_load"].mean())
    recent_change_pct = (
        (recent_mean_load - prior_mean_load) / prior_mean_load * 100.0
        if prior_mean_load > 0
        else 0.0
    )

    return {
        "latest_date": str(latest["date"].date()),
        "latest_total_load": latest_load,
        "latest_cbp_custody": int(latest["cbp_custody"]),
        "latest_hhs_care": int(latest["hhs_care"]),
        "mean_total_load": round(mean_load, 1),
        "std_total_load": round(std_load, 1),
        "peak_total_load": peak_load,
        "peak_date": str(peak_row["date"].date()),
        "min_total_load": int(min_row["total_system_load"]),
        "min_date": str(min_row["date"].date()),
        "total_apprehended": total_apprehended,
        "total_transfers": total_transfers,
        "total_discharges": total_discharges,
        "net_cumulative_balance": total_transfers - total_discharges,
        "mean_net_daily_intake": round(float(observed_df["net_daily_intake"].mean()), 2),
        "care_load_volatility_index_pct": round(volatility_index, 2),
        "backlog_accumulation_rate_pct": round(backlog_rate_pct, 2),
        "discharge_offset_ratio": round(float(discharge_offset_ratio), 3),
        "empirical_peak_utilization_pct": round(empirical_peak_util_pct, 2),
        "recent_30d_mean_load": round(recent_mean_load, 1),
        "recent_30d_change_pct": round(recent_change_pct, 2),
        "mean_cbp_share_pct": round(float(observed_df["cbp_share_pct"].mean()), 2),
        "mean_hhs_share_pct": round(float(observed_df["hhs_share_pct"].mean()), 2),
    }


def compute_empirical_capacity_benchmark(
    df: pd.DataFrame,
    benchmark_capacity: int | None = None,
) -> pd.DataFrame:
    """Compare observed/forecasted care load against an empirical or user-supplied benchmark.

    Because the raw HHS/CBP dataset does not contain a physical bed-capacity
    column, this function uses either an explicit user-provided reference
    capacity or the observed historical 90th percentile / peak load as an
    empirical stress benchmark.
    """
    out = df[["date", "cbp_custody", "hhs_care", "total_system_load"]].copy()
    ref_cap = (
        int(benchmark_capacity)
        if benchmark_capacity is not None and benchmark_capacity > 0
        else int(df["total_system_load"].max())
    )
    out["reference_capacity"] = ref_cap
    out["empirical_utilization_pct"] = (out["total_system_load"] / ref_cap * 100.0).round(2)
    out["headroom_or_gap"] = ref_cap - out["total_system_load"]
    out["stress_status"] = np.where(
        out["empirical_utilization_pct"] >= 90.0,
        "High Stress (>=90% of Ref)",
        np.where(
            out["empirical_utilization_pct"] >= 70.0,
            "Moderate Load (70-89%)",
            "Low / Relief (<70%)",
        ),
    )
    return out

"""Page 3: Trend, net intake backlog, and empirical capacity pressure analysis."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.app_utils import get_datasets
from src.capacity_analysis import compute_empirical_capacity_benchmark
from src.trend_analysis import (
    compute_linear_trend,
    decompose_time_series,
    detect_strain_windows,
)

_, observed_df, daily_df = get_datasets()

st.caption(
    "Long-term trend testing, seasonal decomposition, net intake backlog windows, "
    "and empirical capacity stress benchmarking."
)

with st.sidebar:
    st.subheader("Pressure parameters", icon=":material/tune:")
    quantile_thresh = st.slider(
        "High-load quantile threshold",
        min_value=0.50,
        max_value=0.95,
        value=0.75,
        step=0.05,
        key="tr_quantile",
    )
    min_streak = st.slider(
        "Minimum consecutive reports for strain window",
        min_value=3,
        max_value=14,
        value=5,
        step=1,
        key="tr_streak",
    )
    ref_cap = st.number_input(
        "Reference capacity benchmark (children)",
        min_value=1000,
        max_value=30000,
        value=int(observed_df["total_system_load"].max()),
        step=500,
        help="Defaults to historical peak load (11,762) because statutory bed capacity is not in the dataset.",
        key="tr_ref_cap",
    )

trend_stats = compute_linear_trend(observed_df, "total_system_load")
strain = detect_strain_windows(
    observed_df,
    high_load_quantile=quantile_thresh,
    min_consecutive_reports=min_streak,
)

with st.container(horizontal=True):
    st.metric(
        "Linear trend slope",
        f"{trend_stats['slope_per_day']:+.2f} / day",
        delta=f"R² = {trend_stats['r_squared']:.3f} ({trend_stats['direction']})",
        delta_color="off",
        border=True,
    )
    st.metric(
        "High-load threshold",
        f"{strain['high_load_threshold']:,.0f}",
        delta=f"{strain['high_load_days_count']} days ({strain['high_load_days_pct']:.1f}%)",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Prolonged high-load windows",
        str(len(strain["high_load_windows"])),
        border=True,
    )
    st.metric(
        "Prolonged backlog windows",
        str(len(strain["backlog_windows"])),
        border=True,
    )

# Net Intake & Backlog Trends
col1, col2 = st.columns(2)
with col1:
    with st.container(border=True):
        st.subheader("Net intake & backlog trends", icon=":material/swap_vert:")
        net_chart = (
            alt.Chart(observed_df)
            .mark_bar()
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("net_daily_intake:Q", title="Net daily intake (Transfers - Discharges)"),
                color=alt.condition(
                    alt.datum.net_daily_intake > 0,
                    alt.value("#DC2626"),
                    alt.value("#059669"),
                ),
                tooltip=["date:T", "cbp_transfers:Q", "hhs_discharges:Q", "net_daily_intake:Q"],
            )
            .properties(height=300)
        )
        st.altair_chart(net_chart, alt="Daily net intake imbalance showing backlog vs relief periods")

with col2:
    with st.container(border=True):
        st.subheader("Empirical capacity benchmark", icon=":material/speed:")
        cap_df = compute_empirical_capacity_benchmark(observed_df, benchmark_capacity=int(ref_cap))
        cap_chart = (
            alt.Chart(cap_df)
            .mark_area(opacity=0.6)
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("empirical_utilization_pct:Q", title="% of reference capacity"),
                tooltip=[
                    "date:T",
                    "total_system_load:Q",
                    "empirical_utilization_pct:Q",
                    "stress_status:N",
                ],
            )
            .properties(height=300)
        )
        rule = alt.Chart(pd.DataFrame({"y": [90.0]})).mark_rule(color="#DC2626", strokeDash=[4, 4]).encode(y="y:Q")
        st.altair_chart(cap_chart + rule, alt="Empirical capacity utilization against reference benchmark")

# STL / Seasonal Decomposition
with st.container(border=True):
    st.subheader("Weekly additive time-series decomposition (daily series)", icon=":material/waves:")
    decomp_df = decompose_time_series(daily_df, "total_system_load", period=7)
    decomp_long = decomp_df.melt(
        id_vars=["date"],
        value_vars=["observed", "trend", "seasonal"],
        var_name="Component",
        value_name="Value",
    )
    decomp_chart = (
        alt.Chart(decomp_long)
        .mark_line()
        .encode(
            x=alt.X("date:T", title="Date"),
            y=alt.Y("Value:Q", title="Children"),
            color="Component:N",
            tooltip=["date:T", "Component:N", alt.Tooltip("Value:Q", format=",.1f")],
        )
        .properties(height=300)
    )
    st.altair_chart(decomp_chart, alt="Observed, trend, and seasonal components of UAC system load")

# Strain Windows Tables
w1, w2 = st.columns(2)
with w1:
    with st.container(border=True):
        st.markdown("**Detected high-load strain windows**")
        if strain["high_load_windows"].empty:
            st.info("No windows met the current threshold and streak length.")
        else:
            st.dataframe(strain["high_load_windows"], hide_index=True, alt="High-load strain windows")

with w2:
    with st.container(border=True):
        st.markdown("**Detected sustained backlog windows (7-day rolling net intake > 0)**")
        if strain["backlog_windows"].empty:
            st.info("No backlog windows met the current streak length.")
        else:
            st.dataframe(strain["backlog_windows"], hide_index=True, alt="Sustained backlog windows")

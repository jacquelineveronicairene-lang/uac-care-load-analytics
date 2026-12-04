"""Page 1: System load overview, KPI summary cards, and executive findings."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.app_utils import aggregate_granularity, filter_by_date_range, get_datasets
from src.capacity_analysis import compute_kpis

_, observed_df, _ = get_datasets()

st.caption(
    "Monitoring the Unaccompanied Alien Children (UAC) care pipeline across "
    "U.S. Customs and Border Protection (CBP) and the Department of Health and Human Services (HHS)."
)

# Sidebar filters
with st.sidebar:
    st.subheader("Filters", icon=":material/filter_list:")
    min_d = observed_df["date"].min().date()
    max_d = observed_df["date"].max().date()
    date_range = st.date_input(
        "Date range",
        value=(min_d, max_d),
        min_value=min_d,
        max_value=max_d,
        key="ov_date_range",
    )
    granularity = st.segmented_control(
        "Time granularity",
        options=["Daily", "Weekly", "Monthly"],
        default="Weekly",
        key="ov_granularity",
    )
    show_rolling = st.toggle("Show 7-day & 14-day rolling averages", value=True, key="ov_rolling")

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = date_range
else:
    start_d, end_d = min_d, max_d

filtered_df = filter_by_date_range(observed_df, pd.Timestamp(start_d), pd.Timestamp(end_d))
if filtered_df.empty:
    st.warning("No observations fall within the selected date range.", icon=":material/warning:")
    st.stop()

kpis = compute_kpis(filtered_df)
spark_load = filtered_df["total_system_load"].tail(30).tolist()
spark_net = filtered_df["net_daily_intake"].tail(30).tolist()
spark_vol = filtered_df["rolling_7d_std"].tail(30).tolist()

# KPI Summary Cards
with st.container(horizontal=True):
    st.metric(
        "Total children under care (latest)",
        f"{kpis['latest_total_load']:,}",
        delta=f"{kpis['recent_30d_change_pct']:+.1f}% (30-report avg)",
        delta_color="inverse",
        border=True,
        chart_data=spark_load,
        chart_type="area",
    )
    st.metric(
        "Mean net daily intake",
        f"{kpis['mean_net_daily_intake']:+.1f}",
        delta=f"{kpis['net_cumulative_balance']:+,} cumulative",
        delta_color="inverse",
        border=True,
        chart_data=spark_net,
        chart_type="bar",
    )
    st.metric(
        "Care load volatility index",
        f"{kpis['care_load_volatility_index_pct']:.1f}%",
        delta=f"Peak {kpis['peak_total_load']:,} ({kpis['peak_date']})",
        delta_color="off",
        border=True,
        chart_data=spark_vol,
        chart_type="line",
    )
    st.metric(
        "Backlog accumulation rate",
        f"{kpis['backlog_accumulation_rate_pct']:.1f}%",
        delta=f"Offset ratio {kpis['discharge_offset_ratio']:.2f}x",
        delta_color="normal",
        border=True,
    )

plot_df = aggregate_granularity(filtered_df, granularity or "Weekly")

# System Load Overview + CBP vs HHS Comparison
col1, col2 = st.columns([3, 2])
with col1:
    with st.container(border=True):
        st.subheader("System load overview", icon=":material/monitoring:")
        series_cols = ["total_system_load"]
        if show_rolling and granularity == "Daily":
            series_cols.extend(["rolling_7d_load", "rolling_14d_load"])

        melted = plot_df.melt(
            id_vars=["date"],
            value_vars=series_cols,
            var_name="Series",
            value_name="Children",
        )
        label_map = {
            "total_system_load": "Total system load",
            "rolling_7d_load": "7-day rolling mean",
            "rolling_14d_load": "14-day rolling mean",
        }
        melted["Series"] = melted["Series"].map(label_map)
        chart = (
            alt.Chart(melted)
            .mark_line()
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("Children:Q", title="Children under care"),
                color=alt.Color("Series:N", title="Metric"),
                tooltip=["date:T", "Series:N", alt.Tooltip("Children:Q", format=",.1f")],
            )
            .properties(height=340)
        )
        st.altair_chart(chart, alt="Total UAC system care load over time")

with col2:
    with st.container(border=True):
        st.subheader("CBP vs HHS load comparison", icon=":material/compare_arrows:")
        comp_melted = plot_df.melt(
            id_vars=["date"],
            value_vars=["hhs_care", "cbp_custody"],
            var_name="Agency",
            value_name="Children",
        )
        comp_melted["Agency"] = comp_melted["Agency"].map(
            {"hhs_care": "HHS care", "cbp_custody": "CBP custody"}
        )
        area_chart = (
            alt.Chart(comp_melted)
            .mark_area(opacity=0.8)
            .encode(
                x=alt.X("date:T", title="Date"),
                y=alt.Y("Children:Q", title="Active care load", stack=True),
                color=alt.Color("Agency:N", title="Agency"),
                tooltip=["date:T", "Agency:N", alt.Tooltip("Children:Q", format=",.0f")],
            )
            .properties(height=340)
        )
        st.altair_chart(area_chart, alt="Stacked comparison of HHS care versus CBP custody")

# Project Overview, Dataset Overview & Key Findings
c_left, c_right = st.columns(2)
with c_left:
    with st.container(border=True):
        st.subheader("Project and dataset overview", icon=":material/info:")
        st.markdown(
            f"""
- **Reporting window:** {filtered_df['date'].min().date()} to {filtered_df['date'].max().date()} ({len(filtered_df):,} observed reports)
- **Pipeline stages:** CBP Apprehensions (`{kpis['total_apprehended']:,}`) -> CBP Custody -> Transfers to HHS (`{kpis['total_transfers']:,}`) -> HHS Care -> Sponsor Discharges (`{kpis['total_discharges']:,}`)
- **Agency share:** HHS holds **{kpis['mean_hhs_share_pct']:.2f}%** of active care load on average, while CBP holds **{kpis['mean_cbp_share_pct']:.2f}%**
- **Data protection:** All figures are strictly aggregated daily counts; no individual case records or identifiers exist.
            """
        )

with c_right:
    with st.container(border=True):
        st.subheader("Key findings and policy conclusion", icon=":material/lightbulb:")
        st.markdown(
            f"""
- **Peak vs. latest load:** System load peaked at **{kpis['peak_total_load']:,}** on **{kpis['peak_date']}** and stood at **{kpis['latest_total_load']:,}** on **{kpis['latest_date']}** ({kpis['empirical_peak_utilization_pct']:.1f}% of historical peak).
- **Flow balance:** A discharge offset ratio of **{kpis['discharge_offset_ratio']:.2f}x** indicates that cumulative HHS sponsor placements outpaced transfers over the full window, yielding a net balance of **{kpis['net_cumulative_balance']:+,}**.
- **Operational planning:** Sustained positive net-intake windows still occur (**{kpis['backlog_accumulation_rate_pct']:.1f}%** of days), underscoring the need for rolling 7/14-day early-warning triggers.
            """
        )

# Downloadable aggregated summary
csv_bytes = plot_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download aggregated care load report (CSV)",
    data=csv_bytes,
    file_name=f"uac_care_load_{(granularity or 'weekly').lower()}.csv",
    mime="text/csv",
    icon=":material/download:",
)

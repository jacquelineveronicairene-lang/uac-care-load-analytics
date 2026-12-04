"""Page 2: Data quality, validation, and Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.app_utils import get_datasets, get_validation_report
from src.exploratory_analysis import (
    compare_early_vs_late_timeline,
    compute_correlation_matrix,
    compute_descriptive_stats,
    compute_monthly_summary,
    compute_weekday_profile,
    compute_yearly_summary,
)

_, observed_df, _ = get_datasets()
val_report = get_validation_report()

st.caption(
    "Structural validation, reporting-gap diagnostics, statistical distributions, "
    "correlations, and calendar-period comparisons on observed UAC reports."
)

# Section 3: Data Quality & Validation
st.subheader("Data quality and logical validation", icon=":material/verified:")
comp = val_report["completeness"]
const = val_report["constraints"]

with st.container(horizontal=True):
    st.metric("Observed reporting days", f"{comp['observed_row_count']:,}", border=True)
    st.metric(
        "Calendar coverage",
        f"{comp['reporting_coverage_pct']:.1f}%",
        delta=f"{comp['missing_calendar_days']} non-reporting days",
        delta_color="off",
        border=True,
    )
    st.metric("Duplicate dates", str(comp["duplicate_dates"]), border=True)
    st.metric(
        "Transfers > CBP custody",
        f"{const['transfers_gt_cbp_custody_count']} ({const['transfers_gt_cbp_custody_pct']}%)",
        delta="24h flow vs EOD stock timing",
        delta_color="off",
        border=True,
    )

col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True):
        st.markdown("**Non-reporting days by weekday**")
        dow_df = pd.DataFrame(
            list(comp["missing_dates_by_weekday"].items()),
            columns=["Weekday", "Missing reports"],
        )
        bar = (
            alt.Chart(dow_df)
            .mark_bar()
            .encode(
                x=alt.X("Weekday:N", sort="-y"),
                y=alt.Y("Missing reports:Q"),
                tooltip=["Weekday:N", "Missing reports:Q"],
            )
            .properties(height=250)
        )
        st.altair_chart(bar, alt="Missing reporting dates concentrated on Fridays and Saturdays")

with col_b:
    with st.container(border=True):
        st.markdown("**Statistical outlier summary (IQR & Z-score)**")
        st.dataframe(
            val_report["outliers"],
            hide_index=True,
            alt="Outlier detection bounds and counts across care load metrics",
        )

# Section 4: Descriptive Statistics & Correlation
st.subheader("Descriptive statistics and correlation", icon=":material/table_chart:")
desc_df = compute_descriptive_stats(observed_df)
st.dataframe(
    desc_df,
    hide_index=True,
    alt="Descriptive statistics for core and derived UAC metrics",
)

c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.markdown("**Pearson correlation matrix**")
        corr = compute_correlation_matrix(observed_df).reset_index().melt(id_vars="index")
        corr.columns = ["Metric A", "Metric B", "Correlation"]
        heatmap = (
            alt.Chart(corr)
            .mark_rect()
            .encode(
                x=alt.X("Metric A:N", title=""),
                y=alt.Y("Metric B:N", title=""),
                color=alt.Color(
                    "Correlation:Q",
                    scale=alt.Scale(domain=[-1, 1], scheme="redblue"),
                ),
                tooltip=["Metric A:N", "Metric B:N", alt.Tooltip("Correlation:Q", format=".3f")],
            )
            .properties(height=340)
        )
        st.altair_chart(heatmap, alt="Correlation heatmap of CBP and HHS care load variables")

with c2:
    with st.container(border=True):
        st.markdown("**Distribution explorer**")
        dist_metric = st.selectbox(
            "Select metric",
            options=[
                "total_system_load",
                "hhs_care",
                "cbp_custody",
                "cbp_apprehended",
                "cbp_transfers",
                "hhs_discharges",
                "net_daily_intake",
            ],
            key="eda_dist_metric",
        )
        hist = (
            alt.Chart(observed_df)
            .mark_bar()
            .encode(
                x=alt.X(f"{dist_metric}:Q", bin=alt.Bin(maxbins=30), title=dist_metric),
                y=alt.Y("count()", title="Frequency (reporting days)"),
                tooltip=["count()"],
            )
            .properties(height=280)
        )
        st.altair_chart(hist, alt=f"Histogram of {dist_metric}")

# Comparative Temporal Breakdowns
st.subheader("Calendar and timeline comparisons", icon=":material/calendar_month:")
yearly_df = compute_yearly_summary(observed_df)
early_late = compare_early_vs_late_timeline(observed_df)
weekday_df = compute_weekday_profile(observed_df)
monthly_df = compute_monthly_summary(observed_df)

t1, t2 = st.columns(2)
with t1:
    with st.container(border=True):
        st.markdown("**Annual care pipeline summary (2023–2025)**")
        st.dataframe(yearly_df, hide_index=True, alt="Annual UAC care load summary")
        st.markdown(
            f"**Early vs. late timeline shift:** Mean total system load changed by "
            f"**{early_late['load_pct_change_early_to_late']:+.2f}%** between the first and second halves."
        )
        st.dataframe(
            early_late["comparison_table"],
            hide_index=True,
            alt="Early versus late timeline comparison",
        )

with t2:
    with st.container(border=True):
        st.markdown("**Weekday reporting profile**")
        st.dataframe(weekday_df, hide_index=True, alt="Average care load and flows by weekday")
        monthly_chart = (
            alt.Chart(monthly_df)
            .mark_bar()
            .encode(
                x=alt.X("year_month:N", title="Month"),
                y=alt.Y("mean_total_load:Q", title="Mean total system load"),
                tooltip=["year_month:N", "mean_total_load:Q", "discharge_offset_ratio:Q"],
            )
            .properties(height=220)
        )
        st.altair_chart(monthly_chart, alt="Monthly average total system load")

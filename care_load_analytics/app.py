"""Main entrypoint for the UAC System Capacity & Care Load Analytics dashboard."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="UAC System Capacity & Care Load Analytics",
    page_icon=":material/analytics:",
    layout="wide",
)

# Shared sidebar privacy & data governance notice
with st.sidebar:
    st.caption(
        "Aggregated federal operational metrics only (2023–2025). "
        "No individual child records or personal identifiers are stored or displayed."
    )

pages = [
    st.Page(
        "app_pages/overview.py",
        title="System load overview",
        icon=":material/dashboard:",
        help=(
            "Executive KPI cards, CBP vs HHS care load comparison, "
            "project overview, and key policy findings."
        ),
    ),
    st.Page(
        "app_pages/quality_eda.py",
        title="Data quality and EDA",
        icon=":material/query_stats:",
        help=(
            "Reporting coverage, logical constraint checks, outlier analysis, "
            "descriptive statistics, correlations, and calendar comparisons."
        ),
    ),
    st.Page(
        "app_pages/trends_capacity.py",
        title="Trends and capacity pressure",
        icon=":material/monitoring:",
        help=(
            "Rolling averages, STL decomposition, net intake backlog windows, "
            "and empirical capacity stress benchmarks."
        ),
    ),
    st.Page(
        "app_pages/forecasting.py",
        title="Demand forecasting",
        icon=":material/trending_up:",
        help=(
            "Chronological out-of-sample model comparison (Moving Average, "
            "Holt-Winters, SARIMA, Ridge) and future horizon forecasts."
        ),
    ),
]

page = st.navigation(pages, position="top")
st.title(page.title, icon=page.icon)
page.run()

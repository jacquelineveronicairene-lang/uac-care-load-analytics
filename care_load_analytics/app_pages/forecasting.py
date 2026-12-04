"""Page 4: Chronological demand forecasting and model evaluation."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from src.app_utils import get_forecast_results

st.caption(
    "Leakage-free chronological validation comparing Moving Average, Holt-Winters "
    "Exponential Smoothing, SARIMA, and Lagged Ridge Regression."
)

with st.sidebar:
    st.subheader("Forecast settings", icon=":material/settings:")
    target_col = st.selectbox(
        "Target series",
        options=["total_system_load", "hhs_care", "cbp_custody", "cbp_apprehended"],
        index=0,
        key="fc_target",
    )
    test_days = st.slider(
        "Out-of-sample test window (days)",
        min_value=30,
        max_value=150,
        value=90,
        step=15,
        key="fc_test_days",
    )
    horizon = st.slider(
        "Future forecast horizon (days)",
        min_value=14,
        max_value=90,
        value=30,
        step=7,
        key="fc_horizon",
    )

res = get_forecast_results(target_col, test_days, horizon)
eval_df = res["evaluation_table"]
best_row = eval_df.iloc[0]
split = res["split_info"]

with st.container(horizontal=True):
    st.metric("Selected best model", str(res["best_model"]), border=True)
    st.metric("Test MAE", f"{best_row['mae']:,.2f}", border=True)
    st.metric("Test RMSE", f"{best_row['rmse']:,.2f}", border=True)
    st.metric("Test MAPE", f"{best_row['mape_pct']:.2f}%", border=True)

st.caption(
    f"Chronological split: Train {split['train_start']} to {split['train_end']} ({split['train_rows']} days) | "
    f"Test {split['test_start']} to {split['test_end']} ({split['test_rows']} days)."
)

# Model Comparison Table
with st.container(border=True):
    st.subheader("Out-of-sample model comparison", icon=":material/leaderboard:")
    st.dataframe(
        eval_df,
        hide_index=True,
        alt="Forecasting model evaluation comparison sorted by RMSE",
    )

# Actual vs Predicted on Test Set + Future Forecast
c1, c2 = st.columns(2)
with c1:
    with st.container(border=True):
        st.subheader("Actual vs. predicted (test window)", icon=":material/fact_check:")
        comp_df = res["test_comparison_df"]
        model_cols = [c for c in comp_df.columns if c not in ("date", "actual")]
        long_comp = comp_df.melt(
            id_vars=["date"],
            value_vars=["actual"] + model_cols,
            var_name="Series",
            value_name="Value",
        )
        test_chart = (
            alt.Chart(long_comp)
            .mark_line()
            .encode(
                x=alt.X("date:T", title="Test date"),
                y=alt.Y("Value:Q", title=target_col),
                color="Series:N",
                tooltip=["date:T", "Series:N", alt.Tooltip("Value:Q", format=",.1f")],
            )
            .properties(height=340)
        )
        st.altair_chart(test_chart, alt="Actual versus predicted values on chronological test split")

with c2:
    with st.container(border=True):
        st.subheader(f"{horizon}-day future forecast ({res['best_model']})", icon=":material/auto_graph:")
        fc_df = res["future_forecast_df"]
        band = (
            alt.Chart(fc_df)
            .mark_area(opacity=0.25)
            .encode(
                x=alt.X("date:T", title="Forecast date"),
                y=alt.Y("lower_95:Q", title=target_col),
                y2="upper_95:Q",
            )
        )
        line = (
            alt.Chart(fc_df)
            .mark_line(point=True)
            .encode(
                x="date:T",
                y="forecast:Q",
                tooltip=[
                    "date:T",
                    alt.Tooltip("forecast:Q", format=",.1f"),
                    alt.Tooltip("lower_95:Q", format=",.1f"),
                    alt.Tooltip("upper_95:Q", format=",.1f"),
                ],
            )
        )
        st.altair_chart((band + line).properties(height=340), alt="Future horizon forecast with 95% confidence band")

with st.container(border=True):
    st.subheader("Future forecast schedule", icon=":material/table_view:")
    st.dataframe(fc_df, hide_index=True, alt="Daily future forecast table with 95% bounds")
    st.download_button(
        "Download forecast table (CSV)",
        data=fc_df.to_csv(index=False).encode("utf-8"),
        file_name=f"uac_forecast_{target_col}_{horizon}d.csv",
        mime="text/csv",
        icon=":material/download:",
    )

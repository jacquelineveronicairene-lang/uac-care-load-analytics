# System Capacity & Care Load Analytics for Unaccompanied Children (2023–2025)

A statistical analytics, capacity monitoring, and time-series forecasting framework for the U.S. Unaccompanied Alien Children (UAC) care pipeline across **U.S. Customs and Border Protection (CBP)** and the **Department of Health and Human Services (HHS)**.

## Data Privacy & Ethical Governance
- All records are **strictly aggregated daily operational counts** (`Date`, `CBP Apprehensions`, `CBP Custody`, `CBP Transfers`, `HHS Care`, `HHS Discharges`).
- **No individual child records, names, addresses, case IDs, or personal identifiers** are stored, processed, or displayed.
- No individual-level risk scoring or automated case decisions are performed.

## Project Structure
```
care_load_analytics/
├── app.py                          # Main Streamlit multipage entrypoint
├── app_pages/
│   ├── overview.py                 # System load overview, KPIs & key findings
│   ├── quality_eda.py              # Validation, descriptive stats & EDA
│   ├── trends_capacity.py          # Rolling trends, STL & strain windows
│   └── forecasting.py              # Out-of-sample forecasting & evaluation
├── .streamlit/config.toml          # Dual-mode dense dashboard theme
├── data/uac_raw_data.csv           # Aggregated daily UAC dataset (2023-2025)
├── src/
│   ├── data_preprocessing.py       # Cleaning, daily indexing & derived metrics
│   ├── data_validation.py          # Completeness, constraint & outlier checks
│   ├── exploratory_analysis.py     # Descriptive, yearly, monthly & correlation
│   ├── trend_analysis.py           # Linear trend, STL & strain-window detection
│   ├── capacity_analysis.py        # KPIs & empirical capacity benchmarks
│   ├── demand_forecasting.py       # MA, Holt-Winters, SARIMA & Ridge models
│   ├── model_evaluation.py         # MAE, RMSE, MAPE, R² & bias diagnostics
│   ├── app_utils.py                # Cached Streamlit loaders & filters
│   └── generate_artifacts.py       # Publication figures & PDF paper generator
├── models/                         # Saved joblib forecast artifacts
├── outputs/
│   ├── figures/                    # High-resolution analytical charts
│   ├── Executive_Summary.md        # Stakeholder policy brief
│   └── Video_Explanation_Script.md # Academic presentation script
├── research_paper/
│   └── UAC_Care_Load_Research_Paper.pdf
├── tests/                          # Pytest unit & Streamlit AppTest suite
└── requirements.txt
```

## Installation & Local Execution
1. Clone the repository and navigate to `care_load_analytics/`:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit dashboard locally:
   ```bash
   streamlit run app.py
   ```
3. Run automated tests:
   ```bash
   pytest -v
   ```

## Forecasting Methodology & Key Results
- **Dataset:** 720 observed reporting dates spanning **2023-01-12 to 2025-12-21** (1,075 calendar days; 66.98% reporting coverage due to standard Friday/Saturday non-reporting).
- **Peak Load:** **11,762** children on **2023-12-20**; **Latest Load (2025-12-21):** **2,502** children.
- **Chronological Validation (90-day out-of-sample test split):**
  - **Holt-Winters (Damped Additive + Weekly Seasonality):** **MAE = 70.20, RMSE = 89.02, MAPE = 2.93%** (Selected Best Model)
  - **SARIMA (1,1,1)(1,0,1,7):** MAE = 147.41, RMSE = 190.04, MAPE = 6.09%
  - **7-Day Moving Average:** MAE = 178.09, RMSE = 205.64, MAPE = 7.43%
  - **Ridge Regression (Recursive Lagged):** MAE = 824.75, RMSE = 964.83, MAPE = 34.38%

## Streamlit Cloud Deployment
1. Push `care_load_analytics/` to a public or private GitHub repository.
2. Sign in to [share.streamlit.io](https://share.streamlit.io/), click **New app**, select your repository, branch, and set **Main file path** to `app.py`.
3. Click **Deploy**. Streamlit Cloud installs dependencies from `requirements.txt` and reads `.streamlit/config.toml` automatically.
4. **Troubleshooting:** Ensure `data/uac_raw_data.csv` is committed (contains only public aggregated counts) and Python >= 3.10 is selected.

## Limitations
- Statutory physical shelter bed capacity is not provided in the dataset; capacity utilization is benchmarked empirically against the historical peak (`11,762`).
- Friday/Saturday reporting gaps are linearly interpolated for daily stock series when fitting continuous time-series models.

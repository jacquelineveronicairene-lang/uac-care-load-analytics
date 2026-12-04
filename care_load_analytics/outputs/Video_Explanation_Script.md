# Project Explanation Video Script

**Title:** System Capacity & Care Load Analytics for Unaccompanied Children (2023–2025)

---

### 1. Introduction & Background (0:00 – 1:00)
Hello everyone. In this presentation, I will walk through my Data Analytics and Forecasting project: **System Capacity and Care Load Analytics for Unaccompanied Children**.  
Under the federal Unaccompanied Alien Children (UAC) Program, children apprehended by U.S. Customs and Border Protection (CBP) are transferred to the Department of Health and Human Services (HHS) for medical screening, shelter care, and eventual reunification with vetted sponsors.

### 2. Problem Statement & Objectives (1:00 – 1:45)
Although federal agencies collect daily operational counts, raw headcounts alone do not show whether inflows are outpacing discharges or when prolonged capacity strain occurs. My objectives were to:
- Quantify daily and cumulative care load across CBP and HHS,
- Validate data quality and logical constraints,
- Identify prolonged strain and backlog windows, and
- Build an accurate, leakage-free time-series forecasting framework.

### 3. Dataset & Privacy Governance (1:45 – 2:30)
The dataset covers **720 operational reports** from **January 12, 2023 to December 21, 2025**, with five core metrics: CBP Apprehensions, CBP Custody, Transfers out of CBP, HHS Care, and HHS Discharges.  
Importantly, all data is strictly aggregated at the system level—there are **zero** personal identifiers, names, or individual case records.

### 4. Data Preprocessing & Validation (2:30 – 3:30)
In `data_preprocessing.py` and `data_validation.py`, I parsed dates, cleaned comma-formatted numbers, and checked for missing days. Interestingly, the 355 missing calendar days fall almost entirely on Fridays and Saturdays, matching the federal Sunday–Thursday reporting cadence. I also verified zero duplicate dates, zero negative counts, and flagged 86 days where 24-hour transfers exceeded end-of-day CBP custody snapshots due to intra-day turnover timing.

### 5. Exploratory Data Analysis & KPIs (3:30 – 4:30)
Total system load peaked at **11,762 children** on December 20, 2023, and declined by **55.23%** from the first half of the timeline to the second half, reaching **2,502** in December 2025. HHS holds **97.53%** of total active care load on average. Our key KPIs—including the **Discharge Offset Ratio (1.35x overall, 0.98x in 2024)** and **Backlog Accumulation Rate (34.7%)**—clearly highlight when the system is accumulating versus relieving pressure.

### 6. Forecasting Methodology & Model Comparison (4:30 – 5:45)
To avoid data leakage, I used a strict chronological split: training on the first 985 calendar days and testing on the last **90 days**. I compared four models: a 7-day Moving Average, damped **Holt-Winters Exponential Smoothing**, **SARIMA(1,1,1)(1,0,1,7)**, and recursive **Lagged Ridge Regression**.  
**Holt-Winters** won with **MAE = 70.20, RMSE = 89.02, and MAPE = 2.93%**, capturing both the damped trend and weekly reporting rhythm.

### 7. Live Streamlit Dashboard Demonstration & Conclusion (5:45 – 7:00)
*(Walk through the 4 pages of the Streamlit app: System load overview, Data quality and EDA, Trends and capacity pressure, and Demand forecasting, showing date filters, granularity toggles, and CSV downloads.)*  
In conclusion, combining flow-balance KPIs with validated time-series forecasting transforms raw daily counts into an actionable early-warning system for healthcare and shelter capacity planning. Thank you!

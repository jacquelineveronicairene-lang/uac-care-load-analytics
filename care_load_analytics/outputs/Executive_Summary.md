# Executive Summary: UAC System Capacity & Care Load Analytics (2023–2025)

## Purpose
This brief summarizes empirical findings from an aggregated 3-year operational analysis of the Unaccompanied Alien Children (UAC) care pipeline across **U.S. Customs and Border Protection (CBP)** and the **Department of Health and Human Services (HHS)** from **January 12, 2023 to December 21, 2025** (720 reporting days).

## Key Operational Findings
1. **System-Wide Decompression:** Total care load peaked at **11,762 children** on **December 20, 2023** (`11,516` in HHS Care; `246` in CBP Custody) and declined by **55.23%** between the early half (mean `8,610.8`) and late half (mean `3,854.7`) of the timeline, reaching **2,502** on December 21, 2025.
2. **HHS Bears the Primary Load:** HHS Care accounts for **97.53%** of active system load on average (`2.47%` in CBP custody), making sponsor-placement throughput the primary lever for system relief.
3. **Inflow vs. Outflow Balance:** Across 720 reports, cumulative transfers into HHS (`92,641`) were outpaced by sponsor discharges (`124,853`), yielding a **1.35x Discharge Offset Ratio**. However, in **2024** the offset ratio tightened to **0.98x**, demonstrating how quickly capacity pressure can re-emerge.
4. **Accurate Short-Term Forecasting:** Using strict chronological validation (90-day holdout), **damped Holt-Winters Exponential Smoothing** achieved **2.93% MAPE** (`MAE = 70.20`, `RMSE = 89.02`), providing a reliable 30-day planning horizon for shelter staffing and medical screening capacity.

## Policy Recommendations
- **Adopt Rolling 7-Day Net Intake Triggers:** Flag operational strain whenever 7-day rolling `Transfers - Discharges > 0` for 5+ consecutive reports.
- **Standardize Weekend Reporting Reconciliation:** Account for the 355 non-reporting calendar days (predominantly Fridays and Saturdays) when computing multi-day staffing schedules.
- **Integrate Forecasted Demand with Regional Bed Counts:** Pair the 30-day Holt-Winters census forecast with facility-level bed availability (not present in public aggregate data) to compute true occupancy headroom.

# Annex A — Executive exploratory analysis

## Definition and period

The new executive figures use `high_demand = daily_visits > historical_p90`, where each hospital's P90 is calculated on **2022–2023** daily visits and then held fixed through **2025**. The unit is a hospital-day. The analysed panel runs from **2022-01-01 to 2025-12-31**, with **14 hospitals and 20,454 complete hospital-days**. Sources: `notebooks/01_data_understanding_preparation/04_baseline_analysis.ipynb` cell 8; `notebooks/02_modeling_evaluation/07_feature_engineering.ipynb` cell 4; `data/processed/hospital_daily_2022_2025.csv`; `data/processed/modeling/hospital_thresholds.csv`. Reproducible script: [`../scripts/build_eda.py`](../scripts/build_eda.py).

| Weekday | High-demand days / hospital-days | Fixed-P90 prevalence |
|---|---:|---:|
| Monday | 943 / 2,926 | **32.23%** |
| Tuesday | 649 / 2,926 | 22.18% |
| Wednesday | 408 / 2,926 | 13.94% |
| Thursday | 340 / 2,912 | 11.68% |
| Friday | 412 / 2,912 | 14.15% |
| Saturday | 129 / 2,926 | **4.41%** |
| Sunday | 173 / 2,926 | 5.91% |

Source table: [`../tables/eda_weekday_prevalence.csv`](../tables/eda_weekday_prevalence.csv). Figure: [`../figures/eda_weekday_prevalence.png`](../figures/eda_weekday_prevalence.png) (also SVG).

| Year | High-demand days / hospital-days | Fixed-P90 prevalence |
|---|---:|---:|
| 2022 | 496 / 5,110 | 9.71% |
| 2023 | 505 / 5,110 | 9.88% |
| 2024 | 842 / 5,124 | 16.43% |
| 2025 | 1,211 / 5,110 | **23.70%** |

The combined training prevalence is **1,001/10,220 = 9.79%**, conventionally rounded to **9.8%**. The 2025 value is **1,211/5,110 = 23.70%**. Source table: [`../tables/eda_annual_demand_drift.csv`](../tables/eda_annual_demand_drift.csv). Figures: [`../figures/eda_annual_demand_drift.png`](../figures/eda_annual_demand_drift.png) and the A4 memo-sized [`../figures/eda_executive_summary.png`](../figures/eda_executive_summary.png) (both also SVG). This is an observed rise relative to a fixed historical threshold; the figures do not establish its cause.

## Reconciliation of 24.03% Monday and 2.77% Saturday

These two values are **correct for a different, descriptive definition**. `notebooks/01_data_understanding_preparation/03_exploratory_data_analysis.ipynb`, cells 18–19, calculates each hospital's P90 from **all 2022–2025 data**, then counts 703/2,926 Mondays (**24.03%**) and 81/2,926 Saturdays (**2.77%**). Original evidence: `data/processed/eda/high_demand_weekday.csv` and `figures/01_data_understanding_preparation/high_demand_weekday.png`. They must not be used as if they were the frozen-target EDA or compared directly with model prevalence. The new executive plots use 32.23% and 4.41% instead.

## Existing Annex A material recovered

Exact, unmodified copies and their original paths are catalogued in [`eda_original/manifest.csv`](eda_original/manifest.csv). Relevant figures include triage distribution, monthly demand heatmap, weekday demand volume, the original descriptive-P90 weekday chart, air-quality temporal patterns, environmental high-demand comparison and hospital environmental correlations. Relevant tables include `triage_distribution.csv`, `monthly_demand.csv`, `weekly_demand.csv`, the original `high_demand_weekday.csv`, `environmental_coverage.csv`, `adjusted_associations.csv`, `hospital_correlations.csv` and `high_demand_pollution_comparison.csv`.

Triage is dominated by category 4 (**2,083,509; 47.98%**) and category 3 (**1,460,448; 33.63%**); **297,334 (6.85%)** are unknown. Source: `data/processed/eda/triage_distribution.csv`, created by notebook 03 from `hospital_daily_2022_2025.csv`. Monthly seasonality is documented by `data/processed/eda/monthly_demand.csv` and the original heatmap. These describe demand volume, not the fixed-P90 target.

Environmental results are exploratory. In training rows with available measurements, adjusted demand correlations are **0.0277** for NO₂ lag-2 and **0.0243** for PM10 lag-2; source: `data/processed/environmental_analysis/adjusted_associations.csv`, notebook 06. Measurement dates are t−2, but real publication can be delayed; station matching is provisional. The association graphics do not demonstrate causality or operational feature availability. Sources: `notebooks/01_data_understanding_preparation/05_environmental_integration.ipynb` and `06_environmental_analysis.ipynb`; `docs/WP2/WP2-Report.pdf` pp. 2 and 25.


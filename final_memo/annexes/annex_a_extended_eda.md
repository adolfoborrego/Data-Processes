# Annex A — Extended Exploratory Data Analysis

## Content and exact results

The executive EDA uses the **frozen hospital-specific P90**: for each hospital, the 90th percentile of 2022–2023 daily attendance, with `high_demand = daily_visits > historical_p90`. The 2022-01-01–2025-12-31 panel contains **14 hospitals and 20,454 hospital-days**. Training prevalence is **1,001/10,220 = 9.79%**; 2025 prevalence is **1,211/5,110 = 23.70%**. The annual counts are 2022 **496/5,110 (9.71%)**, 2023 **505/5,110 (9.88%)**, 2024 **842/5,124 (16.43%)**, and 2025 **1,211/5,110 (23.70%)**. Monday prevalence over 2022–2025 is **943/2,926 = 32.23%** and Saturday **129/2,926 = 4.41%**. Sources: [original hospital-day file](../../data/processed/hospital_daily_2022_2025.csv), [frozen thresholds](../../data/processed/modeling/hospital_thresholds.csv), notebooks [04](../../notebooks/01_data_understanding_preparation/04_baseline_analysis.ipynb) and [07](../../notebooks/02_modeling_evaluation/07_feature_engineering.ipynb). Recalculation: [build_eda.py](../scripts/build_eda.py).

| Placement | Files |
|---|---|
| Main memo, small composite | [Executive EDA summary](../figures/eda_executive_summary.png) ([SVG](../figures/eda_executive_summary.svg)) |
| Extended EDA plots | [Weekday prevalence](../figures/eda_weekday_prevalence.png), [annual drift](../figures/eda_annual_demand_drift.png) and their SVGs |
| Exact plot data | [Weekday CSV](../tables/eda_weekday_prevalence.csv), [annual CSV](../tables/eda_annual_demand_drift.csv) |
| Original extended figures and tables | [Original EDA manifest](eda_original/manifest.csv), including triage, monthly heatmap, weekday demand volume and environmental exploratory analysis |

The project's earlier **24.03% Monday** and **2.77% Saturday** figures are valid only for notebook [03](../../notebooks/01_data_understanding_preparation/03_exploratory_data_analysis.ipynb)'s *descriptive* P90 recalculated over **all four years**. The source is [high_demand_weekday.csv](../../data/processed/eda/high_demand_weekday.csv); the figures are **not** the model target prevalence. Triage category 4 accounts for **2,083,509 (47.98%)** original attendances, category 3 for **1,460,448 (33.63%)**, and unknown triage for **297,334 (6.85%)** ([triage CSV](eda_original/triage_distribution.csv)). Notebook [06](../../notebooks/01_data_understanding_preparation/06_environmental_analysis.ipynb) reports training-period adjusted demand correlations of **0.0277** for NO₂ lag-2 and **0.0243** for PM10 lag-2 ([original table](../../data/processed/environmental_analysis/adjusted_associations.csv)).

## Provenance and limits

The [EDA audit narrative](eda_summary.md) records each computation and the source of every recovered original copy. Notebooks 02–06 generate the additional volume, triage, seasonality and air-quality outputs. The plots are descriptive: rising fixed-P90 prevalence does not establish a cause, pollutant associations are not causal, and measured pollutant date t−2 does not certify publication before the scoring cutoff. The provisional station mapping further limits environmental interpretation. Do not mix the descriptive-P90 weekday percentages with the frozen-target EDA.

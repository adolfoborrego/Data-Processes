# Annex D — Feature Engineering and Model Development

## Content and exact results

Include [feature_inventory.csv](../tables/feature_inventory.csv), [the complete 12-option candidate table](candidate_models_full.csv), [the compact six-pipeline table](../tables/candidate_models_compact.csv) and [the chronology diagram](../figures/chronological_validation.png) ([SVG](../figures/chronological_validation.svg)). The History configuration has **30 original predictor concepts**, **37 exported columns** including seven missingness flags, and **54 transformed columns** in the saved pipeline. Environmental has **32**, **41** and **58**, respectively. The 14 hospital one-hot identifiers, nine calendar inputs and seven historical-visit variables make up History; Environmental adds NO₂ and PM10 lag-2 plus their flags. Sources: [feature metadata](../../data/processed/modeling/feature_metadata.json), [saved model directory](../../data/processed/modeling/training/models/), notebooks [07](../../notebooks/02_modeling_evaluation/07_feature_engineering.ipynb) and [08](../../notebooks/02_modeling_evaluation/08_model_training.ipynb).

The target is `daily_visits > hospital-specific P90`, with P90 fitted only to 2022–2023. The hospital-specific [thresholds](../../data/processed/modeling/hospital_thresholds.csv) remain fixed through validation and test. Lags use `shift(2, 3, 7, 14, 28)` by hospital. The 7- and 28-day rolling means are calculated after `shift(2)`, so the latest included attendance is **t−2**; the windows cover **t−8…t−2** and **t−29…t−2**. The target-day attendance, triage and age summaries are excluded from predictors. Source: notebook 07; independent checks in [verification report](../verification_report.md).

| Stage | Inclusive dates | Hospital-days | Positive days | Purpose |
|---|---|---:|---:|---|
| Training | 2022-01-01–2023-12-31 | 10,220 | 1,001 | Fit preprocessing and candidates |
| Hyperparameter tuning | 2024-01-01–2024-06-30 | 2,548 | 374 | Choose one of two settings per pipeline by PR-AUC |
| Pipeline and threshold selection | 2024-07-01–2024-12-31 | 2,576 | 468 | Compare six pipelines under the cost/cap rule |
| Independent test | 2025-01-01–2025-12-31 | 5,110 | 1,211 | Evaluate the frozen choice |

Sources: [hyperparameter_search.csv](../../data/processed/modeling/training/hyperparameter_search.csv), [validation_results.csv](../../data/processed/modeling/training/validation_results.csv), [selected_model.json](../../data/processed/modeling/training/selected_model.json), and [test predictions](../../data/processed/modeling/evaluation/test_predictions.csv). The twelve tuning PR-AUC values are **2024 H1** measurements; the six thresholded metrics are **2024 H2**. Missing H2 values for the six rejected hyperparameter settings are left blank in Annex D rather than fabricated. All six H2 rows have the same population.

The selected **History Random Forest** uses **100 trees, max depth 8, minimum leaf 10** and decision threshold **`probability >= 0.55`**. On 2024 H2 it has **PR-AUC 0.495661**, **recall 343/468 = 73.2906%**, **precision 41.2260%**, **alert rate 32.2981%** and **4:1 weighted error 989**. The six selected-pipeline PR-AUC values range from **0.441428 to 0.522453**; History Logistic Regression has the highest H2 PR-AUC **0.522453**, but the Random Forest has the lowest 4:1 weighted error among candidates satisfying the hypothetical **<=35%** alert cap. The threshold was selected on 2024 H2, not optimized on 2025. Sources: notebook 08, [validation results](../../data/processed/modeling/training/validation_results.csv), [threshold search](../../data/processed/modeling/training/threshold_search.csv).

## Limits and assumptions

The cost ratio **4:1** and alert cap **35%** were design assumptions, not empirically approved hospital economics/capacity. Early 2022 P90 labels are retrospective relative to the complete 2022–2023 reference period. Measurement date t−2 does not certify publication of environmental data by the assumed alert time, and station selection used multi-year coverage. The final History model excludes air variables, but attendance-feed arrival by 00:00 on t−1 remains unverified. Do not compare 2024 H1 tuning PR-AUC with H2 selection metrics as if obtained on the same dates; do not revise the frozen threshold using 2025.

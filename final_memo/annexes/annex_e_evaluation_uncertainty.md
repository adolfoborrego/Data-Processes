# Annex E — Extended Evaluation and Uncertainty

## Content and exact 2025 results

Include [confusion matrix](../figures/confusion_matrix_2025.png), [full baseline comparison](baseline_comparison_full.csv), [compact comparison](../tables/baseline_comparison_compact.csv), [monthly table](../tables/monthly_performance.csv), [hospital table](../tables/hospital_performance.csv), [monthly recall](../figures/recall_by_month.png), [hospital recall](../figures/recall_by_hospital.png), [recall interval](../figures/recall_confidence_interval.png), [other metric intervals](../figures/metric_confidence_intervals.png) and [paired recall intervals](../figures/paired_recall_intervals.png). Each generated statistical figure also has an SVG. Sources: [2025 model predictions](../../data/processed/modeling/evaluation/test_predictions.csv), [saved baseline decisions](../../data/processed/baseline/test_predictions.csv), [final test metrics](../../data/processed/modeling/evaluation/final_test_metrics.csv), notebook [09](../../notebooks/02_modeling_evaluation/09_model_evaluation.ipynb); recalculation: [build_data_science_chapter.py](../scripts/build_data_science_chapter.py).

All four strategies are evaluated on the **same 5,110 hospital-days** and **1,211 high-demand days** in 2025. Confusion rows are actual demand and columns are predicted alert. Counts and metrics below are recomputed from saved decisions; displayed percentages use two-decimal rounding.

| Strategy | TP | FN | FP | TN | Recall | Precision | False alarm rate | Alert rate | 4:1 error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen History Random Forest | 493 | 718 | 509 | 3,390 | **40.71%** | **49.20%** | 13.05% | 19.61% | **3,381** |
| Always Alert | 1,211 | 0 | 3,899 | 0 | 100.00% | 23.70% | 100.00% | 100.00% | 3,899 |
| Monday Alert | 345 | 866 | 383 | 3,516 | 28.49% | 47.39% | 9.82% | 14.25% | 3,847 |
| Historical Demand (Lag-2) | 394 | 817 | 821 | 3,078 | 32.54% | 32.43% | 21.06% | 23.78% | 4,089 |

The frozen model's test **PR-AUC is 0.473993** and **ROC-AUC 0.723608** ([final_test_metrics.csv](../../data/processed/modeling/evaluation/final_test_metrics.csv)). The original 2025 recall **95% block-bootstrap interval is [32.7707%, 53.1176%]**, customarily displayed **[32.77%, 53.12%]**. Notebook 09 and [evaluation metadata](../../data/processed/modeling/evaluation/evaluation_metadata.json) specify **1,000 replicates**, contiguous **14-day date blocks**, all hospitals preserved within sampled dates, calendar-quarter stratification and percentile 2.5/97.5 bounds. Values come from [confidence_intervals.csv](../../data/processed/modeling/evaluation/confidence_intervals.csv), not a newly simulated distribution. Original paired baseline intervals are in [paired_baseline_intervals.csv](../../data/processed/modeling/evaluation/paired_baseline_intervals.csv).

Monthly recall includes January **0/103 (0.00%)**, April **2/107 (1.87%)**, August **153/171 (89.47%)** and September **2/74 (2.70%)**. H.C.U. Valladolid captures **27/153 (17.65%)** and misses **126** high-demand days. Every month and hospital has positive support, so recall is defined for all segments in these saved data; full TP/TN/FP/FN and supports are in the segment CSVs. The 2024 H2 **73.29%** selection recall and 2025 **40.71%** test recall are a major descriptive generalisation gap, not like-for-like evaluation periods.

## Limits and assumptions

The 2025 test is independent of model/threshold selection, but subgroup plots are retrospective and not separately validated operating points. The bootstrap represents block resampling of the observed 2025 regime; it does not cover future regime changes, model-selection uncertainty, feed failures or intervention feedback. Small segment positive counts warrant displaying numerator and denominator. The 2024 *annual* WP1 baseline validation uses 5,124 rows and must not be directly compared with six candidate metrics from 2024 H2's 2,576 rows. The model predicts high attendance, not a measured clinical outcome.

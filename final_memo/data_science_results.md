# Chapter 3 — Data Science: verified results and figure captions

This chapter uses the frozen project artefacts in `data/processed/modeling/` and `data/processed/baseline/`. The reproducible, read-only builder is `final_memo/scripts/build_data_science_chapter.py`. It checks the stored decisions and metric files before creating the tables and figures. PNGs are exported at 300 DPI; corresponding SVGs are in `final_memo/figures/`. No notebook, model, prediction or threshold was altered.

## 1. Candidate models and chronology

Training uses 2022-01-01–2023-12-31 (10,220 hospital-days). Hyperparameter tuning uses 2024-01-01–2024-06-30 (2,548; 374 positives). Pipeline and threshold selection uses 2024-07-01–2024-12-31 (2,576; 468 positives). The independent test uses 2025-01-01–2025-12-31 (5,110; 1,211 positives). Sources: `data/processed/modeling/training/selected_model.json`, `hyperparameter_search.csv`, `validation_results.csv`, and `data/processed/modeling/evaluation/test_predictions.csv`. The freeze point is the protocol boundary between selection and test; file timestamps alone cannot establish when it occurred operationally.

Twelve hyperparameter options were evaluated in the first half of 2024: two per algorithm and feature configuration. The six selected pipelines were then evaluated in the second half of 2024. The table below contains **selection-period** metrics only; tuning-period PR-AUC and all configurations are preserved separately in [Annex D candidate table](annexes/candidate_models_full.csv). Sources: `notebooks/02_modeling_evaluation/08_model_training.ipynb`, `data/processed/modeling/training/hyperparameter_search.csv`, and `validation_results.csv`; presentation table: [candidate_models_compact.csv](tables/candidate_models_compact.csv).

| Features | Algorithm | PR-AUC | Recall | Precision | Alert rate | Weighted error, 4:1 | Threshold | <=35% cap |
|---|---|---:|---:|---:|---:|---:|---:|---|
| History | Random Forest | 0.496 | 73.29% | 41.23% | 32.30% | **989** | 0.55 | Yes |
| History | Logistic Regression | 0.522 | 73.29% | 40.64% | 32.76% | 1,001 | 0.65 | Yes |
| Environmental | Logistic Regression | 0.521 | 66.45% | 43.93% | 27.48% | 1,025 | 0.70 | Yes |
| Environmental | Random Forest | 0.478 | 74.36% | 38.75% | 34.86% | 1,030 | 0.55 | Yes |
| History | Gradient Boosting | 0.454 | 71.79% | 38.84% | 33.58% | 1,057 | 0.60 | Yes |
| Environmental | Gradient Boosting | 0.441 | 71.37% | 37.70% | 34.39% | 1,088 | 0.60 | Yes |

The selected History Random Forest minimizes 4:1 weighted error among these six feasible pipelines. The History Logistic Regression has higher PR-AUC (0.522 versus 0.496), so the choice should be described as a constrained cost decision, not a PR-AUC win. Notebook 08 implements `>= threshold`; the independent prediction file confirms `>= 0.55`. Selection metrics must not be juxtaposed with 2025 test metrics as if obtained on the same population.

**Suggested caption — `chronological_validation.png`:** “Chronological evaluation protocol. Models train on 2022–2023; hyperparameters are tuned in January–June 2024; pipeline and decision threshold are selected in July–December 2024; the frozen History Random Forest and 0.55 threshold are assessed on the independent 2025 test.”

## 2. Independent test and baselines

The model's 2025 confusion counts are **TP 493, FN 718, FP 509, TN 3,390**. The test contains 5,110 hospital-days and 1,211 actual high-demand days. Recall is **40.7102%**, precision **49.2016%**, false alarm rate **13.0546%**, alert rate **19.6086%**, and 4:1 weighted error **3,381 hypothetical units** (`4 × 718 + 509`). Sources: `data/processed/modeling/evaluation/test_predictions.csv`, `final_test_metrics.csv`, and `baseline_comparison.csv`; independently recalculated in [baseline_comparison_full.csv](annexes/baseline_comparison_full.csv). Percentages in the matrix are normalized within each **actual-demand** row: TN 86.9%, FP 13.1%, FN 59.3%, TP 40.7%.

| Strategy | TP | TN | FP | FN | Recall | Precision | False alarm rate | Alert rate | Weighted error, 4:1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random Forest | 493 | 3,390 | 509 | 718 | 40.71% | 49.20% | 13.05% | 19.61% | **3,381** |
| Always Alert | 1,211 | 0 | 3,899 | 0 | 100.00% | 23.70% | 100.00% | 100.00% | 3,899 |
| Monday Alert | 345 | 3,516 | 383 | 866 | 28.49% | 47.39% | 9.82% | 14.25% | 3,847 |
| Historical Demand (Lag-2) | 394 | 3,078 | 821 | 817 | 32.54% | 32.43% | 21.06% | 23.78% | 4,089 |

All rows use the same 2025 dates, hospitals and target values; source decisions are `data/processed/modeling/evaluation/test_predictions.csv` and `data/processed/baseline/test_predictions.csv`. Displayed percentages are rounded to two decimals from integer counts. The [compact comparison](tables/baseline_comparison_compact.csv) and [full comparison](annexes/baseline_comparison_full.csv) are available for the memo and annex.

**Suggested caption — `confusion_matrix_2025.png`:** “Frozen Random Forest on 5,110 hospital-days in 2025. Counts and percentages are shown by actual demand class; 493 of 1,211 high-demand days generated an alert.”

## 3. Uncertainty and segment performance

The original block bootstrap uses **1,000 replicates**, 14-day contiguous date blocks, all hospitals retained within sampled dates, and sampling stratified by calendar quarter. The interval is the 2.5th–97.5th percentile range. The 2025 recall estimate of **40.71%** has a **95% interval of 32.77%–53.12%**. Sources: `notebooks/02_modeling_evaluation/09_model_evaluation.ipynb` (bootstrap implementation), `data/processed/modeling/evaluation/evaluation_metadata.json`, and `confidence_intervals.csv`. This interval is recovered, not simulated. The original source also provides intervals for precision, PR-AUC, alert rate, other metrics, and paired differences versus the baselines. Annex figures `metric_confidence_intervals.png` and `paired_recall_intervals.png` display those saved estimates from `confidence_intervals.csv` and `paired_baseline_intervals.csv`; no new interval estimator was substituted.

**Suggested caption — `recall_confidence_interval.png`:** “Recall on the independent 2025 test is 40.71%; the 95% block-bootstrap interval is 32.77%–53.12% (1,000 replicates, 14-day date blocks).”

Monthly and hospital results are derived from the same frozen test decisions, with full counts and positive support in [monthly_performance.csv](tables/monthly_performance.csv) and [hospital_performance.csv](tables/hospital_performance.csv). January recall is 0/103 (0.00%); August is 153/171 (89.47%); September is 2/74 (2.70%). Across hospitals, H.C.U. Valladolid is 27/153 (17.65%) with 126 false negatives. These are descriptive test subgroups, not separately selected operating points. Every one of the 12 months and 14 hospitals has positive cases, so no recall is undefined in these particular files. Source: `data/processed/modeling/evaluation/test_predictions.csv`; cross-check: `monthly_errors.csv` and `hospital_errors.csv`.

**Suggested captions:** `recall_by_month.png` — “Monthly recall of the frozen Random Forest in 2025; labels show actual high-demand support.” `recall_by_hospital.png` — “Hospital-level recall in 2025; labels show actual high-demand support. The shared threshold is 0.55.”

## 4. Explainability

The original **grouped permutation feature importance** uses 1,008 sampled 2025 hospital-days (six sampled dates per month × 12 months × 14 hospitals), eight permutations per group, and mean decrease in **Average Precision (PR-AUC)**. Baseline AP on that sample is **0.438252**. The ten groups and their original members are listed in [grouped_permutation_importance.csv](annexes/grouped_permutation_importance.csv); sources: `data/processed/modeling/explainability/permutation_importance.csv` and `explainability_metadata.json`. The largest mean AP drops are day-of-week group **0.120450** (repeat SD 0.012987) and annual-calendar group **0.077498** (SD 0.015550). The lag-3 group mean is **−0.006442**, meaning the observed permutations improved AP on this sample; this is not a causal effect. Repeat SD describes variability across eight shuffles, not a confidence interval.

**Suggested caption — `global_permutation_importance.png`:** “Grouped permutation importance for the frozen Random Forest on 1,008 sampled 2025 hospital-days. Bars show mean decrease in Average Precision; whiskers show the standard deviation across eight permutations. Calendar groups dominate this evaluation.”

For **H. Santiago Apóstol, 25 August 2025**, the saved true-positive prediction is **0.6824724009965341** (68.2% rounded), above the frozen **0.55** threshold. The SHAP explainer output is **class-1 probability**, not log-odds. Its base value is **0.5**; all 24 grouped contributions sum to **0.1824724009965331**, reproducing the prediction within floating-point precision. Sources: `notebooks/02_modeling_evaluation/10_model_explainability.ipynb`, `data/processed/modeling/explainability/individual_cases.csv`, `individual_case_contributions.csv`, and `explainability_metadata.json`; the notebook verifies additivity against `predict_proba`. The full signed values, input values and data-status fields are in [local_shap_contributions.csv](tables/local_shap_contributions.csv).

The principal contributions in **percentage points of predicted probability** are Monday demand pattern **+5.9686**, August demand pattern **+5.2380**, start-of-week timing **+3.9354**, and recent seven-day average demand **−3.3044**. “Monday demand pattern” and “start-of-week timing” encode overlapping calendar information; they are not independent causes. SHAP attributions explain this particular model output, not why demand occurred.

**Suggested captions:** `local_shap_santiago_apostol.png` — “Largest positive and negative probability contributions for a true-positive alert at H. Santiago Apóstol on 25 August 2025. The 68.2% prediction exceeds the frozen 55% alert threshold.” `local_shap_waterfall.png` — “Complete grouped SHAP additivity for the same case: 50.0% base probability plus 18.247 percentage points of contributions equals 68.247%.”

## 5. Business impact and KPI comparison

Weighted error means `r × FN + FP`, with **hypothetical** missed-day to false-alert ratios `r=1, 2, 4, 8`. At the principal 4:1 ratio, Random Forest yields **3,381** units, Always Alert **3,899**, Monday Alert **3,847**, and Historical Demand (Lag-2) **4,089**. This is a **17.3147% reduction (708 units)** versus Historical Demand, 13.2855% (518 units) versus Always Alert, and 12.1133% (466 units) versus Monday Alert. These are not euros or observed financial gains. Sources: `notebooks/02_modeling_evaluation/11_business_evaluation.ipynb`, `data/processed/modeling/business/cost_sensitivity.csv`, `break_even_conditions.csv`, and the saved prediction files; outputs: [cost_sensitivity.csv](tables/cost_sensitivity.csv), [kpi_impact.csv](tables/kpi_impact.csv), [cost break-even analysis](annexes/cost_break_even_analysis.md).

Versus Historical Demand, the model increases recall by **8.1751 percentage points** (40.7102% vs 32.5351%), gains **99 TP**, reduces **99 FN** and **312 FP**, and lowers alert rate by **4.1683 percentage points** (19.6086% vs 23.7769%). Relative recall improves **25.1269%**; relative weighted error falls **17.3147%**. The hypothetical <=35% alert-rate constraint admits the model, Monday Alert and Historical Demand; Always Alert (100%) fails it. The model has lowest weighted error among the eligible strategies at all four displayed cost ratios. The decisions remain unchanged in this sensitivity analysis.

**Suggested captions:** `weighted_error_4_to_1.png` — “2025 weighted error under a hypothetical 4:1 missed-day to false-alert ratio; lower is better. Always Alert exceeds the hypothetical 35% alert-rate cap.” `cost_sensitivity.png` — “Weighted error as the hypothetical miss weight varies from 1 to 8, holding all 2025 predictions fixed.”

## Discrepancies and limits to retain in the memo

- The presentation rounds or mistypes selection recall as **73.39%** in one place; `validation_results.csv` and 343/468 verify **73.29%**. See [verification_report.md](verification_report.md).
- **73.29% validation recall** and **40.71% test recall** are from different periods. This is a substantial temporal performance drop and should be stated plainly.
- The 2025 PFI and SHAP analyses explain the fixed model's test predictions. They did not select a new model or threshold, but they are retrospective analyses of the test period.
- Hospital and monthly rates can be unstable for small positive supports; show counts with percentages. The 95% bootstrap interval is for aggregate recall, not a separately validated interval for each subgroup.
- The source material gives hypothetical weighted errors and an alert-cap scenario. It does not give monetary costs, realized benefits, deployment evidence or operational proof of a historical freeze timestamp.

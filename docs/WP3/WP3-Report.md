# Hospital Emergency Demand Forecasting in Castilla y León

**Data Processes — Work Package 3: Data Science**

**Group 5 | Technical report | Retrospective analysis, 2022–2025**

This report extends the [WP1 business case](../WP1/WP1-Report.pdf) and the [WP2 data engineering design](../WP2/WP2-Report.pdf). It follows CRISP-DM: business understanding (Section 2), data understanding and preparation (Sections 3–4), modeling (Sections 5–6), evaluation (Sections 7–9), and deployment planning (Sections 10–12). Findings labelled **observed** come from the saved retrospective analysis. **Hypothetical** denotes illustrative decision weights and possible operational consequences; **proposed** denotes future actions or WP2 architecture assumptions. No prospective deployment has been evaluated.

The implementation is documented in [notebooks 07–11](../../notebooks/02_modeling_evaluation/) and their saved artifacts in [`data/processed/modeling/`](../../data/processed/modeling/). [Notebook 04](../../notebooks/01_data_understanding_preparation/04_baseline_analysis.ipynb) defines the WP1 baseline rules. Section 12.3 maps each of the eight WP3 tasks (features and target, technique, candidate models, evaluation, business translation, explainability, scalability and recommendation) to the section that answers it.

## 1. Executive Summary

**Decision:** improve and prospectively validate the alert system before operational deployment. WP3 predicts whether one hospital will have a historically high emergency attendance day at least 24 hours ahead. The frozen candidate is a **history-only Random Forest** (`history__random_forest`) with an alert threshold of **0.55**. It was fitted on 2022–2023, selected using 2024, and evaluated once on the independent 2025 test year. The model and threshold were not changed after that evaluation.

On **5,110 hospital-days across 14 hospitals** in 2025, 1,211 days met the fixed high-demand definition. The model detected **493**, missed **718**, and issued **509 false alerts**. Its recall was **40.71%**, precision **49.20%**, F1 **44.55%**, ROC-AUC **0.724**, and average precision (PR-AUC) **0.474**. The apparent recall decrease from **73.29% on the July–December 2024 selection window** is substantial, although the two windows differ in year and season. January and April had almost no detected high-demand days; H.C.U. Valladolid had **126 misses among 153 high-demand days**. These are reliability concerns, not established causal findings.

At the **hypothetical** primary weight of four missed-day units per false-alert unit, the model's 2025 weighted error score is **3,381**, versus **3,899** for Always Alert, **3,847** for Monday Alert, and **4,089** for Historical Demand (Lag 2). These are weighted classification errors, **not monetary savings** or measured patient benefits. At an 8:1 missed-day weight, Always Alert scores better than the model; it is a mathematical baseline but exceeds the hypothetical 35% alert-capacity constraint. Sacyl has not validated these weights, capacity limits, response actions, or the data arrival schedule. WP2 describes a plausible batch architecture, not a deployed service. The recommended next steps are to certify the data timeline, improve generalization in a new development cycle, agree operational costs and capacity with Sacyl, and conduct prospective shadow-mode evaluation before a supervised pilot.

## 2. Business Understanding and Objectives

### 2.1. Decision and stakeholders

**Objective and rationale.** WP1 framed the question as: *should a hospital operations manager prepare additional emergency resources for the following day?* An alert is assumed to be issued at **00:00 on day t−1** for hospital day *t*, giving at least 24 hours' notice. The unit is a **hospital-day**. The decision owner is the Hospital Operations Manager or designated ED lead; supporting users include ED leadership, nursing supervisors, workforce schedulers and a healthcare operations coordinator, with Sacyl data/IT governance responsible for access and feeds. The model supplies a probability and alert for human review; it does not order staffing changes or replace clinical decisions. The operational action would be to review anticipated demand against staffing, on-call arrangements, beds, local events, and capacity, then record a decision or override.

### 2.2. Outcome and success measures

**Measured outcome.** The outcome is whether daily visits exceed a hospital's 2022–2023 historical 90th percentile (P90). It measures **unusually high attendance relative to that hospital's historical demand**. It is not verified overcrowding, patient harm, waiting time, or a clinical acuity threshold. The original WP1 KPI is **recall of high-demand days**; precision, false alarms, alert rate, and missed days measure the burden of achieving that recall. WP1 defines false alarm rate as `FP / (FP + TN)`, with **normal-demand hospital-days** as its denominator. No staffing cost, occupancy, waiting-time, or patient-outcome data were available to establish realized business value.

### 2.3. Operational interpretation

**Decision interpretation.** A true positive (TP) is an anticipated high-demand day and could create an opportunity to prepare. A false negative (FN) is a missed high-demand day and could remove that opportunity. A false positive (FP) is an unnecessary alert that could consume review or preparation capacity. A true negative (TN) is a normal-demand day without an alert. The counts are observed; those possible consequences are **hypothetical** until responses are measured in a pilot. In operational terms, a **false positive** would typically cost the manager's review time plus any preparation triggered by the alert, such as calling in an extra on-call nurse or physician, extending a shift, or holding beds and cubicles that turn out not to be needed. A **false negative** would mean the emergency department meets a high-demand day with its routine staffing: longer waits, more pressure on the existing team, and last-minute reinforcements that are harder and more expensive to arrange. Because the second situation is more disruptive and can affect patients, Section 6 weights a missed day more heavily than a false alert; the exact ratio has not been validated with Sacyl (Section 9). [WP1's 2025 baseline comparison](../../figures/01_data_understanding_preparation/baseline_comparison_2025.png) illustrates why recall must be considered alongside alert burden.

## 3. Data Understanding and Feature Engineering

### 3.1. Source, grain and chronological partitions

**Implementation.** The [WP1 business case](../WP1/WP1-Report.pdf) reports **4,342,654 recorded ED attendances** from 2022–2025, aggregated into **20,454 hospital-days** across 14 hospitals. Notebook 07 loads [`hospital_environmental_daily_2022_2025.csv`](../../data/processed/integration/hospital_environmental_daily_2022_2025.csv) from the integration work and preserves one row per hospital-day. It exports two aligned configurations: **history** (37 predictor columns) and **environmental** (41 columns). Both contain the same hospital-days and targets. There are 14 fixed hospital identity indicators, nine target-date calendar fields (weekday, month, day, weekend, and cyclical encodings), five visit lags (*t−2, t−3, t−7, t−14, t−28*), two shifted rolling means (7 and 28 days, both ending at *t−2*), and fixed missing-value indicators. The optional environmental configuration adds `no2_lag2`, `pm10_lag2`, and their missing indicators. The selected model uses **history only**.

**Table 1. Hospital-day partitions and prevalence under the fixed training-era P90.**

| Chronological partition | Dates | Hospital-days | High-demand days | Prevalence |
|---|---|---:|---:|---:|
| Training | 2022–2023 | 10,220 | 1,001 | 9.79% |
| Validation | 2024 | 5,124 | 842 | 16.43% |
| Independent test | 2025 | 5,110 | 1,211 | 23.70% |

The rising share above a **fixed** historical P90 is an observed distribution change, not evidence of its cause. Calendar fields and hospital identity are known in advance. Visit history begins no later than *t−2*, consistent with WP1's forecast assumption. Lag and rolling features are created on each uninterrupted hospital series before splitting, allowing early 2024 and 2025 features to use **past** observations from the prior partition. No target-day visit count, triage count, age summary, or other target-day outcome enters the feature set.

### 3.2. Feature availability and missing data

**Missingness and environmental caveat.** Notebook 07 keeps all observations. It records missing flags and fills numeric values using medians computed exclusively on 2022–2023 training rows. Notebook 08 restores flagged missing values before each fit so its pipeline imputers learn only from their fitting rows. Across the complete retrospective panel, `no2_lag2` has **1,725** missing hospital-days and `pm10_lag2` has **2,008**; on the 2025 test split, the respective missing shares are **15.0%** and **15.9%**. Available pollutant measurements are dated *t−2*, but **validated air-quality data can be published up to 10 days late** (WP2 feedback), so a *t−2* value would often be unavailable when the next-day alert is issued; station-to-hospital mapping is also provisional, and the upstream station choice used multi-year availability. Thus environmental features are not certified for live alerts, and their absence from the preferred model should not be interpreted as proof that environmental conditions have no clinical or forecasting relevance.

### 3.3. Feature export contract

**Operational rationale.** Separate feature configurations test whether environmental measurements add predictive value without making the core alert dependent on an unverified publication schedule. Missing indicators retain hospital-days while exposing data gaps for review. The export contract and training-only imputation statistics are in [`feature_metadata.json`](../../data/processed/modeling/feature_metadata.json); hospital P90 values are in [`hospital_thresholds.csv`](../../data/processed/modeling/hospital_thresholds.csv). Notebook 07 generates tables rather than a separate figure; useful visual context is the WP1 [weekly demand pattern](../../figures/01_data_understanding_preparation/weekly_demand_pattern.png).

## 4. Target Definition and Leakage Prevention

### 4.1. Retrospective target definition

**Exact WP1 label.** For hospital *h*, notebook 07 calculates `P90_h = quantile_0.90(daily_visits_h during 2022–2023)` using pandas' `quantile(0.90)` and defines `high_demand_(h,t) = 1[daily_visits_(h,t) > P90_h]`. The comparison is **strictly greater than**, and the same hospital-specific P90 is applied to training, 2024 validation, and 2025 test rows. The threshold is an audit field, **not a model predictor**. This preserves the original WP1 baseline comparison.

### 4.2. Retrospective label and internal-fold audit

**Training-label limitation.** The final 2022–2023 P90 was defined retrospectively: it was not available at the beginning of 2022. An apparent forward fold trained through 2022 and scored in early 2023 would have labels whose threshold depends on later 2023 outcomes. Notebook 08 therefore **does not use internal 2023 folds for hyperparameter or model selection**. It retains them only as a retrospective diagnostic. Both halves cover all 14 hospitals, but positive prevalence changes from **122/2,534 (4.8%) in 2023 H1** to **383/2,576 (14.9%) in H2**; a diagnostic Logistic Regression PR-AUC changes from **0.074 to 0.456**. Seasonal and class-distribution changes are observed, while the relative contribution of each cause cannot be isolated. These diagnostic scores are unsuitable as prospective selection evidence.

### 4.3. Leakage controls

**Implemented guards.** Model fits use 2022–2023 rows only; hyperparameter settings use January–June 2024; model and threshold selection uses July–December 2024; the frozen rule is evaluated on 2025 only afterward. Scikit-learn `Pipeline` and `ColumnTransformer` fit imputers, weekday/month encoders, and the Logistic Regression scaler on training rows. Class balancing is applied within fits; no random oversampling crosses time partitions. Code assertions check ordered feature columns, dates, labels, hospital coverage, one hospital-day per prediction, and agreement with WP1's saved threshold audit. The 2025 labels are retained for final evaluation but do not influence features or model choice. [Notebook 08's validation trade-off figure](../../figures/02_modeling_evaluation/model_training/validation_2024_h2_alert_tradeoff.png) should be described as **selection-period** evidence.

## 5. Modeling Techniques and Candidate Models

### 5.1. Candidate pipelines

**Why supervised classification.** The use case has a known historical outcome for every hospital-day (whether attendance exceeded the hospital's P90) and a binary decision (alert or no alert), so the problem is framed as **supervised binary classification**. An unsupervised approach (for example, clustering or anomaly detection on daily attendance) could describe unusual days after they happen, but it would not learn the link between information available at *t−1* and the next day's outcome, and its output could not be evaluated directly against WP1's recall-based KPI and baselines. Regression of the daily visit count was not chosen because the manager's decision is an alert, and the WP1 baselines and success measure are defined on the same binary label.

**Implementation and rationale.** Notebook 08 trains three binary classifiers on each feature configuration, yielding **six candidate pipelines**. Logistic Regression provides a regularized linear reference; Random Forest captures nonlinear interactions with bounded depth and leaf size; Gradient Boosting offers a second tree ensemble with a small parameter grid. Each has the same hospital-day target and temporal partitions. `day_of_week` and `month` are one-hot encoded; numeric features use a median imputer, and only Logistic Regression also scales numeric columns. Logistic Regression uses balanced class weights, Random Forest uses `balanced_subsample`, and Gradient Boosting receives balanced sample weights. Fixed random seed **42** supports repeatability.

**Class weights and the FN:FP cost ratio.** The two mechanisms have different roles. Balanced class weights correct for the **class imbalance** during fitting: with a 9.79% training prevalence, each high-demand day weighs roughly nine times as much as a normal day in the loss. The **FN:FP cost ratio** is applied afterwards, when the alert threshold is chosen by minimizing `4 × FN + FP` on the selection window (Section 6.1). Moving the threshold and reweighting the loss are two ways of introducing the same asymmetric cost; applying the 4:1 ratio in both places would count it twice unless the threshold were re-tuned. A cost-weighted loss (`class_weight = {0: 1, 1: r}`) is therefore left as a candidate for the next development cycle (Section 12.2), not a retrospective change to the frozen model. A side effect of reweighting is that model scores are **not calibrated probabilities**: a score of 0.55 should be read as a risk score above the alert threshold, not as a 55% chance of high demand.

### 5.2. Search scope and preprocessing

The deliberately small search tests two settings per algorithm and feature configuration (**12 combinations**). Logistic Regression varies `C` (0.1, 1.0); Random Forest tests 100 trees with depth/leaf settings of **8/10** and **12/5**; Gradient Boosting tests 80 or 100 estimators with shallow trees and specified learning rates. January–June 2024 average precision chooses each candidate's setting. July–December 2024 then compares six refitted candidates at eligible thresholds. This limits computation and complexity, but is not an exhaustive search. Full settings and scores are in [`hyperparameter_search.csv`](../../data/processed/modeling/training/hyperparameter_search.csv).

**Business meaning.** Model diversity tests whether extra nonlinearity or optional pollution inputs improve the alert trade-off, while maintaining an interpretable WP1 reference. The preferred history-only configuration avoids reliance on provisional environmental availability. Its selection does **not** establish that a more complex model would be operationally useful or that pollution has no effect. The [validation ROC/PR curves](../../figures/02_modeling_evaluation/model_training/validation_2024_h2_selected_model_roc_pr.png) show ranking for the selected candidate in its selection window, not independent test performance.

## 6. Training, Validation and Model Selection

### 6.1. Chronological tuning and selection rule

**Procedure.** Every pipeline is fitted on all 2022–2023 training rows. January–June 2024 selects a hyperparameter setting by PR-AUC; **July–December 2024** (2,576 hospital-days, 468 positives) selects a threshold from **0.10 to 0.90 in 0.05 steps** for each of the six candidates. The frozen **hypothetical operational rule** minimizes `4 × FN + FP`, with an alert rate no greater than **35%**. Ties prefer fewer misses, fewer false alerts, and then a higher threshold. The four-to-one weight and capacity cap were not measured or approved by Sacyl. **Always Alert remains a mathematically valid baseline** but, at a 100% alert rate, is not eligible under that proposed cap.

### 6.2. Selection-period results

**Table 2a. Candidate discrimination and alert thresholds on identical July–December 2024 observations.**

| Candidate | Threshold | Precision | Recall | PR-AUC |
|---|---:|---:|---:|---:|
| History / Random Forest **selected** | **0.55** | 41.23% | 73.29% | 0.496 |
| History / Logistic Regression | 0.65 | 40.64% | 73.29% | 0.522 |
| Environmental / Logistic Regression | 0.70 | 43.93% | 66.45% | 0.521 |
| Environmental / Random Forest | 0.55 | 38.75% | 74.36% | 0.478 |
| History / Gradient Boosting | 0.60 | 38.84% | 71.79% | 0.454 |
| Environmental / Gradient Boosting | 0.60 | 37.70% | 71.37% | 0.441 |

**Table 2b. Alert burden and hypothetical selection score for the same candidates and observations.**

| Candidate | FP | FN | Alert rate | 4:1 score |
|---|---:|---:|---:|---:|
| History / Random Forest **selected** | 489 | 125 | 32.30% | **989** |
| History / Logistic Regression | 501 | 125 | 32.76% | 1,001 |
| Environmental / Logistic Regression | 397 | 157 | 27.48% | 1,025 |
| Environmental / Random Forest | 550 | 120 | 34.86% | 1,030 |
| History / Gradient Boosting | 529 | 132 | 33.58% | 1,057 |
| Environmental / Gradient Boosting | 552 | 134 | 34.39% | 1,088 |

*Source: [`validation_results.csv`](../../data/processed/modeling/training/validation_results.csv). All rows use identical 2024 H2 observations. PR-AUC compares probability rankings; the weighted score compares binary alerts at each selected threshold. Consequently, the highest PR-AUC alone need not win the operational rule.*

The selected pipeline is a Random Forest with **100 trees, maximum depth 8, minimum leaf size 10**, history features, and threshold **0.55**. Its 2024 H2 confusion counts are **TP 343, TN 1,619, FP 489, FN 125**, with **ROC-AUC 0.817** and **F1 0.528**. A sensitivity check on the same validation window and 35% cap selects environmental Logistic Regression at threshold **0.75** under a **2:1** weight, but retains history Random Forest at **4:1 and 8:1**. This demonstrates that the preference depends on the assumed cost ratio.

![2024 H2 candidate alert trade-off](../../figures/02_modeling_evaluation/model_training/validation_2024_h2_alert_tradeoff.png)

**Figure 1.** Candidate alert rate and 4:1 weighted error on the July–December 2024 selection window. The 35% alert-capacity line and costs are hypothetical; this is not independent test performance.

The 4:1 rule was frozen in [`selected_model.json`](../../data/processed/modeling/training/selected_model.json) before 2025 test evaluation. The validation numbers are **selection estimates**, not independent generalization estimates.

## 7. Independent Test Evaluation and WP1 Baseline Comparison

### 7.1. Independent test protocol

**Implementation.** Notebook 09 loads the frozen saved pipeline and threshold, checks the 2025 feature schema and label against WP1's audit, and produces probabilities and binary alerts for **every one of the same 5,110 hospital-days**. It reconstructs Always Alert, Monday Alert, and Historical Demand (Lag 2) using WP1's exact rules and verifies their predictions and confusion totals against saved WP1 results. No test outcome changes the model or threshold. Ranking metrics apply to the model probabilities; deterministic baselines are compared at their fixed alert rules.

### 7.2. Frozen model performance

**Table 3. Frozen model confusion matrix on the independent 2025 test year.**

| Actual / Alert | No alert | Alert | Total |
|---|---:|---:|---:|
| Normal demand | **TN 3,390** | **FP 509** | 3,899 |
| High demand | **FN 718** | **TP 493** | 1,211 |
| Total | 4,108 | 1,002 | **5,110** |

**Test metrics:** accuracy **75.99%**, precision **49.20%**, recall **40.71%**, specificity **86.95%**, F1 **44.55%**, ROC-AUC **0.724**, PR-AUC **0.474**, false alarm rate **13.05%** (`509/3,899`), and alert rate **19.61%** (`1,002/5,110`). Positive prevalence is **23.70%**, so PR-AUC should be read in that context.

![Frozen-model confusion matrix on 2025 hospital-days](../../figures/02_modeling_evaluation/model_evaluation/test_2025_confusion_matrix.png){width=65%}

**Figure 2.** Independent 2025 confusion matrix for the frozen Random Forest at threshold 0.55; the 718 false negatives are missed high-demand hospital-days.

**Normalized reading.** Because high-demand days are only 23.70% of the test year, raw counts are dominated by normal days. Normalizing each row by the actual outcome gives the rates a manager can act on:

**Table 3b. Row-normalized 2025 confusion matrix (share of each actual outcome).**

| Actual / Alert | No alert | Alert |
|---|---:|---:|
| Normal demand (3,899 days) | **86.95%** (TN, specificity) | **13.05%** (FP, false alarm rate) |
| High demand (1,211 days) | **59.29%** (FN, miss rate) | **40.71%** (TP, recall) |

In plain terms: **out of every 10 high-demand days, the model warns about 4 and misses 6; out of every 100 normal days, it raises about 13 unnecessary alerts.** Reading the same counts by column, **about half of the alerts (49.20%) correspond to a real high-demand day**, and 82.52% of the days without an alert (`3,390/4,108`) are indeed normal.

![](../../figures/02_modeling_evaluation/model_evaluation/test_2025_confusion_matrix_normalized.png){width=65%}\

**Figure 2b.** Row-normalized 2025 confusion matrix with counts in brackets. Each row sums to 100% of the actual outcome, so the high-demand row shows recall and miss rate directly.

The [2025 ROC and precision-recall curves](../../figures/02_modeling_evaluation/model_evaluation/test_2025_roc_pr_curves.png) are also available as a 300 DPI export.

### 7.3. Comparison with WP1 baselines

**Table 4a. Matched 2025 confusion counts for the frozen model and original WP1 rules.**

| 2025 strategy | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| **Frozen Random Forest** | **493** | **3,390** | **509** | **718** |
| Always Alert | 1,211 | 0 | 3,899 | 0 |
| Monday Alert | 345 | 3,516 | 383 | 866 |
| Historical Demand (Lag 2) | 394 | 3,078 | 821 | 817 |

**Table 4b. Matched 2025 classification and alert metrics for the same observations.**

| 2025 strategy | Precision | Recall | F1 | False alarm rate | Alert rate |
|---|---:|---:|---:|---:|---:|
| **Frozen Random Forest** | **49.20%** | **40.71%** | **44.55%** | **13.05%** | **19.61%** |
| Always Alert | 23.70% | 100.00% | 38.32% | 100.00% | 100.00% |
| Monday Alert | 47.39% | 28.49% | 35.59% | 9.82% | 14.25% |
| Historical Demand (Lag 2) | 32.43% | 32.54% | 32.48% | 21.06% | 23.78% |

*Source: [`baseline_comparison.csv`](../../data/processed/modeling/evaluation/baseline_comparison.csv). The false alarm denominator is identical to WP1's. All four rows include the same 14 hospitals and dates; the historical-lag baseline has no missing lag on 2025 observations.*

**Interpretation of trade-offs.** Relative to Monday Alert, the frozen model detects **148 additional high-demand days** but sends **126 more false alerts**. Relative to Historical Demand (Lag 2), it has **99 fewer misses and 312 fewer false alerts**. Relative to Always Alert, it avoids **3,390 false alerts** but misses **718** days that Always Alert would flag. Always Alert demonstrates the ceiling for recall and the cost of indiscriminate alerting, not a feasible strategy under the proposed 35% cap. No comparison proves that extra alerts would have led to staffing changes or better patient outcomes.

### 7.4. Temporal and hospital-level error patterns

**Generalization and heterogeneity.** The model's recall fell from **73.29% in the July–December 2024 selection window** to **40.71% in the full 2025 test year**, a **32.58 percentage-point** difference. The windows differ in both year and season; the selection period is also optimized on its own labels, so this comparison cannot isolate drift, seasonality, or another cause. The 2025 positives share was **23.70%**, versus **18.17%** in 2024 H2. The annual average conceals important local failures:

**Table 5. Selected monthly and hospital-level 2025 error concentrations.**

| 2025 segment | Positive days | Detected (TP) | Missed (FN) | False alerts (FP) | Recall | Operational concern |
|---|---:|---:|---:|---:|---:|---|
| January | 103 | 0 | 103 | 4 | 0.0% | Almost no alerts despite high-demand days. |
| April | 107 | 2 | 105 | 2 | 1.9% | Similar missed-day concentration. |
| August | 171 | 153 | 18 | 95 | 89.5% | Stronger detection with many unnecessary alerts. |
| December | 120 | 97 | 23 | 156 | 80.8% | High alert burden despite better recall. |
| H.C.U. Valladolid | 153 | 27 | 126 | 15 | 17.6% | The largest hospital-specific miss count. |
| C.A. Segovia | 153 | 58 | 95 | 20 | 37.9% | Same positive count as Valladolid, different detection. |

Spring recall was **9.7%**, compared with **66.4%** in summer; September alone detected **2 of 74** positives. These observed patterns threaten reliability for a manager who must plan by hospital and season. Their causes have **not** been established.

![Errors by hospital and month in 2025](../../figures/02_modeling_evaluation/model_evaluation/test_2025_errors_by_hospital_month.png)

**Figure 3.** Hospital- and month-level false positives and false negatives on the 2025 test set. The pattern shows heterogeneous reliability; it does not identify the cause.

The [`monthly_errors.csv`](../../data/processed/modeling/evaluation/monthly_errors.csv) and [`hospital_errors.csv`](../../data/processed/modeling/evaluation/hospital_errors.csv) exports provide the full segment-level evidence.

## 8. Model Explainability and Trust

### 8.1. Global predictive reliance

**Implementation.** Notebook 10 verifies that the frozen model exactly reproduces notebook 09's 2025 probabilities and alerts. Grouped permutation importance measures the change in **average precision** after shuffling original input groups on a fixed sample of **1,008 hospital-days** (six dates per month, all hospitals), with eight repeats. SHAP `TreeExplainer` explains the saved forest's **class-1 probability** on a separate **336 hospital-day** sample (two dates per month, all hospitals) plus six deterministic illustrative cases. Its expected class-1 probability plus SHAP contributions reconstructs predicted probability within numerical tolerance. An alert is still the separate comparison `probability ≥ 0.55`; SHAP values do not directly explain a resource decision.

**Table 6. Permutation importance on a fixed 2025 sample; decreases in average precision.**

| Permuted original-input group | Mean drop in sample PR-AUC | Repeat SD |
|---|---:|---:|
| Weekday/calendar group | 0.1205 | 0.0130 |
| Annual calendar group | 0.0775 | 0.0156 |
| Visits lag 14 days | 0.0117 | 0.0057 |
| Visits rolling mean, 28 days | 0.0117 | 0.0053 |
| Visits lag 7 days | 0.0116 | 0.0048 |
| Hospital identity group | 0.0062 | 0.0053 |

The model's **strongest observed predictive reliance is on calendar-related inputs**, with historical demand providing additional signal. Grouped SHAP likewise ranks `annual_sin` (**0.0543** mean absolute probability contribution), `day_of_year` (**0.0386**), month (**0.0317**), and weekday (**0.0307**) ahead of most individual history fields. For SHAP grouping, signed contributions from all one-hot hospital, weekday, or month columns are summed **within each row**, then absolute values are averaged. At the broader family level, mean absolute **net** contributions are **0.1503 calendar**, **0.0494 historical demand**, and **0.0069 hospital identity** on the fixed sample. These totals involve unequal numbers of transformed columns and correlated inputs; cancellation means they are **not normalized causal or business-effect comparisons**.

![Permutation importance for the frozen model](../../figures/02_modeling_evaluation/explainability/test_2025_permutation_importance.png)

**Figure 4.** Repeated permutation importance on 1,008 fixed 2025 hospital-days, measured as change in average precision. Bars describe predictive reliance, not causal influence.

The [grouped SHAP figure](../../figures/02_modeling_evaluation/explainability/test_2025_grouped_shap_importance.png) and [historical-feature partial-dependence plots](../../figures/02_modeling_evaluation/explainability/test_2025_history_partial_dependence.png) provide complementary views. Partial dependence may create unrealistic combinations of correlated lag variables.

### 8.2. Local explanations and reviewability

**Illustrative individual reviews.** The six exported cases are selected reproducibly near each outcome group's median probability; they do not represent the population. Examples demonstrate how a manager could challenge a score using the actual input values, missing/imputed flags, and signed model contributions:

**Table 7. Selected individual explanations; SHAP entries are class-1 probability contributions.**

| Example | Actual / alert | Frozen probability | Leading local patterns | Operational reading |
|---|---|---:|---|---|
| H. Santiago Apóstol, 25 Aug 2025 | High / alert (TP) | 0.682 | Monday **+0.060**, August **+0.052**, 7-day visit mean 80.571 **−0.033** | The score crossed 0.55; a manager could review preparedness, not assume saturation. |
| H. Medina del Campo, 16 Aug 2025 | Normal / alert (FP) | 0.627 | August **+0.128**, weekend **−0.069**, annual sine **+0.061** | An alert was unnecessary in retrospect; alert review capacity matters. |
| C.A. Segovia, 14 Apr 2025 | High / no alert (FN) | 0.362 | April **−0.081**, day of year **−0.078**, Monday **+0.073** | The score stayed below 0.55; a missed opportunity to prepare is possible, not measured. |
| H.C.U. Valladolid, 11 Oct 2025 | High / no alert (FN) | 0.253 | Weekend **−0.070**, weekday sine **−0.063**, Saturday **−0.058** | A local missed case illustrates the hospital-level reliability concern. |

The six-case [figure](../../figures/02_modeling_evaluation/explainability/test_2025_individual_case_shap_contributions.png), [`individual_cases.csv`](../../data/processed/modeling/explainability/individual_cases.csv), and [`individual_case_contributions.csv`](../../data/processed/modeling/explainability/individual_case_contributions.csv) also contain a true negative and a January miss. They explicitly show source feature values and imputation status; none of these six cases required imputation. An operational interface should show hospital/date, probability, threshold, recent source values, missingness, contributions, and an override log. **Permutation importance and SHAP explain the model's associations; they do not prove causes of demand, clinical validity, or a correct staffing action.**

## 9. Business Impact and Cost Sensitivity

### 9.1. Hypothetical weighted-error scenarios

**Implemented calculation.** Notebook 11 uses the matched 2025 confusion counts to calculate `weighted error = r × FN + FP`, assigning one **hypothetical unit** to a false alert and `r ∈ {1, 2, 4, 8}` to a missed day. The frozen model and threshold are unchanged for every scenario. The 35% alert-rate cap belonged to the **2024 selection rule**; notebook 11 retains Always Alert as a mathematical comparator even though it violates that proposed capacity constraint. There are no measured euros, labor hours, staffing responses, or clinical outcome costs.

**Table 8. Weighted classification errors on 2025 observations; all units are hypothetical.**

| Strategy | 1:1 units | 2:1 units | **4:1 units** | 8:1 units |
|---|---:|---:|---:|---:|
| **Frozen Random Forest** | **1,227** | **1,945** | **3,381** | 6,253 |
| Always Alert | 3,899 | 3,899 | 3,899 | **3,899** |
| Monday Alert | 1,249 | 2,115 | 3,847 | 7,311 |
| Historical Demand (Lag 2) | 1,638 | 2,455 | 4,089 | 7,357 |

### 9.2. Sensitivity and break-even conditions

At the **preselected 4:1** weight, the model has **518 fewer units (13.3%)** than Always Alert, **466 fewer (12.1%)** than Monday Alert, and **708 fewer (17.3%)** than the lag-2 rule. Lower is better under this particular hypothetical scale. Against Monday Alert at 1:1, the difference is only **22 units (1.8%)**, and its paired bootstrap interval spans zero (Section 11). Against Always Alert, the algebraic break-even weight is approximately **4.72:1**; above that, Always Alert has a lower weighted error score. The model becomes lower-cost than Monday Alert above approximately **0.85:1**. It has fewer FNs **and** fewer FPs than the lag-2 baseline, so there is no nonnegative break-even ratio against that rule. These are mathematical trade-offs, not a business case for indiscriminate alerting or realized savings. WP1's broader illustrative net-value expression was `TP × B − FP × C − K`, where benefit per useful anticipation (`B`), false-alert response cost (`C`), and fixed implementation cost (`K`) remain unknown. WP3's `r × FN + FP` is a **relative error-weight sensitivity analysis**, not an estimate of that net value and not a substitute for measuring `B`, `C`, and `K`. Sacyl must validate the weight ratio, alert capacity, feasible response, and value of advance notice.

![Hypothetical 2025 weighted-error sensitivity](../../figures/02_modeling_evaluation/business_evaluation/test_2025_cost_sensitivity.png)

**Figure 5.** Matched 2025 weighted-error scores across illustrative FN:FP ratios. These units are not euros or measured operational effects; Always Alert exceeds the hypothetical 35% alert-rate cap.

The [`cost_sensitivity.csv`](../../data/processed/modeling/business/cost_sensitivity.csv) and [`break_even_conditions.csv`](../../data/processed/modeling/business/break_even_conditions.csv) exports retain the exact scenario values.

## 10. Scalability and Deployment Architecture

### 10.1. Proposed data and alert flow

**WP2 alignment.** [WP2 report](../WP2/WP2-Report.pdf), particularly pages 2–3 and 8–11, proposes authorised daily Sacyl HIS/HCIS extraction, air-quality publication checks, and monthly facility-registry snapshots; Airflow scheduling and Python ETL; MinIO landing/raw storage; PostgreSQL Silver/Gold hospital-day tables; and an operational alert table with append-only review history. A proposed scheduled scoring step would load a versioned model, feature schema and 0.55 threshold, validate source freshness, score each hospital, and deliver alerts to an internal dashboard/API with a human review trail. Retraining would be a separately governed cycle with new training data and forward validation, not an automatic response to this 2025 test.

### 10.2. Capacity assumptions and computational scope

**Scale assessment.** WP2 gives **design assumptions**, not deployed measurements: under **5,000 source records/day**, under **10 GB** estimated storage, a daily pipeline target below **five minutes**, and proposed application and database VMs each with **4 vCPU, 16 GB RAM and 100 GB SSD**. It proposes **24-hour RPO and 4-hour RTO** without a high-availability cluster. At the current 14-hospital scope, one daily score per hospital is a small proposed inference workload. The likely scaling work lies in ingestion, hospital/station matching, source quality, backfills, feature recomputation, audit and monitoring. WP2 separately reports a local benchmark of approximately **eight seconds to parse 4.3 million historical records**; that test does not measure end-to-end service or model-inference latency. No representative deployed latency or memory benchmark has been performed. Additional hospitals or histories should trigger load and recovery tests before infrastructure claims are made.

**Training, scoring and users.** The model is trained on aggregated hospital-days, not on individual visits: four years of data for 14 hospitals are about 20,000 rows and 37 features. Training cost grows roughly linearly with the number of hospital-days and trees, so adding hospitals or years increases it proportionally but keeps it within a single-machine batch job; it also runs only in governed retraining cycles (for example, yearly), not daily. Scoring is one row per hospital per day, so 14 or even several hundred hospitals remain a trivial inference load. The number of users does not affect the model at all: predictions are computed once per batch and stored in the alert table, and managers read them from the dashboard/API. Growth in users therefore scales the dashboard and database read capacity, which WP2's PostgreSQL design can serve with standard read replicas or caching if needed.

### 10.3. Forecast-cutoff reconciliation

**Critical timing reconciliation.** WP3 assumes the alert at **00:00 on t−1** can use complete visit counts through **t−2**. WP2's source table proposes a **D−1 batch at 00:30**. If the visit data for *t−2* arrive only with that 00:30 batch on *t−1*, they would arrive **after** the assumed alert time. The documents do not establish the actual delivery semantics, so the 24-hour operational horizon is **not yet certified**. Before a pilot, Sacyl must timestamp extraction, aggregation, feature availability, scoring, and alert delivery; either establish earlier availability or revise and revalidate the issuance schedule without silently shortening the promised horizon. Validated environmental data can be published up to 10 days late, and its station mapping remains provisional; this frozen history-only model does not need pollution measurements for inference.

### 10.4. Governance and monitoring

**Governance.** WP2 proposes on-premise healthcare-data control, authorised service accounts, pseudonymisation/minimisation before analytics, encryption at rest and in transit, retention, idempotent ingestion, quality gates, versioned mappings, and an alert/audit schema. A real service would additionally monitor missing and delayed hospital-days, lag completeness, duplicate keys, schema changes, probability/alert distributions, calibration, and recall/false alerts by hospital and month once labels mature. A manager should retain override authority and an incident/fallback path. These are **proposed safeguards**, not currently verified production controls. See notebook 11's [`scalability_assessment.csv`](../../data/processed/modeling/business/scalability_assessment.csv) and [`deployment_readiness.csv`](../../data/processed/modeling/business/deployment_readiness.csv). No deployment benchmark figure exists; none is invented here.

## 11. Limitations, Uncertainty and Risks

### 11.1. Block-bootstrap uncertainty

**Bootstrap estimates.** Notebook 09 uses **1,000 seeded replicates** of **14-day contiguous date blocks**, resampled within calendar quarters while moving all hospitals on each selected date together. Notebook 11 uses the same **paired** block method to compare weighted costs. This preserves same-day hospital dependence and some short-range time dependence. The 95% percentile intervals below are conditional on this one year, frozen rule, block length and quarterly resampling; they are not guaranteed future-performance ranges or evidence of causal benefit.

**Table 9. Independent 2025 metric intervals from the quarterly block bootstrap.**

| 2025 model metric | Point estimate | 95% block-bootstrap interval |
|---|---:|---:|
| Recall | 40.71% | 32.77%–53.12% |
| Precision | 49.20% | 44.32%–56.23% |
| False alarm rate | 13.05% | 9.37%–16.66% |
| ROC-AUC | 0.724 | 0.705–0.771 |
| PR-AUC | 0.474 | 0.414–0.561 |

At the hypothetical **4:1** weight, paired intervals for **model minus baseline** weighted units are **−1,213 to −302** versus Always Alert (point **−518**), **−1,055 to −106** versus Monday Alert (point **−466**), and **−1,083 to −461** versus the lag-2 rule (point **−708**). They describe resampling stability under the chosen retrospective design; they do **not** show statistical significance of an economic or clinical effect. At **1:1** versus Monday Alert, the point difference is **−22** but the paired interval is **−157 to +62**. At **8:1**, the model is worse than Always Alert by **2,354 hypothetical units**. Full intervals are in [`confidence_intervals.csv`](../../data/processed/modeling/evaluation/confidence_intervals.csv) and [`paired_cost_intervals.csv`](../../data/processed/modeling/business/paired_cost_intervals.csv).

### 11.2. Methodological and operational limitations

**Main risks and interpretation.** (1) The 2024 H2 selection window and full-year 2025 test are different in season, prevalence, and optimization status. (2) Monthly and hospital variation is large, with severe winter/spring misses and a Valladolid concentration. (3) Grouped calendar reliance may limit robustness if demand patterns change, but it does not establish why performance shifted. (4) The official 2022–2023 P90 defines early training labels retrospectively. (5) Environmental station representativeness and publication latency are unverified, although the selected model excludes them. (6) The assumed visit-data availability at midnight may conflict with WP2's proposed 00:30 D−1 batch. (7) The outcome is high attendance, not confirmed overcrowding or a patient outcome. (8) Cost weights and alert-capacity limits are illustrative. (9) **Environmental data latency and missing external sources (WP2 feedback).** Air-quality data can arrive up to 10 days late, while the alert targets the next day, so `no2_lag2` and `pm10_lag2` would usually be unavailable at scoring time; this is a further reason the frozen model is history-only. A future environmental model should use an air-quality **forecast** (for example, Copernicus CAMS) or the **last available value with a staleness flag**, so it always has an input. WP2 also did not propose new value-adding sources such as **weather forecasts** (AEMET OpenData: temperature, heat and cold waves), **public and school holidays**, and **influenza/respiratory surveillance** (Castilla y León sentinel network). These were not integrated in WP3 because they would require redesigning the WP2 ingestion pipeline and retraining; they are planned for the next development cycle (Section 12.2). The bootstrap omits long-range regime changes, cross-quarter episodes, model-selection uncertainty, data-quality failures, response feedback and changes in future years. Test findings must guide a **new** development cycle, not a retrospective change to the frozen decision.

## 12. Final Recommendation and Improvement Roadmap

### 12.1. Evidence-based decision

**Recommendation: IMPROVE.** WP1 proposed a human-supervised pilot as the next step from its baseline evidence. WP3 adds an independent 2025 model evaluation: it shows higher recall than the Monday and lag-2 rules and a lower weighted-error score than all three WP1 baselines **under the frozen hypothetical 4:1 cost rule**, but also exposes **718 missed high-demand hospital-days**, pronounced temporal and hospital instability, unknown operational data timing, and unvalidated business costs. A prospective shadow evaluation should therefore precede a supervised pilot; autonomous resource activation is not justified. Notebook 11 classifies generalization across time and hospital-level reliability as **not ready for autonomous use**; predictive performance, data timing, costs, scalability, oversight and governance still **need validation**. Explainability is **ready for analysis**, not proof of deployment readiness.

**Table 10. Deployment-readiness assessment from notebook 11.**

| Readiness dimension | Notebook 11 status | Decisive evidence or gap |
|---|---|---|
| Predictive performance | Needs validation | 40.7% test recall and 718 missed days; Sacyl has not set minimum acceptable performance. |
| Generalization across time | Not ready for autonomous use | 73.3% 2024 H2 selection recall versus 40.7% full-year 2025 recall. |
| Hospital-level reliability | Not ready for autonomous use | H.C.U. Valladolid missed 126 of 153 positive days. |
| Data availability and latency | Needs validation | Midnight t−1 issuance and t−2 visit availability have not been certified. |
| Explainability | Ready for analysis | Global and six local retrospective explanations exist; manager comprehension is untested. |
| Operational costs | Needs validation | FN:FP ratios and 35% alert cap are hypothetical. |
| Scalability | Needs validation | WP2 batch design exists, without a production end-to-end benchmark. |
| Human oversight | Needs validation | Human review is specified but no operational pilot has tested it. |
| Monitoring and governance | Needs validation | Quality, access, retention, incident and alert-audit controls are proposed. |

### 12.2. Improvement roadmap and decision gates

**Concrete next cycle:**

1. **Certify the timeline and labels.** Verify source delivery, t−2 visit completeness, 00:00 feature availability, hospital mapping, and alert delivery; agree what P90 attendance means operationally.
2. **Investigate failure patterns.** Study January, April, September, and H.C.U. Valladolid with local teams, checking source quality and case context without inferring causes from aggregates.
3. **Develop and validate new candidates.** Prioritise sources available before the alert time: AEMET weather forecasts, public and school holidays, influenza/respiratory surveillance, and air-quality forecasts or last-available values with a staleness flag (Section 11.2, item 9). These plausibly relate to the winter and spring misses in Section 7.4. Also consider local events, staffing/capacity, a cost-weighted loss (Section 5.1), and alternative temporal or hospital-specific approaches. Specify new forward validation and a fresh holdout **before** using them for model selection; do not retune on the frozen 2025 test.
4. **Define the decision economics with Sacyl.** Specify alert capacity, response protocols, false-alert burden, and missed-day consequences; replace hypothetical cost ratios only after agreement and measurement.
5. **Run prospective shadow mode.** Produce alerts without changing resources, logging timestamps, missingness, prediction drift, hospital/month recall, false alerts, calibration and human review.
6. **Consider a supervised pilot.** Predeclare minimum overall and hospital-level recall, precision/alert burden, timeliness, service availability, override procedures, and stop conditions; keep a responsible human decision owner.

Move from **IMPROVE to DEPLOY** only when the timeline is certified and prospective, supervised evidence meets Sacyl's predefined reliability, capacity, governance and service criteria. Choose **STOP** if repeat forward evaluations fail those criteria, necessary data cannot arrive before the deadline, or alerts cannot support a useful action at an acceptable burden. Neither decision follows from the retrospective weighted-score comparison alone.

### 12.3. Requirement and evidence traceability

**WP3 task evidence map.** The following table maps each of the eight WP3 tasks to its CRISP-DM phase and to the sections and notebooks that answer it.

**Table 11. WP3 tasks and their CRISP-DM evidence.**

| WP3 task | CRISP-DM phase | Evidence in this report and repository |
|---|---|---|
| 1. Features and target | Data understanding / preparation | Sections 3–4; notebook 07; feature configurations, P90 label, leakage controls |
| 2. Technique | Modeling | Section 5.1; supervised binary classification and three model families |
| 3. Candidate models | Modeling | Sections 5–6; notebook 08; six pipelines compared on 2024 H2 |
| 4. Evaluation | Evaluation | Section 7; notebook 09; 2025 test versus the three WP1 baselines |
| 5. Business translation | Evaluation | Sections 2.3, 7.2 and 9; notebook 11; FP/FN costs, weighted errors, break-even |
| 6. Explainability | Evaluation | Section 8; notebook 10; permutation importance, SHAP and local cases |
| 7. Scalability | Deployment planning | Section 10; WP2 architecture; training, scoring and user scaling |
| 8. Recommendation | Deployment planning | Sections 11–12; uncertainty, limitations, **IMPROVE** and roadmap |

### 12.4. Source documents and reproducibility

The primary source documents are the [WP1 report](../WP1/WP1-Report.pdf) (business objectives, target and original baselines) and [WP2 report](../WP2/WP2-Report.pdf) (proposed batch architecture, security and capacity assumptions). The corresponding executable evidence is in [notebook 04](../../notebooks/01_data_understanding_preparation/04_baseline_analysis.ipynb) and [notebooks 07–11](../../notebooks/02_modeling_evaluation/). Frozen selection, test evaluation, explanations and business scenarios are recorded under [`data/processed/modeling/`](../../data/processed/modeling/); all displayed figures are repository exports. WP3 did not revise the frozen model, 2025 predictions or WP1 comparator definitions for this report.

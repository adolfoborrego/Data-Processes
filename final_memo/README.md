# Executive Memo evidence package

This folder organizes **verified** project results for a main Executive Memo limited to **20 pages**, excluding annexes, supporting code and references. The main memo itself is not created here. Keep the two-page Executive Summary grounded in [executive_summary_facts.md](executive_summary_facts.md), use compact exhibits in the body, and put full tables, diagnostics, architecture and interface captures in the annexes. Source notebooks, models, predictions and original reports remain unchanged.

| Annex | Purpose | Document |
|---|---|---|
| A | Extended Exploratory Data Analysis | [Annex A](annexes/annex_a_extended_eda.md) |
| B | Data Dictionary and Data Model | [Annex B](annexes/annex_b_data_dictionary_model.md) |
| C | Technical Architecture and Data Engineering | [Annex C](annexes/annex_c_architecture_engineering.md) |
| D | Feature Engineering and Model Development | [Annex D](annexes/annex_d_features_model_development.md) |
| E | Extended Evaluation and Uncertainty | [Annex E](annexes/annex_e_evaluation_uncertainty.md) |
| F | Model Explainability | [Annex F](annexes/annex_f_explainability.md) |
| G | Cost Assumptions and Sensitivity Analysis | [Annex G](annexes/annex_g_cost_sensitivity.md) |
| H | Supporting Code and Reproducibility | [Annex H](annexes/annex_h_supporting_code.md) |
| I | Extended Prototype Documentation | [Annex I](annexes/annex_i_prototype.md) |
| References | Existing project reports and dataset provenance | [References](references.md) |

The [manifest](final_memo_manifest.md) recommends placement for **every** file in this package. The [consistency check](final_consistency_check.md) reconciles WP1–WP4 claims; [verification_report.md](verification_report.md) contains the original numerical audit. [memo_results.md](memo_results.md), [data_science_results.md](data_science_results.md) and [exploitation_summary.md](exploitation_summary.md) are chapter-specific drafting aids. All local links and commands in this package are relative to the repository; no credentials or patient-level rows are reproduced.

## Recommended main-memo budget

Reserve **2 pages** for the Executive Summary. A practical allocation for the remaining **up to 18 pages** is: business context/decision (2), data and quality (3), model and validation (4), independent evaluation and uncertainty (4), business interpretation (2), exploitation and recommendation (3). Treat this as an editorial budget, not an observed project result. Use [the compact EDA figure](figures/eda_executive_summary.png), [chronology](figures/chronological_validation.png), [2025 confusion matrix](figures/confusion_matrix_2025.png) and one compact baseline/cost exhibit; refer readers to Annexes A–I for full evidence. Avoid repeating a large table and its figure in the body.

## Reproducibility boundary

The read-only builders in [scripts](scripts/) regenerate `final_memo/` from saved artefacts. Original notebooks 00–11 write to `data/processed/`; [Annex H](annexes/annex_h_supporting_code.md) documents their order and requires an **isolated copy** for re-execution. The WP4 [prototype runbook](prototype_readme.md) starts a **local retrospective** Streamlit app. It is not a production deployment. Keep the selected model and 0.55 threshold frozen with respect to the independent 2025 test.

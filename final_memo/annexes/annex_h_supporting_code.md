# Annex H — Supporting Code and Reproducibility

## Scope and dependencies

The audit and memo builders read the repository's existing raw/processed data and write only under `final_memo/`. Their execution does **not** refit or retune the frozen model on 2025. The original notebooks **do** write to `data/processed/` and `figures/`; run them only in an **isolated copy** of the whole repository, never in the evidence checkout for the Executive Memo. The root [requirements.txt](../../requirements.txt) pins the notebook/scientific stack (Python environment used here: 3.12); the local WP4 app additionally uses [prototype requirements](../prototype/requirements.txt). No secret, credential, patient-level content or connection string is included in this annex.

All repository artefact links in this annex are relative to `final_memo/annexes/`. Notebook 00–06 determine the project root from their notebook directory or repository root. Notebooks 07–11 explicitly expect the working directory `notebooks/02_modeling_evaluation/`. Do not launch those five from an unrelated directory. CSVs in `data/processed/` are generally semicolon-separated UTF-8 with BOM; the memo tables in `final_memo/tables/` use comma-separated CSV. Sources: notebook path setup cells and [verification report](../verification_report.md).

## Original notebook execution order, inputs and outputs

| Order | Notebook | Main inputs | Main outputs/evidence |
|---:|---|---|---|
| 00 | [Data subsetting](../../notebooks/01_data_understanding_preparation/00_data_subsetting.ipynb) | `data/raw/calidad_aire_1997_2025.csv` | `data/processed/calidad_aire_2022_2025.csv` |
| 01 | [Data understanding](../../notebooks/01_data_understanding_preparation/01_data_understanding.ipynb) | Raw ED CSVs, air subset | Descriptive checks in notebook |
| 02 | [Data preparation](../../notebooks/01_data_understanding_preparation/02_data_preparation.ipynb) | Raw ED CSVs, air subset | `data/processed/hospital_daily_2022_2025.csv`, `air_quality_prepared_2022_2025.csv` |
| 03 | [EDA](../../notebooks/01_data_understanding_preparation/03_exploratory_data_analysis.ipynb) | Hospital-day, prepared air | `data/processed/eda/`, `figures/01_data_understanding_preparation/` |
| 04 | [Baseline analysis](../../notebooks/01_data_understanding_preparation/04_baseline_analysis.ipynb) | Hospital-day | `data/processed/baseline/` including fixed P90, baseline predictions/results |
| 05 | [Environmental integration](../../notebooks/01_data_understanding_preparation/05_environmental_integration.ipynb) | Hospital-day, prepared air, raw facility registry | `data/processed/integration/` including provisional mappings and integrated hospital-day CSV |
| 06 | [Environmental analysis](../../notebooks/01_data_understanding_preparation/06_environmental_analysis.ipynb) | Integrated hospital-day | `data/processed/environmental_analysis/`, original environmental figures |
| 07 | [Feature engineering](../../notebooks/02_modeling_evaluation/07_feature_engineering.ipynb) | Integrated hospital-day, baseline fixed P90 | `data/processed/modeling/{history,environmental}_{train,validation,test}.csv`, feature metadata and thresholds |
| 08 | [Model training](../../notebooks/02_modeling_evaluation/08_model_training.ipynb) | Six feature CSVs, feature metadata, baseline results | Saved `.joblib` pipelines, 2024 H1 tuning, 2024 H2 threshold search/selection, `selected_model.json` |
| 09 | [Model evaluation](../../notebooks/02_modeling_evaluation/09_model_evaluation.ipynb) | Frozen model, History test, baseline decisions | `data/processed/modeling/evaluation/` predictions, test metrics, segment errors and original block-bootstrap intervals |
| 10 | [Explainability](../../notebooks/02_modeling_evaluation/10_model_explainability.ipynb) | Frozen model, test features, saved test predictions | `data/processed/modeling/explainability/` PFI, SHAP, cases and metadata |
| 11 | [Business evaluation](../../notebooks/02_modeling_evaluation/11_business_evaluation.ipynb) | Selection, evaluation and explanation artefacts | `data/processed/modeling/business/` cost sensitivity, break-even and readiness |

The exact output names for each notebook are defined in its export cells. Notebook execution is **not needed** to regenerate this Executive Memo package because the verified outputs already exist. Re-executing notebooks 08–11 is model development/evaluation work and would overwrite frozen evidence in that copy; it must not be used to revise the original 2025 decision.

## Safe memo-build commands from the repository root

Run the following in PowerShell with the checked-in source artefacts present. They write `final_memo/` only. If creating a new environment, install the root requirements first; the WP4 app needs its separate requirements file.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe final_memo\scripts\verify_artifacts.py
.venv\Scripts\python.exe final_memo\scripts\build_eda.py
.venv\Scripts\python.exe final_memo\scripts\build_engineering_tables.py
.venv\Scripts\python.exe final_memo\scripts\build_architecture.py
.venv\Scripts\python.exe final_memo\scripts\build_data_science_chapter.py
.venv\Scripts\python.exe final_memo\scripts\build_operational_workflow.py
.venv\Scripts\python.exe final_memo\scripts\build_manifest.py
.venv\Scripts\python.exe -m pip install -r final_memo\prototype\requirements.txt
.venv\Scripts\python.exe -m streamlit run final_memo\prototype\app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

If `.venv` already exists, omit the first line. The audit's [audit_checks.json](audit_checks.json) and Chapter 3's [chapter3_audit.json](chapter3_audit.json) record machine-readable assertions. [dataset_summary.csv](../tables/dataset_summary.csv), [data_sources_summary.csv](../tables/data_sources_summary.csv), [candidate_models_full.csv](candidate_models_full.csv) and [baseline_comparison_full.csv](baseline_comparison_full.csv) provide direct count/metric evidence. The WP4 app reads saved predictions and does **not** call `predict_proba` on new hospital days.

## Isolated notebook re-execution, if separately required

Make a complete local copy of the repository **including `data/raw/`** at a separate path under your control; do not copy credentials or patient-level extracts into this memo package. The commands below assume PowerShell is open at the **root of that isolated copy**, its `.venv` is installed from `requirements.txt`, and its `tmp/executed_notebooks/` is available. These commands are for an independent reproduction exercise, not the current audit. They execute 00–11 in order and save executed notebook copies under `tmp/`; the notebooks also regenerate data/figures **within that isolated copy**.

```powershell
New-Item -ItemType Directory -Force tmp\executed_notebooks | Out-Null
Push-Location notebooks\01_data_understanding_preparation
foreach ($name in @('00_data_subsetting','01_data_understanding','02_data_preparation','03_exploratory_data_analysis','04_baseline_analysis','05_environmental_integration','06_environmental_analysis')) {
    ..\..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute "$name.ipynb" --output "$name.executed.ipynb" --output-dir ..\..\tmp\executed_notebooks --ExecutePreprocessor.timeout=3600
}
Pop-Location
Push-Location notebooks\02_modeling_evaluation
foreach ($name in @('07_feature_engineering','08_model_training','09_model_evaluation','10_model_explainability','11_business_evaluation')) {
    ..\..\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute "$name.ipynb" --output "$name.executed.ipynb" --output-dir ..\..\tmp\executed_notebooks --ExecutePreprocessor.timeout=3600
}
Pop-Location
```

The `notebooks/02_modeling_evaluation/` working-directory requirement is especially important: notebook 11 asserts it. New predictions or selected thresholds from a reproduction run are separate experimental outputs and must not silently replace the audited original files. The raw ED source has no stable visit ID, so exact event-level deduplication remains unverified. Network access, a production database and external services are not necessary for the saved retrospective analysis.

# WP4 retrospective prototype — local runbook

## Purpose and evidence

This is a **retrospective demonstration**, not a live production system. It reads the 5,110 original 2025 prediction rows for 14 hospitals from `data/processed/modeling/evaluation/test_predictions.csv`. It uses the frozen `>= 0.55` alert decision, the historical hospital-day CSV for pre-cutoff attendance, the saved five local SHAP cases, and the audited result tables in `final_memo/`. It does **not** retrain, rescore, retune, contact a hospital system, send a notification or create a real operational decision.

## Run locally

From the repository root in PowerShell, with Python 3.12 and the existing `.venv`:

```powershell
.venv\Scripts\python.exe -m pip install -r final_memo\prototype\requirements.txt
.venv\Scripts\python.exe -m streamlit run final_memo\prototype\app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Open `http://127.0.0.1:8501`. Binding to `127.0.0.1` keeps the demonstration local. If port 8501 is in use, replace it in the command and URL. The prototype was executed with Streamlit 1.68.0; all four views passed Streamlit's app test runner and were reviewed in a local browser. Source files are resolved relative to the repository, so the command must run from this checkout with `data/processed/` and the generated `final_memo/tables/` present.

To recreate the audited tables used by Monitoring before running the app:

```powershell
.venv\Scripts\python.exe final_memo\scripts\build_data_science_chapter.py
```

To recreate the workflow figure:

```powershell
.venv\Scripts\python.exe final_memo\scripts\build_operational_workflow.py
```

## Views and safeguards

- **Network Overview:** select a 2025 date, optionally filter hospitals and alert state, and inspect all saved probabilities in descending risk order. Missing rows are explicitly labelled “Prediction unavailable.” A below-threshold result is labelled as residual risk, not no risk.
- **Hospital Detail:** inspect one hospital/date, score and threshold, 28 days of hospital attendance ending at **t−2**, and original local SHAP contributions only for saved cases. The default example is H. Santiago Apóstol on 25 August 2025, score 68.2%. No actual outcome is displayed in this view.
- **Operational Review:** mark three review tasks, choose one of the proposed response options, and enter demo comments. Entries live only in `st.session_state` and disappear when the session ends. The default is “No decision recorded”; no staffing availability or ED leadership response is assumed. Do not enter patient information.
- **Model Monitoring:** view retrospective 2025 outcomes, baseline comparison, monthly/hospital recall and the original block-bootstrap recall interval. It explicitly shows the 2024-to-2025 generalisation gap and **IMPROVE before deployment**.

The model predicts attendance above a hospital-specific historical P90, which is **not the same as clinical overcrowding**. The app is for supervised review and cannot allocate staff or resources. It has no authentication or persistent hospital decision log and must not be used for operational deployment.

## Captures

Browser captures are in `final_memo/figures/network_overview.png`, `hospital_detail.png`, `operational_review.png`, and `model_monitoring.png`. They are rendered from the local application with the saved 25 August 2025 example; they are not mockups. The architecture/workflow figure is `operational_workflow.png` and `.svg`.

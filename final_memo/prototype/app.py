"""Retrospective WP4 demonstration using saved, frozen 2025 predictions."""

from __future__ import annotations

from datetime import date, timedelta
from html import escape
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "data/processed/modeling"
MEMO = ROOT / "final_memo"
THRESHOLD = 0.55
NAVY, MID, LIGHT, GREY, GREEN, RED = (
    "#254B70", "#3975A9", "#A9C6DF", "#667085", "#2E7D5B", "#B85450"
)

st.set_page_config(page_title="ED Demand | Retrospective Demo", page_icon="🏥", layout="wide")
st.markdown(
    """<style>
    .stApp {background:#fff; color:#254B70}
    h1,h2,h3 {color:#254B70}
    [data-testid="stMetricValue"] {color:#254B70}
    .banner {background:#EDF4F9;border-left:5px solid #3975A9;padding:12px 16px;
      margin:2px 0 16px;border-radius:4px;color:#254B70}
    .alert {background:#FCEFED;border-left:5px solid #B85450;padding:12px 16px;
      border-radius:4px;color:#672C29}
    .quiet {background:#F0F5F2;border-left:5px solid #2E7D5B;padding:12px 16px;
      border-radius:4px;color:#245C43}
    .caption {color:#667085;font-size:.88rem}
    .metricstrip {display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:16px;margin:18px 0 24px}
    .metricstrip .metriclabel {color:#667085;font-size:.86rem;line-height:1.3}
    .metricstrip .metricvalue {color:#254B70;font-size:1.65rem;line-height:1.3;margin-top:8px}
    </style>""",
    unsafe_allow_html=True,
)


@st.cache_data
def load_data():
    prediction = pd.read_csv(MODEL / "evaluation/test_predictions.csv", sep=";", parse_dates=["date"])
    daily = pd.read_csv(ROOT / "data/processed/hospital_daily_2022_2025.csv", sep=";", parse_dates=["date"],
                        usecols=["Hospital", "date", "daily_visits"])
    cases = pd.read_csv(MODEL / "explainability/individual_cases.csv", sep=";", parse_dates=["date"])
    contrib = pd.read_csv(MODEL / "explainability/individual_case_contributions.csv", sep=";")
    baselines = pd.read_csv(MEMO / "annexes/baseline_comparison_full.csv")
    monthly = pd.read_csv(MEMO / "tables/monthly_performance.csv")
    hospitals = pd.read_csv(MEMO / "tables/hospital_performance.csv")
    ci = pd.read_csv(MODEL / "evaluation/confidence_intervals.csv", sep=";")
    assert len(prediction) == 5110 and prediction.Hospital.nunique() == 14
    assert prediction.date.min() == pd.Timestamp("2025-01-01")
    assert prediction.date.max() == pd.Timestamp("2025-12-31")
    assert prediction.predicted_alert.eq(prediction.predicted_probability.ge(THRESHOLD).astype(int)).all()
    return prediction, daily, cases, contrib, baselines, monthly, hospitals, ci


prediction, daily, cases, contrib, baselines, monthly, hospitals, ci = load_data()
all_hospitals = sorted(prediction.Hospital.unique())
if "review_records" not in st.session_state:
    st.session_state.review_records = {}


def risk_label(score: float | None) -> str:
    if score is None or pd.isna(score):
        return "Prediction unavailable"
    return "Alert · human review" if score >= THRESHOLD else "Below alert threshold · risk remains"


def metric_strip(items: list[tuple[str, str]]) -> None:
    cards = "".join(f'<div><div class="metriclabel">{escape(label)}</div>'
                    f'<div class="metricvalue">{escape(value)}</div></div>' for label, value in items)
    st.markdown(f'<div class="metricstrip">{cards}</div>', unsafe_allow_html=True)


def date_picker(key: str) -> date:
    return st.date_input("Target date", value=date(2025, 8, 25),
                         min_value=date(2025, 1, 1), max_value=date(2025, 12, 31), key=key)


def selection(hospital_key: str, day_key: str):
    hospital = st.selectbox("Hospital", all_hospitals,
                            index=all_hospitals.index("H. Santiago Apóstol"), key=hospital_key)
    target = date_picker(day_key)
    row = prediction.loc[(prediction.Hospital == hospital) & (prediction.date.dt.date == target)]
    return hospital, target, row.iloc[0] if len(row) == 1 else None


st.sidebar.title("ED Demand")
st.sidebar.caption("Hospital operations decision support")
view = st.sidebar.radio("View", ["Network Overview", "Hospital Detail", "Operational Review", "Model Monitoring"])
if st.session_state.get("_rendered_view") != view:
    st.session_state._rendered_view = view
    st.rerun()
st.sidebar.markdown("---")
st.sidebar.caption("RETROSPECTIVE DEMONSTRATION · 2025 saved predictions")
st.sidebar.caption("Model: History Random Forest · alert threshold ≥ 0.55")
st.sidebar.caption("Recommendation: IMPROVE before deployment")

st.title(view)
st.markdown(
    '<div class="banner"><strong>Retrospective demonstration.</strong> Saved 2025 predictions only; '
    'no live feed, availability data, notifications or autonomous resource allocation. '
    'A manager reviews any suggested action.</div>', unsafe_allow_html=True,
)

container_key = view.replace(" ", "_")
page_placeholder = st.empty()
page_placeholder.empty()
with page_placeholder.container(key=container_key):
    if view == "Network Overview":
        target = date_picker("network_date")
        day = prediction.loc[prediction.date.dt.date == target].copy()
        c1, c2 = st.columns(2)
        with c1:
            selected_hospitals = st.multiselect("Filter hospitals (optional)", all_hospitals)
        with c2:
            status_filter = st.selectbox("Filter alert status", ["All", "Alert", "Below threshold", "Prediction unavailable"])
        all_day = pd.DataFrame({"Hospital": all_hospitals}).merge(day[["Hospital", "predicted_probability", "predicted_alert"]],
                                                                  on="Hospital", how="left")
        all_day["Status"] = all_day.predicted_probability.map(risk_label)
        filtered = all_day.loc[all_day.Hospital.isin(selected_hospitals)] if selected_hospitals else all_day.copy()
        if status_filter == "Alert":
            filtered = filtered.loc[filtered.predicted_alert.eq(1)]
        elif status_filter == "Below threshold":
            filtered = filtered.loc[filtered.predicted_alert.eq(0)]
        elif status_filter == "Prediction unavailable":
            filtered = filtered.loc[filtered.predicted_probability.isna()]
        filtered = filtered.sort_values("predicted_probability", ascending=False, na_position="last")
        metric_strip([("Hospitals with prediction", str(int(all_day.predicted_probability.notna().sum()))),
                      ("Alerts for review", str(int(all_day.predicted_alert.eq(1).sum()))),
                      ("Prediction unavailable", str(int(all_day.predicted_probability.isna().sum()))),
                      ("Alert threshold", "55.0%"), ("Mode", "Retrospective")])
        display = filtered.rename(columns={"Status": "Alert status"}).copy()
        display["Predicted probability (%)"] = 100 * display.predicted_probability
        st.dataframe(display[["Hospital", "Predicted probability (%)", "Alert status"]], hide_index=True,
                     width="stretch", height=560, column_config={"Predicted probability (%)": st.column_config.ProgressColumn(
                         "Predicted probability (%)", format="%.1f", min_value=0, max_value=100)})
        st.caption("Sorted by predicted probability. An absence of alert does not mean zero risk. Actual outcomes are shown only in Model Monitoring.")
        st.caption("Source: data/processed/modeling/evaluation/test_predictions.csv")
    
    elif view == "Hospital Detail":
        hospital, target, row = selection("detail_hospital", "detail_date")
        if row is None:
            st.warning("Prediction unavailable for this hospital and target date.")
        else:
            score = float(row.predicted_probability)
            metric_strip([("Estimated probability", f"{score:.1%}"),
                          ("Frozen threshold", "55.0%"),
                          ("Target date", target.strftime("%d %b %Y")),
                          ("Latest attendance", (target - timedelta(days=2)).strftime("%d %b %Y")),
                          ("Local explanation", "Available" if not cases.loc[(cases.Hospital == hospital) &
                                                                                (cases.date.dt.date == target)].empty else "Unavailable")])
            box = "alert" if score >= THRESHOLD else "quiet"
            st.markdown(f'<div class="{box}"><strong>{risk_label(score)}</strong><br>'
                        'Use this score to guide a human review, not as an automatic staffing decision.</div>',
                        unsafe_allow_html=True)
        st.subheader("Attendance history available before the cutoff")
        cutoff = target - timedelta(days=2)
        history = daily.loc[(daily.Hospital == hospital) & (daily.date.dt.date <= cutoff) &
                            (daily.date.dt.date >= cutoff - timedelta(days=27))].sort_values("date")
        st.caption(f"Latest permitted attendance date: {cutoff:%d %b %Y} (t−2). The chart never includes attendance on or after t−1.")
        if history.empty:
            st.info("Pre-cutoff attendance history unavailable.")
        else:
            st.line_chart(history.set_index("date")["daily_visits"], height=230, color=MID)
            st.caption(f"{len(history)} historical days displayed. Source: data/processed/hospital_daily_2022_2025.csv")
        st.subheader("Local explanation")
        case = cases.loc[(cases.Hospital == hospital) & (cases.date.dt.date == target)]
        if row is None or case.empty:
            st.info("Local explanation unavailable for this saved prediction. No SHAP values have been generated here.")
        else:
            case_id = str(case.iloc[0].case_id)
            detail = contrib.loc[contrib.case_id == case_id].sort_values("rank_by_absolute_effect").head(6).copy()
            factor_names = {"weekday_calendar": "Day-of-week pattern", "month": "Monthly pattern",
                            "day_of_week_cos": "Start-of-week timing", "annual_sin": "Annual cycle",
                            "visits_rolling_7": "Recent 7-day average demand", "day_of_year": "Day of year",
                            "is_weekend": "Weekend timing", "hospital_identity": "Hospital characteristics"}
            detail["Factor"] = detail.feature_group.map(lambda x: factor_names.get(x, x.replace("_", " ")))
            detail["Contribution (percentage points)"] = (detail.probability_contribution * 100).round(2)
            st.dataframe(detail[["Factor", "input_value", "Contribution (percentage points)"]]
                         .rename(columns={"input_value": "Input value"}),
                         hide_index=True, width="stretch")
            st.caption("Saved probability-space SHAP values for this selected example only. Calendar terms can overlap; contributions are not causal effects. Source: explainability/individual_cases.csv and individual_case_contributions.csv")
        st.warning("High demand means attendance above this hospital's frozen historical P90. It does not by itself establish clinical overcrowding.")
    
    elif view == "Operational Review":
        hospital, target, row = selection("review_hospital", "review_date")
        key = f"{hospital}|{target.isoformat()}"
        if row is None:
            st.warning("Prediction unavailable. No score-based review can be shown for this selection.")
        else:
            metric_strip([("Saved probability", f"{float(row.predicted_probability):.1%}"),
                          ("Alert threshold", "55.0%"), ("Target date", target.strftime("%d %b %Y")),
                          ("Review status", "Demo only"), ("Decision", "Not recorded" if key not in st.session_state.review_records else "Demo recorded")])
            st.caption(risk_label(float(row.predicted_probability)) + " · threshold 55%")
        record = st.session_state.review_records.get(key, {})
        st.info("Demo notes are stored only in this browser session. They are not real hospital decisions or persisted operational records.")
        with st.form("review_form"):
            staffing = st.checkbox("Review staffing availability", value=record.get("staffing", False))
            standby = st.checkbox("Assess standby capacity", value=record.get("standby", False))
            leadership = st.checkbox("Coordinate with ED leadership", value=record.get("leadership", False))
            options = ["No decision recorded", "Maintain normal operations", "Prepare contingency resources",
                       "Request additional assessment"]
            decision = st.selectbox("Manager's demo decision", options,
                                    index=options.index(record.get("decision", options[0])))
            comments = st.text_area("Demo comments — no patient information", value=record.get("comments", ""))
            save = st.form_submit_button("Save demo review in this session", type="primary")
        if save:
            st.session_state.review_records[key] = dict(staffing=staffing, standby=standby,
                                                        leadership=leadership, decision=decision, comments=comments)
            st.success("Demo review saved in this session only.")
        current = st.session_state.review_records.get(key)
        st.caption("Review status: " + ("Demo review recorded" if current else "Not reviewed in this session"))
        st.caption("Checks record that a review task was marked complete. They do not describe actual staff or standby availability.")
    
    else:
        st.markdown("### Retrospective model evaluation · independent 2025 test")
        st.warning("IMPROVE before deployment. Validation recall was 73.29% in 2024 H2; 2025 test recall fell to 40.71%. Human oversight and prospective validation are required.")
        selected = baselines.iloc[0]
        metric_strip([("Recall", f"{selected.recall:.2%}"), ("Precision", f"{selected.precision:.2%}"),
                      ("Alert rate", f"{selected.alert_rate:.2%}"),
                      ("Missed high-demand days", str(int(selected.FN))),
                      ("False alerts", str(int(selected.FP)))])
        recall_ci = ci.loc[ci.metric == "recall"].iloc[0]
        st.caption(f"Recall 95% block-bootstrap interval: {recall_ci.lower_95:.2%}–{recall_ci.upper_95:.2%}; 1,000 replicates, 14-day date blocks.")
        st.subheader("Comparison with saved baselines")
        baseline_display = baselines[["strategy", "recall", "precision", "alert_rate", "FN", "FP", "weighted_error_4to1"]].copy()
        baseline_display["strategy"] = baseline_display.strategy.replace({"history__random_forest": "Random Forest"})
        for col in ["recall", "precision", "alert_rate"]:
            baseline_display[col] = baseline_display[col].map(lambda x: f"{x:.2%}")
        st.dataframe(baseline_display.rename(columns={"strategy":"Strategy", "recall":"Recall", "precision":"Precision",
                                                           "alert_rate":"Alert rate", "weighted_error_4to1":"Weighted error (4:1)"}),
                     hide_index=True, width="stretch")
        st.caption("Weighted error is hypothetical units (4 × missed high-demand days + false alerts), not euros.")
        left, right = st.columns(2)
        with left:
            st.subheader("Recall by hospital")
            chart = alt.Chart(hospitals).mark_bar(color=MID).encode(
                x=alt.X("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("segment:N", title=None, sort=alt.SortField(field="recall", order="descending"),
                        axis=alt.Axis(labelLimit=210)),
                tooltip=[alt.Tooltip("segment:N", title="Hospital"),
                         alt.Tooltip("recall:Q", format=".1%"), alt.Tooltip("positives:Q", title="High-demand days")],
            ).properties(height=440)
            st.altair_chart(chart, width="stretch")
            st.caption("Full counts and positive support: final_memo/tables/hospital_performance.csv")
        with right:
            st.subheader("Recall by month")
            month = monthly[["segment", "recall", "positives"]].copy()
            month["month"] = pd.to_datetime(month.segment, format="%m").dt.strftime("%b")
            chart = alt.Chart(month).mark_bar(color=MID).encode(
                x=alt.X("month:N", title="2025 month", sort=["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                                        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]),
                y=alt.Y("recall:Q", title="Recall", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                tooltip=[alt.Tooltip("month:N", title="Month"),
                         alt.Tooltip("recall:Q", format=".1%"), alt.Tooltip("positives:Q", title="High-demand days")],
            ).properties(height=270)
            st.altair_chart(chart, width="stretch")
            st.caption("Full counts and positive support: final_memo/tables/monthly_performance.csv")
        st.caption("All outcomes and error counts on this page are retrospective. Sources: test_predictions.csv, baseline/test_predictions.csv and evaluation/confidence_intervals.csv.")
    # Keep the page delta path long enough to clear elements from a previously selected view.
    for _ in range(12):
        st.empty()

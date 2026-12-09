"""Build Chapter 3 tables and figures from frozen, saved WP3 artefacts.

Run: .venv/Scripts/python.exe final_memo/scripts/build_data_science_chapter.py
This script never fits a model, changes a threshold, or resamples bootstrap draws.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "final_memo"
FIG, TAB, ANN = (OUT / x for x in ("figures", "tables", "annexes"))
M = ROOT / "data/processed/modeling"
NAVY, MID, LIGHT, GREY, GREEN, RED = "#254B70", "#3975A9", "#A9C6DF", "#667085", "#2E7D5B", "#B85450"
ORDER = ["history__random_forest", "Always Alert", "Monday Alert", "Historical Demand (Lag 2)"]
LABEL = {ORDER[0]: "Random Forest", ORDER[1]: "Always Alert", ORDER[2]: "Monday Alert", ORDER[3]: "Historical Demand (Lag-2)"}


def read(path: Path, dates=False):
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", parse_dates=["date"] if dates else None)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def clean(ax, axis="x"):
    ax.set_facecolor("white")
    for side in ["top", "right", "left" if axis == "x" else "top"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#D0D5DD")
    ax.tick_params(axis="both", length=0, labelcolor=GREY, labelsize=9)
    ax.grid(axis=axis, color="#E9EEF2", linewidth=.8)
    ax.set_axisbelow(True)


def metrics(y, decision):
    a, b = np.asarray(y, dtype=int), np.asarray(decision, dtype=int)
    tp, tn = int(((a == 1) & (b == 1)).sum()), int(((a == 0) & (b == 0)).sum())
    fp, fn = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    n, pos = len(a), tp + fn
    return dict(observations=n, positives=pos, TP=tp, TN=tn, FP=fp, FN=fn,
                recall=tp/pos if pos else np.nan, precision=tp/(tp+fp) if tp+fp else np.nan,
                false_alarm_rate=fp/(tn+fp) if tn+fp else np.nan,
                alert_rate=(tp+fp)/n if n else np.nan, weighted_error_4to1=4*fn+fp,
                recall_defined=bool(pos))


def candidate_tables():
    tuning = read(M / "training/hyperparameter_search.csv")
    selected = read(M / "training/validation_results.csv")
    frozen = json.loads((M / "training/selected_model.json").read_text(encoding="utf-8"))
    assert frozen["hyperparameter_tuning_window"] == {"start": "2024-01-01", "end": "2024-06-30"}
    assert frozen["selection_window"] == {"start": "2024-07-01", "end": "2024-12-31"}
    assert len(tuning) == 12 and len(selected) == 6
    assert tuning.tuning_observations.eq(2548).all() and tuning.tuning_positives.eq(374).all()
    assert selected.observations.eq(2576).all() and (selected.TP+selected.FN).eq(468).all()
    assert (selected.TN+selected.FP).eq(2108).all()
    assert selected.alert_rate.le(.35).all()
    assert selected.iloc[0].model_id == frozen["model_id"] == "history__random_forest"
    full = []
    for _, row in tuning.iterrows():
        match = selected.loc[selected.configuration.eq(row.configuration) & selected.algorithm.eq(row.algorithm)].iloc[0]
        chosen = json.loads(row.parameters) == json.loads(match.hyperparameters)
        full.append(dict(feature_configuration=row.configuration, algorithm=row.algorithm,
                         option_index=int(row.option_index), hyperparameters=row.parameters,
                         tuning_period="2024-01-01/2024-06-30", tuning_n=int(row.tuning_observations),
                         tuning_positives=int(row.tuning_positives), tuning_pr_auc=float(row.tuning_pr_auc),
                         selected_hyperparameters=chosen,
                         selection_period="2024-07-01/2024-12-31" if chosen else "",
                         selection_n=2576 if chosen else "", selection_positives=468 if chosen else "",
                         selection_pr_auc=float(match.pr_auc) if chosen else "",
                         selection_recall=float(match.recall) if chosen else "",
                         selection_precision=float(match.precision) if chosen else "",
                         selection_alert_rate=float(match.alert_rate) if chosen else "",
                         selection_weighted_error_4to1=int(match.weighted_alert_cost) if chosen else "",
                         decision_threshold=float(match.threshold) if chosen else "",
                         alert_cap_35pct=bool(match.alert_rate <= .35) if chosen else "",
                         selection_TP=int(match.TP) if chosen else "", selection_TN=int(match.TN) if chosen else "",
                         selection_FP=int(match.FP) if chosen else "", selection_FN=int(match.FN) if chosen else "",
                         source_tuning="data/processed/modeling/training/hyperparameter_search.csv",
                         source_selection="data/processed/modeling/training/validation_results.csv" if chosen else ""))
    pd.DataFrame(full).to_csv(ANN / "candidate_models_full.csv", index=False, encoding="utf-8-sig")
    compact = selected.assign(feature_configuration=selected.configuration.str.title(),
                              algorithm_label=selected.algorithm.map({"logistic_regression":"Logistic Regression",
                                                                      "random_forest":"Random Forest",
                                                                      "gradient_boosting":"Gradient Boosting"}),
                              selection_period="2024-07-01/2024-12-31",
                              pr_auc=lambda d:d.pr_auc.round(3), recall_pct=lambda d:(100*d.recall).round(2),
                              precision_pct=lambda d:(100*d.precision).round(2),
                              alert_rate_pct=lambda d:(100*d.alert_rate).round(2),
                              within_35pct_cap=lambda d:d.alert_rate.le(.35))
    compact[["model_id","feature_configuration","algorithm_label","selection_period","pr_auc","recall_pct",
             "precision_pct","alert_rate_pct","weighted_alert_cost","threshold","within_35pct_cap"]].rename(
        columns={"weighted_alert_cost":"weighted_error_4to1","threshold":"decision_threshold"}).to_csv(
        TAB / "candidate_models_compact.csv", index=False, encoding="utf-8-sig")
    return frozen


def timeline(frozen):
    fig, ax = plt.subplots(figsize=(11.2, 2.7)); ax.set_xlim(2021.88, 2026.07); ax.set_ylim(0, 1.65); ax.axis("off")
    spans = [(2022, 2, "Training\n2022–2023", LIGHT), (2024, .5, "Tuning\nJan–Jun 2024", MID),
             (2024.5, .5, "Selection\nJul–Dec 2024", NAVY), (2025, 1, "Independent test\n2025", GREEN)]
    for x, w, label, color in spans:
        ax.add_patch(Rectangle((x, .48), w, .69, facecolor=color, edgecolor="white", linewidth=2))
        ax.text(x+w/2, .82, label, ha="center", va="center", fontsize=9.5 if w >= 1 else 8,
                color=NAVY if color == LIGHT else "white", weight="bold")
    ax.plot([2025, 2025], [.37, 1.32], color=RED, linestyle="--", linewidth=1.6)
    ax.text(2025, 1.39, "Model + threshold frozen at 0.55", ha="center", fontsize=9, color=RED)
    ax.text(2024.25, .26, "2,548 rows", ha="center", fontsize=8, color=GREY)
    ax.text(2024.75, .26, "2,576 rows", ha="center", fontsize=8, color=GREY)
    ax.text(2023, .26, "10,220 rows", ha="center", fontsize=8, color=GREY)
    ax.text(2025.5, .26, "5,110 rows", ha="center", fontsize=8, color=GREY)
    fig.suptitle("Chronological model validation", x=.07, ha="left", color=NAVY, fontsize=14, weight="bold")
    save(fig, "chronological_validation")


def baseline_and_confusion():
    pred = read(M / "evaluation/test_predictions.csv", dates=True).sort_values(["Hospital", "date"]).reset_index(drop=True)
    base = read(ROOT / "data/processed/baseline/test_predictions.csv", dates=True).sort_values(["Hospital", "date"]).reset_index(drop=True)
    assert pred[["Hospital","date"]].equals(base[["Hospital","date"]]) and pred.high_demand.eq(base.high_demand).all()
    assert pred.date.min() == pd.Timestamp("2025-01-01") and pred.date.max() == pd.Timestamp("2025-12-31")
    assert pred.predicted_alert.eq(pred.predicted_probability.ge(.55).astype(int)).all()
    decisions = {ORDER[0]:pred.predicted_alert, ORDER[1]:base.pred_always,
                 ORDER[2]:base.pred_monday, ORDER[3]:base.pred_lag2}
    saved = read(M / "evaluation/baseline_comparison.csv").set_index("strategy")
    rows=[]
    for strategy in ORDER:
        result=metrics(pred.high_demand, decisions[strategy])
        for field in ["TP","TN","FP","FN","recall","precision","false_alarm_rate","alert_rate"]:
            assert np.isclose(result[field], saved.loc[strategy,field])
        assert result["weighted_error_4to1"] == int(saved.loc[strategy,"hypothetical_cost_units"])
        rows.append(dict(strategy=strategy, period="2025-01-01/2025-12-31", **result,
                         alert_cap_35pct=result["alert_rate"] <= .35,
                         source="data/processed/modeling/evaluation/test_predictions.csv; data/processed/baseline/test_predictions.csv"))
    full=pd.DataFrame(rows)
    assert full.loc[0,["TP","FN","FP","TN"]].tolist()==[493,718,509,3390]
    full.to_csv(ANN / "baseline_comparison_full.csv", index=False, encoding="utf-8-sig")
    body=full[["strategy","recall","precision","alert_rate","weighted_error_4to1"]].copy()
    body.strategy=body.strategy.map(LABEL)
    for c in ["recall","precision","alert_rate"]: body[c+"_pct"]=(body[c]*100).round(2)
    body[["strategy","recall_pct","precision_pct","alert_rate_pct","weighted_error_4to1"]].to_csv(
        TAB / "baseline_comparison_compact.csv", index=False, encoding="utf-8-sig")
    # Actual rows: normal, high. Predicted columns: no alert, alert.
    cm=np.array([[3390,509],[718,493]])
    pct=100*cm/cm.sum(axis=1,keepdims=True)
    fig,ax=plt.subplots(figsize=(6.3,4.7))
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("memo",["#F2F6F9",LIGHT,NAVY])
    ax.imshow(pct,cmap=cmap,vmin=0,vmax=100)
    for i in range(2):
        for j in range(2):
            ax.text(j,i,f"{cm[i,j]:,}\n{pct[i,j]:.1f}%",ha="center",va="center",
                    color="white" if pct[i,j]>55 else NAVY,fontsize=11,weight="bold")
    ax.set_xticks([0,1],["No alert","Alert"]);ax.set_yticks([0,1],["Normal day","High-demand day"])
    ax.set_xlabel("Predicted demand alert",color=NAVY);ax.set_ylabel("Actual demand",color=NAVY)
    ax.tick_params(length=0,labelsize=10);ax.set_title("Frozen Random Forest · 2025 test",color=NAVY,weight="bold",pad=16)
    for k in [.5]: ax.axhline(k,color="white",lw=2);ax.axvline(k,color="white",lw=2)
    save(fig,"confusion_matrix_2025")
    return pred,full


def uncertainty():
    ci=read(M / "evaluation/confidence_intervals.csv")
    meta=json.loads((M / "evaluation/evaluation_metadata.json").read_text(encoding="utf-8"))["bootstrap"]
    assert meta["replicates"]==1000 and meta["block_days"]==14 and meta["strata"]=="calendar quarters"
    assert ci.valid_replicates.eq(1000).all()
    recall=ci.set_index("metric").loc["recall"]
    assert np.isclose(recall.estimate,493/1211)
    assert np.isclose(recall.lower_95,.32770697030533874) and np.isclose(recall.upper_95,.5311762518540615)
    fig,ax=plt.subplots(figsize=(7.1,2.4));clean(ax)
    ax.errorbar([100*recall.estimate],[0],xerr=[[100*(recall.estimate-recall.lower_95)],
              [100*(recall.upper_95-recall.estimate)]],fmt="o",color=GREEN,ecolor=NAVY,
              elinewidth=2.2,capsize=5,markersize=9)
    ax.set_xlim(0,100);ax.set_ylim(-.5,.5);ax.set_yticks([]);ax.set_xlabel("Recall (% of high-demand days detected)",color=NAVY)
    ax.set_title("2025 test recall · 95% block-bootstrap interval",loc="left",color=NAVY,weight="bold")
    ax.text(100*recall.estimate,.19,f"{100*recall.estimate:.2f}%  [{100*recall.lower_95:.2f}%, {100*recall.upper_95:.2f}%]",
            ha="center",color=NAVY,fontsize=10)
    save(fig,"recall_confidence_interval")
    subset=ci.loc[ci.metric.isin(["precision","recall","false_alarm_rate","alert_rate","pr_auc","roc_auc"])].copy()
    fig,ax=plt.subplots(figsize=(8,4.3));clean(ax)
    labels={"precision":"Precision","recall":"Recall","false_alarm_rate":"False alarm rate",
            "alert_rate":"Alert rate","pr_auc":"PR-AUC","roc_auc":"ROC-AUC"}
    y=np.arange(len(subset))[::-1]
    ax.errorbar(subset.estimate*100,y,xerr=[(subset.estimate-subset.lower_95)*100,
              (subset.upper_95-subset.estimate)*100],fmt="o",color=GREEN,ecolor=NAVY,capsize=3)
    ax.set_yticks(y,[labels[x] for x in subset.metric]);ax.set_xlim(0,100)
    ax.set_xlabel("Metric (% or AUC × 100)",color=NAVY)
    ax.set_title("2025 test · original 95% block-bootstrap intervals",loc="left",color=NAVY,weight="bold")
    save(fig,"metric_confidence_intervals")
    paired=read(M / "evaluation/paired_baseline_intervals.csv")
    sub=paired.loc[paired.metric.eq("recall_difference")].copy()
    fig,ax=plt.subplots(figsize=(7.7,3.2));clean(ax)
    yy=np.arange(len(sub))[::-1]
    ax.errorbar(100*sub.estimate_model_minus_baseline,yy,
                xerr=[100*(sub.estimate_model_minus_baseline-sub.lower_95),
                      100*(sub.upper_95-sub.estimate_model_minus_baseline)],
                fmt="o",color=GREEN,ecolor=NAVY,capsize=4)
    ax.axvline(0,color=RED,lw=1);ax.set_yticks(yy,[LABEL[x] for x in sub.baseline]);ax.set_xlim(-80,40)
    ax.set_xlabel("Model minus baseline recall (percentage points)",color=NAVY)
    ax.set_title("Paired recall differences · 2025 block bootstrap",loc="left",color=NAVY,weight="bold")
    save(fig,"paired_recall_intervals")
    return meta


def segments(pred):
    for kind,key,sort in [("monthly","month",None),("hospital","Hospital",None)]:
        frame=pred.copy()
        if kind=="monthly": frame["month"]=frame.date.dt.month
        rows=[]
        for group,part in frame.groupby(key):
            rows.append(dict(segment=group,period="2025-01-01/2025-12-31",**metrics(part.high_demand,part.predicted_alert),
                             source="data/processed/modeling/evaluation/test_predictions.csv"))
        table=pd.DataFrame(rows)
        reference=read(M/f"evaluation/{'monthly_errors' if kind=='monthly' else 'hospital_errors'}.csv")
        reference=reference.set_index("month" if kind=="monthly" else "Hospital")
        for _,r in table.iterrows():
            for col in ["TP","TN","FP","FN","positives"]:
                assert r[col]==reference.loc[r.segment,col]
        table.to_csv(TAB/f"{kind}_performance.csv",index=False,encoding="utf-8-sig")
        if kind=="monthly":
            table=table.sort_values("segment"); labels=pd.to_datetime(table.segment,format="%m").dt.strftime("%b")
            fig,ax=plt.subplots(figsize=(9.5,3.8));clean(ax,axis="y")
            colors=[RED if (v<.10) else MID for v in table.recall]
            ax.bar(labels,100*table.recall.fillna(0),color=colors,width=.65)
            ax.set_ylim(0,100);ax.set_ylabel("Recall (%)",color=NAVY)
            ax.set_title("Monthly recall · 2025 test",loc="left",color=NAVY,weight="bold")
            for i,r in enumerate(table.itertuples()):
                ax.text(i,(100*r.recall if r.recall_defined else 0)+2,
                        f"n+={r.positives}" if r.recall_defined else "n+=0 · undefined",
                        ha="center",fontsize=7.5,color=GREY)
            save(fig,"recall_by_month")
        else:
            table=table.sort_values("recall",na_position="first")
            fig,ax=plt.subplots(figsize=(9.4,6));clean(ax)
            yy=np.arange(len(table))
            ax.barh(yy,100*table.recall.fillna(0),color=[RED if x<.25 else MID for x in table.recall],height=.68)
            ax.set_yticks(yy,table.segment);ax.set_xlim(0,100);ax.set_xlabel("Recall (%)",color=NAVY)
            ax.set_title("Hospital-level recall · 2025 test",loc="left",color=NAVY,weight="bold")
            for i,r in enumerate(table.itertuples()):
                ax.text(min(100*r.recall+1,95) if r.recall_defined else 1,i,
                        f"{100*r.recall:.1f}% · {r.positives} positive days" if r.recall_defined else "undefined · 0 positive days",
                        va="center",fontsize=8,color=NAVY)
            save(fig,"recall_by_hospital")


def permutation():
    p=read(M/"explainability/permutation_importance.csv")
    meta=json.loads((M/"explainability/explainability_metadata.json").read_text(encoding="utf-8"))["permutation"]
    assert meta["sample_hospital_days"]==1008 and meta["repeats"]==8
    assert meta["scoring"]=="Average Precision (PR-AUC)" and p.repeats.eq(8).all()
    assert len(p)==10 and np.isclose(meta["baseline_score"],.4382523746411596)
    labels={"weekday_calendar":"Day of the week","annual_calendar":"Seasonal patterns",
            "visits_lag_14":"Demand two weeks ago","visits_rolling_28":"Average demand over 28 days",
            "visits_lag_7":"Demand one week ago","visits_lag_28":"Demand four weeks ago",
            "hospital_identity":"Hospital characteristics","visits_rolling_7":"Average demand over 7 days",
            "visits_lag_2":"Demand two days ago","visits_lag_3":"Demand three days ago"}
    p["display_label"]=p.feature_group.map(labels)
    p["sample_observations"]=1008;p["scoring"]="Average Precision (PR-AUC)"
    p.to_csv(ANN/"grouped_permutation_importance.csv",index=False,encoding="utf-8-sig")
    pp=p.iloc[::-1];fig,ax=plt.subplots(figsize=(8.7,5.1));clean(ax)
    yy=np.arange(len(pp));ax.barh(yy,pp.mean_ap_drop,color=[RED if z<0 else MID for z in pp.mean_ap_drop],height=.68)
    ax.errorbar(pp.mean_ap_drop,yy,xerr=pp.repeat_std,fmt="none",ecolor=NAVY,capsize=2,linewidth=1)
    ax.axvline(0,color=GREY,lw=.8);ax.set_yticks(yy,pp.display_label)
    ax.set_xlim(-.025,.16);ax.set_xlabel("Mean decrease in average precision (± repeat SD)",color=NAVY)
    ax.set_title("Grouped permutation importance · 1,008 test rows",loc="left",color=NAVY,weight="bold")
    save(fig,"global_permutation_importance")
    return meta


def local_shap(pred):
    cases=read(M/"explainability/individual_cases.csv")
    case=cases.loc[cases.case_id.eq("true_positive")].iloc[0]
    assert case.Hospital=="H. Santiago Apóstol" and case.date=="2025-08-25"
    assert np.isclose(case.predicted_probability,.6824724009965341)
    assert np.isclose(case.base_probability,.5) and case.predicted_alert==1
    detail=read(M/"explainability/individual_case_contributions.csv")
    detail=detail.loc[detail.case_id.eq("true_positive")].copy()
    assert len(detail)==24 and detail.feature_group.is_unique
    meta=json.loads((M/"explainability/explainability_metadata.json").read_text(encoding="utf-8"))
    assert "probability" in meta["shap"]["output"] and meta["explained_class"]==1
    assert np.isclose(case.base_probability+detail.probability_contribution.sum(),case.predicted_probability,atol=2e-15)
    assert np.isclose(pred.loc[pred.Hospital.eq(case.Hospital)&pred.date.eq(pd.Timestamp(case.date)),"predicted_probability"].iloc[0],
                      case.predicted_probability)
    expected={"weekday_calendar":.05968599187013754,"month":.05238032205880105,
              "day_of_week_cos":.039353844046331146,"visits_rolling_7":-.03304386844587927}
    for group,val in expected.items():
        assert np.isclose(detail.set_index("feature_group").loc[group,"probability_contribution"],val)
    names={"weekday_calendar":"Monday demand pattern","month":"August demand pattern",
           "day_of_week_cos":"Start-of-week timing","annual_sin":"Annual cycle (sine)",
           "visits_rolling_7":"Recent 7-day average demand","day_of_year":"Day of year",
           "day_of_week_sin":"Weekday cycle (sine)","is_weekend":"Weekday (not weekend)",
           "hospital_identity":"Hospital identity"}
    detail["display_label"]=detail.feature_group.map(names).fillna(detail.feature_group.str.replace("_"," "))
    detail["contribution_percentage_points"]=100*detail.probability_contribution
    detail["base_probability"]=case.base_probability
    detail["predicted_probability"]=case.predicted_probability
    detail["threshold"]=.55
    detail["case_hospital"]=case.Hospital
    detail["case_date"]=case.date
    detail["source"]="data/processed/modeling/explainability/individual_case_contributions.csv"
    detail.to_csv(TAB/"local_shap_contributions.csv",index=False,encoding="utf-8-sig")
    top=detail.head(10).iloc[::-1]
    fig,ax=plt.subplots(figsize=(8.9,5.1));clean(ax)
    y=np.arange(len(top));v=100*top.probability_contribution
    ax.barh(y,v,color=[MID if z>=0 else RED for z in v],height=.65)
    ax.axvline(0,color=GREY,lw=.9);ax.set_yticks(y,top.display_label)
    ax.set_xlim(-4.3,7.2);ax.set_xlabel("Contribution to high-demand probability (percentage points)",color=NAVY)
    ax.set_title("Santiago Apóstol · 25 Aug 2025 · p = 68.2%",loc="left",color=NAVY,weight="bold")
    ax.text(.01,-.19,"Base 50.0%  ·  Alert threshold 55.0%  ·  Overlapping calendar encodings are not independent causes",
            transform=ax.transAxes,color=GREY,fontsize=8)
    save(fig,"local_shap_santiago_apostol")
    # Complete additive waterfall in original ranked order. Bars show cumulative
    # probability movement; the underlying 24 values are preserved in the CSV.
    ordered=detail.sort_values("rank_by_absolute_effect").reset_index(drop=True)
    cum=.5+ordered.probability_contribution.cumsum()
    starts=np.r_[.5,cum.to_numpy()[:-1]]
    fig,ax=plt.subplots(figsize=(9.5,9.3));clean(ax)
    yy=np.arange(len(ordered))[::-1]
    for i,(start,value) in enumerate(zip(starts,ordered.probability_contribution)):
        ax.barh(yy[i],abs(value)*100,left=min(start,start+value)*100,
                color=MID if value>=0 else RED,height=.68)
    ax.axvline(55,color=GREY,linestyle="--",lw=1,label="55% alert threshold")
    ax.axvline(50,color=LIGHT,lw=1,label="50% SHAP base")
    ax.set_yticks(yy,ordered.display_label);ax.set_xlim(40,79)
    ax.set_xlabel("Cumulative high-demand probability (%)",color=NAVY)
    ax.set_title("Complete grouped SHAP waterfall · 25 Aug 2025",loc="left",color=NAVY,weight="bold")
    ax.text(.99,-.09,f"Base 50.0% + contributions {100*detail.probability_contribution.sum():+.2f} pp = {100*case.predicted_probability:.2f}%",
            transform=ax.transAxes,ha="right",fontsize=9,color=NAVY)
    ax.legend(loc="lower right",frameon=False,fontsize=8)
    save(fig,"local_shap_waterfall")
    return case,detail,meta


def business(full):
    source=read(M/"business/cost_sensitivity.csv")
    rows=[]
    for ratio in [1,2,4,8]:
        for record in full.itertuples():
            val=ratio*record.FN+record.FP
            original=source.loc[source.fn_to_fp_ratio.eq(ratio)&source.strategy.eq(record.strategy)]
            assert len(original)==1 and val==int(original.weighted_cost_units.iloc[0])
            rows.append(dict(fn_to_fp_ratio=ratio,strategy=record.strategy,FN=record.FN,FP=record.FP,
                             weighted_error_units=val,alert_rate=record.alert_rate,
                             meets_hypothetical_35pct_cap=record.alert_rate<=.35,
                             source="data/processed/modeling/business/cost_sensitivity.csv"))
    cost=pd.DataFrame(rows);cost.to_csv(TAB/"cost_sensitivity.csv",index=False,encoding="utf-8-sig")
    main=cost.loc[cost.fn_to_fp_ratio.eq(4)].set_index("strategy").loc[ORDER].reset_index()
    main.to_csv(TAB/"cost_cap_comparison_4to1.csv",index=False,encoding="utf-8-sig")
    fig,ax=plt.subplots(figsize=(8.7,3.4));clean(ax)
    view=main.iloc[::-1];yy=np.arange(len(view))
    ax.barh(yy,view.weighted_error_units,color=[GREEN if x==ORDER[0] else GREY for x in view.strategy],height=.63)
    ax.set_yticks(yy,[LABEL[x] for x in view.strategy]);ax.set_xlim(0,4700)
    ax.set_xlabel("Weighted error (hypothetical units; 4 × FN + FP)",color=NAVY)
    ax.set_title("2025 test · primary 4:1 scenario",loc="left",color=NAVY,weight="bold")
    for i,r in enumerate(view.itertuples()):
        ax.text(r.weighted_error_units+50,i,f"{r.weighted_error_units:,}"+(" · over 35% cap" if not r.meets_hypothetical_35pct_cap else ""),
                va="center",fontsize=9,color=NAVY)
    save(fig,"weighted_error_4_to_1")
    fig,ax=plt.subplots(figsize=(8.4,4.3));clean(ax,axis="y")
    colors={ORDER[0]:GREEN,ORDER[1]:GREY,ORDER[2]:MID,ORDER[3]:NAVY}
    for strategy in ORDER:
        sub=cost.loc[cost.strategy.eq(strategy)].sort_values("fn_to_fp_ratio")
        ax.plot(sub.fn_to_fp_ratio,sub.weighted_error_units,marker="o",lw=2.1,color=colors[strategy],label=LABEL[strategy])
    ax.set_xticks([1,2,4,8]);ax.set_xlim(.7,8.3);ax.set_ylim(0,8000)
    ax.set_xlabel("Missed-day : false-alert weight (r : 1)",color=NAVY)
    ax.set_ylabel("Weighted error (hypothetical units)",color=NAVY)
    ax.set_title("Cost sensitivity · unchanged 2025 decisions",loc="left",color=NAVY,weight="bold")
    ax.legend(frameon=False,fontsize=8.5,ncol=2)
    save(fig,"cost_sensitivity")
    model=full.set_index("strategy").loc[ORDER[0]]
    reductions=[]
    for baseline in ORDER[1:]:
        b=full.set_index("strategy").loc[baseline]
        delta=model.weighted_error_4to1-b.weighted_error_4to1
        reductions.append(dict(baseline=baseline,model_weighted_error=model.weighted_error_4to1,
                               baseline_weighted_error=b.weighted_error_4to1,model_minus_baseline=delta,
                               reduction_pct=-100*delta/b.weighted_error_4to1,
                               baseline_alert_rate=b.alert_rate,meets_35pct_cap=b.alert_rate<=.35))
    pd.DataFrame(reductions).to_csv(TAB/"weighted_error_reductions.csv",index=False,encoding="utf-8-sig")
    break_even=read(M/"business/break_even_conditions.csv")
    for r in break_even.itertuples():
        b=full.set_index("strategy").loc[r.baseline]
        dfn=int(model.FN-b.FN);dfp=int(model.FP-b.FP)
        assert dfn==r.model_minus_baseline_FN and dfp==r.model_minus_baseline_FP
        if dfn: assert np.isclose(-dfp/dfn,r.nonnegative_break_even_ratio) or pd.isna(r.nonnegative_break_even_ratio)
    return cost,break_even


def kpi(full):
    model=full.set_index("strategy").loc[ORDER[0]]
    base=full.set_index("strategy").loc[ORDER[3]]
    fields=["recall","TP","FN","FP","alert_rate","weighted_error_4to1"]
    rows=[]
    for f in fields:
        a,b=float(model[f]),float(base[f])
        rows.append(dict(metric=f,model_value=a,historical_demand_value=b,
                         absolute_difference_model_minus_baseline=a-b,
                         relative_difference_pct=100*(a-b)/b if b else np.nan,
                         unit="fraction" if f in ["recall","alert_rate"] else "hospital-days" if f in ["TP","FN","FP"] else "hypothetical units",
                         period="2025-01-01/2025-12-31",
                         source="data/processed/modeling/evaluation/test_predictions.csv; data/processed/baseline/test_predictions.csv"))
    pd.DataFrame(rows).to_csv(TAB/"kpi_impact.csv",index=False,encoding="utf-8-sig")


def main():
    for path in [FIG,TAB,ANN]:path.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"none","axes.titlesize":12})
    frozen=candidate_tables();timeline(frozen)
    pred,full=baseline_and_confusion()
    boot=uncertainty();segments(pred);pfi=permutation()
    case,detail,shapmeta=local_shap(pred)
    business(full);kpi(full)
    audit=dict(candidate_models=6,hyperparameter_options=12,selected_model=frozen["model_id"],
               threshold=frozen["decision_threshold"],test_rows=len(pred),
               test_confusion={k:int(full.iloc[0][k]) for k in ["TP","TN","FP","FN"]},
               bootstrap=boot,pfi_sample=pfi,shap_case=dict(hospital=case.Hospital,date=case.date,
               base_probability=float(case.base_probability),sum_contributions=float(detail.probability_contribution.sum()),
               predicted_probability=float(case.predicted_probability),output=shapmeta["shap"]["output"]))
    (ANN/"chapter3_audit.json").write_text(json.dumps(audit,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(audit,indent=2,ensure_ascii=False)[:4500])


if __name__=="__main__":main()

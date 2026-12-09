"""Read-only audit of the frozen WP1/WP3 artefacts; never fits or tunes a model.

Run from the repository root with: .venv/Scripts/python.exe final_memo/scripts/verify_artifacts.py
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "final_memo"
DATA = ROOT / "data/processed"
MODEL = DATA / "modeling"


def read(path: Path, dates: bool = False) -> pd.DataFrame:
    return pd.read_csv(path, sep=";", encoding="utf-8-sig", parse_dates=["date"] if dates else None)


def source(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def counts(y: pd.Series, pred: pd.Series | np.ndarray) -> dict:
    a = np.asarray(y, dtype=int)
    b = np.asarray(pred, dtype=int)
    tp = int(((a == 1) & (b == 1)).sum())
    tn = int(((a == 0) & (b == 0)).sum())
    fp = int(((a == 0) & (b == 1)).sum())
    fn = int(((a == 1) & (b == 0)).sum())
    assert tp + tn + fp + fn == len(a)
    return dict(observations=len(a), positives=int(a.sum()), TP=tp, FN=fn, FP=fp, TN=tn,
                recall=tp / (tp + fn), precision=tp / (tp + fp) if tp + fp else 0,
                alert_rate=(tp + fp) / len(a), false_alarm_rate=fp / (fp + tn),
                weighted_error_4to1=4 * fn + fp)


def main() -> None:
    for sub in ["figures", "tables", "annexes", "scripts"]:
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    audit = {"checks": {}, "notes": []}
    check = audit["checks"]

    # Read only one raw column in chunks; this is a CSV record count, not a byte-line estimate.
    raw_files = [ROOT / "data/raw/urgencias_2022_2023.csv", ROOT / "data/raw/urgencias_2024_2025.csv"]
    raw_counts = {}
    for path in raw_files:
        raw_counts[source(path)] = sum(len(chunk) for chunk in pd.read_csv(
            path, sep=";", encoding="utf-8-sig", usecols=["Hospital"], chunksize=250_000))
    check["raw_records"] = raw_counts
    daily_path = DATA / "hospital_daily_2022_2025.csv"
    daily = read(daily_path, dates=True)
    integrated = read(DATA / "integration/hospital_environmental_daily_2022_2025.csv", dates=True)
    assert not daily.duplicated(["Hospital", "date"]).any()
    assert not integrated.duplicated(["Hospital", "date"]).any()
    assert len(daily) == len(integrated) == 20_454
    assert int(daily.daily_visits.sum()) == sum(raw_counts.values())
    assert int(integrated.daily_visits.sum()) == int(daily.daily_visits.sum())
    check["hospital_days"] = len(daily)
    check["hospitals"] = int(daily.Hospital.nunique())
    check["daily_visits_sum"] = int(daily.daily_visits.sum())
    check["date_range"] = [daily.date.min().date().isoformat(), daily.date.max().date().isoformat()]
    check["complete_hospital_calendar"] = bool(
        daily.groupby("Hospital").date.nunique().eq(1461).all())

    p90_path = MODEL / "hospital_thresholds.csv"
    p90 = read(p90_path).set_index("Hospital").historical_p90
    baseline_p90 = read(DATA / "baseline/hospital_thresholds.csv").set_index("Hospital").historical_p90
    pd.testing.assert_series_equal(p90.sort_index(), baseline_p90.sort_index())
    calculated_p90 = daily.loc[daily.date.dt.year.isin([2022, 2023])].groupby("Hospital").daily_visits.quantile(.9)
    np.testing.assert_allclose(p90.reindex(calculated_p90.index), calculated_p90, rtol=0, atol=1e-12)
    labelled = daily.assign(high_demand=daily.daily_visits.gt(daily.Hospital.map(p90)).astype(int))
    check["p90_hospitals"] = len(p90)
    check["p90_max_absolute_difference"] = float(np.max(np.abs(p90.reindex(calculated_p90.index)-calculated_p90)))

    feature_meta = json.loads((MODEL / "feature_metadata.json").read_text(encoding="utf-8"))
    dataset_rows = []
    for split, start, end in [
        ("train", "2022-01-01", "2023-12-31"),
        ("tuning", "2024-01-01", "2024-06-30"),
        ("selection", "2024-07-01", "2024-12-31"),
        ("validation_full", "2024-01-01", "2024-12-31"),
        ("test", "2025-01-01", "2025-12-31"),
        ("all", "2022-01-01", "2025-12-31"),
    ]:
        part = labelled.loc[labelled.date.between(start, end)]
        raw_source = ("; ".join(map(source, raw_files)) if split == "all" else
                      source(raw_files[0] if split == "train" else raw_files[1]))
        dataset_rows.append(dict(partition=split, start=start, end=end, hospital_days=len(part),
                                 hospitals=part.Hospital.nunique(), high_demand_days=int(part.high_demand.sum()),
                                 prevalence=float(part.high_demand.mean()), visits=int(part.daily_visits.sum()),
                                 hospital_day_source=source(daily_path), raw_source=raw_source,
                                 label_source=source(p90_path)))
    with (OUT / "tables/dataset_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=dataset_rows[0].keys()); writer.writeheader(); writer.writerows(dataset_rows)
    check["partitions"] = {row["partition"]: {k: row[k] for k in ["hospital_days", "high_demand_days"]} for row in dataset_rows}

    feature_rows = []
    feature_counts = {}
    for config in ["history", "environmental"]:
        meta = feature_meta["configurations"][config]
        raw, exported = meta["raw_features"], meta["feature_columns"]
        frames = {part: read(MODEL / f"{config}_{part}.csv", dates=True) for part in ["train", "validation", "test"]}
        combined = pd.concat(frames.values(), ignore_index=True)
        assert len(combined) == len(daily)
        assert combined[exported].notna().all().all()
        merged = combined[["Hospital", "date", "high_demand"]].merge(
            labelled[["Hospital", "date", "high_demand"]], on=["Hospital", "date"], validate="one_to_one")
        assert merged.high_demand_x.eq(merged.high_demand_y).all()
        for part, frame in frames.items():
            expected = next(row for row in dataset_rows if row["partition"] == ("validation_full" if part == "validation" else part))
            assert len(frame) == expected["hospital_days"]
        pipeline = joblib.load(MODEL / f"training/models/{config}__random_forest.joblib")
        transformed = list(pipeline.named_steps["preprocess"].get_feature_names_out())
        feature_counts[config] = dict(raw=len(raw), exported=len(exported), transformed=len(transformed))
        for feature in exported:
            missing_flag = feature.endswith("_missing")
            if feature.startswith("hospital_"):
                family, latest, caveat = "hospital_identity", "known_before_t-1", "Hospital mapping must remain stable"
            elif feature.startswith("visits_"):
                family, latest, caveat = "historical_demand", "t-2_or_earlier", "Availability at 00:00 t-1 unverified"
            elif feature.startswith(("no2_", "pm10_")):
                family, latest, caveat = "environmental", "measurement_t-2", "Publication latency and station choice unverified"
            else:
                family, latest, caveat = "calendar", "known_before_t-1", ""
            raw_feature = feature.removesuffix("_missing")
            feature_rows.append(dict(configuration=config, feature=feature, stage="missing_indicator" if missing_flag else "raw",
                                     family=family, latest_source_date=latest, availability_caveat=caveat,
                                     missing_source_rows=meta["raw_missing_counts"].get(raw_feature, 0),
                                     source=source(MODEL / "feature_metadata.json")))
    pd.DataFrame(feature_rows).to_csv(OUT / "tables/feature_inventory.csv", index=False, encoding="utf-8-sig")
    check["feature_counts"] = feature_counts
    measured = integrated.loc[integrated.air_measurement_date.notna()]
    assert ((measured.date - pd.to_datetime(measured.air_measurement_date)).dt.days == 2).all()
    check["environmental_missing"] = {c: int(integrated[c].isna().sum()) for c in ["no2_lag2", "pm10_lag2"]}
    # Check values against the uninterrupted source series, including split boundaries.
    ordered = integrated.sort_values(["Hospital", "date"]).reset_index(drop=True)
    history_export = pd.concat([read(MODEL / f"history_{part}.csv", dates=True)
                                for part in ["train", "validation", "test"]], ignore_index=True)
    history_export = history_export.sort_values(["Hospital", "date"]).reset_index(drop=True)
    assert history_export[["Hospital", "date"]].equals(ordered[["Hospital", "date"]])
    temporal_checks = {}
    for lag in [2, 3, 7, 14, 28]:
        name = f"visits_lag_{lag}"
        expected = ordered.groupby("Hospital").daily_visits.shift(lag)
        flag = history_export[f"{name}_missing"].astype(bool)
        assert flag.eq(expected.isna()).all()
        np.testing.assert_allclose(history_export.loc[~flag, name], expected.loc[~flag], rtol=0, atol=0)
        temporal_checks[name] = {"latest_day": f"t-{lag}", "initial_missing_rows": int(flag.sum())}
    for window in [7, 28]:
        name = f"visits_rolling_{window}"
        expected = ordered.groupby("Hospital").daily_visits.transform(
            lambda x: x.shift(2).rolling(window, min_periods=window).mean())
        flag = history_export[f"{name}_missing"].astype(bool)
        assert flag.eq(expected.isna()).all()
        np.testing.assert_allclose(history_export.loc[~flag, name], expected.loc[~flag], rtol=1e-14, atol=1e-12)
        temporal_checks[name] = {"latest_day": "t-2", "initial_missing_rows": int(flag.sum())}
    check["historical_feature_recalculation"] = temporal_checks

    # Recalculate every confusion matrix from the saved decisions and aligned truth.
    pred_path = MODEL / "evaluation/test_predictions.csv"
    pred = read(pred_path, dates=True).sort_values(["Hospital", "date"]).reset_index(drop=True)
    base_path = DATA / "baseline/test_predictions.csv"
    base = read(base_path, dates=True).sort_values(["Hospital", "date"]).reset_index(drop=True)
    assert pred[["Hospital", "date"]].equals(base[["Hospital", "date"]])
    assert pred.high_demand.eq(base.high_demand).all()
    assert pred.high_demand.eq(base.daily_visits.gt(base.historical_p90).astype(int)).all()
    np.testing.assert_allclose(base.historical_p90, base.Hospital.map(p90), atol=0, rtol=0)
    assert pred.predicted_alert.eq(pred.predicted_probability.ge(.55).astype(int)).all()
    decisions = {"history__random_forest": pred.predicted_alert,
                 "Always Alert": base.pred_always,
                 "Monday Alert": base.pred_monday,
                 "Historical Demand (Lag 2)": base.pred_lag2}
    assert base.pred_always.eq(1).all()
    assert base.pred_monday.eq(base.date.dt.dayofweek.eq(0).astype(int)).all()
    assert base.pred_lag2.eq(base.visits_lag_2.gt(base.historical_p90).astype(int)).all()
    summary = read(MODEL / "evaluation/baseline_comparison.csv").set_index("strategy")
    baseline_rows = []
    for name, decision in decisions.items():
        result = counts(pred.high_demand, decision)
        saved = summary.loc[name]
        for field in ["observations", "positives", "TP", "FN", "FP", "TN", "recall", "precision", "alert_rate", "false_alarm_rate"]:
            assert np.isclose(result[field], saved[field]), (name, field)
        assert result["weighted_error_4to1"] == saved.hypothetical_cost_units
        baseline_rows.append(dict(strategy=name, period="2025-01-01/2025-12-31", **result,
                                  prediction_source=source(pred_path if name == "history__random_forest" else base_path),
                                  reported_metrics_source=source(MODEL / "evaluation/baseline_comparison.csv")))
    pd.DataFrame(baseline_rows).to_csv(OUT / "tables/baseline_metrics.csv", index=False, encoding="utf-8-sig")
    check["test_confusion"] = {row["strategy"]: {k: row[k] for k in ["TP", "FN", "FP", "TN"]} for row in baseline_rows}
    check["test_roc_auc"] = float(roc_auc_score(pred.high_demand, pred.predicted_probability))
    check["test_pr_auc"] = float(average_precision_score(pred.high_demand, pred.predicted_probability))
    ci = read(MODEL / "evaluation/confidence_intervals.csv").set_index("metric")
    check["recall_ci_95"] = [float(ci.loc["recall", "lower_95"]), float(ci.loc["recall", "upper_95"])]
    check["weighted_error_reduction_lag2_pct"] = 100 * (4089 - 3381) / 4089
    check["threshold_equal_probability_count"] = int(pred.predicted_probability.eq(.55).sum())

    selected = json.loads((MODEL / "training/selected_model.json").read_text(encoding="utf-8"))
    assert selected["model_id"] == "history__random_forest" and selected["decision_threshold"] == .55
    tuning = read(MODEL / "training/hyperparameter_search.csv")
    validation = read(MODEL / "training/validation_results.csv").set_index(["configuration", "algorithm"])
    candidate_rows = []
    for _, row in tuning.iterrows():
        key = (row.configuration, row.algorithm)
        chosen = validation.loc[key]
        is_chosen = json.loads(row.parameters) == json.loads(chosen.hyperparameters)
        candidate_rows.append(dict(model_id=f"{row.configuration}__{row.algorithm}", configuration=row.configuration,
                                   algorithm=row.algorithm, option_index=int(row.option_index), hyperparameters=row.parameters,
                                   tuning_period="2024-01-01/2024-06-30", tuning_observations=int(row.tuning_observations),
                                   tuning_positives=int(row.tuning_positives), tuning_pr_auc=float(row.tuning_pr_auc),
                                   chosen_for_selection=is_chosen, selection_period="2024-07-01/2024-12-31" if is_chosen else "",
                                   selection_observations=int(chosen.observations) if is_chosen else "",
                                   selection_threshold=float(chosen.threshold) if is_chosen else "",
                                   selection_TP=int(chosen.TP) if is_chosen else "", selection_FN=int(chosen.FN) if is_chosen else "",
                                   selection_FP=int(chosen.FP) if is_chosen else "", selection_TN=int(chosen.TN) if is_chosen else "",
                                   selection_recall=float(chosen.recall) if is_chosen else "",
                                   selection_precision=float(chosen.precision) if is_chosen else "",
                                   selection_alert_rate=float(chosen.alert_rate) if is_chosen else "",
                                   selection_roc_auc=float(chosen.roc_auc) if is_chosen else "",
                                   selection_pr_auc=float(chosen.pr_auc) if is_chosen else "",
                                   selection_weighted_error_4to1=int(chosen.weighted_alert_cost) if is_chosen else "",
                                   tuning_source=source(MODEL / "training/hyperparameter_search.csv"),
                                   selection_source=source(MODEL / "training/validation_results.csv") if is_chosen else ""))
    pd.DataFrame(candidate_rows).to_csv(OUT / "tables/model_candidate_metrics.csv", index=False, encoding="utf-8-sig")
    check["candidate_options"] = len(candidate_rows)
    check["candidate_models"] = len(validation)
    check["selection"] = {"model_id": selected["model_id"], "threshold": selected["decision_threshold"],
                          "observations": int(validation.iloc[0].observations), "recall": float(validation.iloc[0].recall),
                          "pr_auc": float(validation.iloc[0].pr_auc), "alert_rate": float(validation.iloc[0].alert_rate)}
    threshold_search = read(MODEL / "training/threshold_search.csv")
    eligible = threshold_search.loc[threshold_search.alert_rate.le(.35)]
    winner = eligible.sort_values(["weighted_alert_cost", "FN", "FP", "threshold", "configuration", "algorithm"],
                                  ascending=[True, True, True, False, True, True]).iloc[0]
    assert winner.model_id == selected["model_id"] and np.isclose(winner.threshold, selected["decision_threshold"])
    assert int(winner.weighted_alert_cost) == selected["validation_counts"]["weighted_alert_cost"]
    check["threshold_search"] = {"tested_rows": len(threshold_search), "eligible_rows_at_35pct": len(eligible),
                                  "winner_cost": int(winner.weighted_alert_cost)}

    # Inference only: verify saved model predictions without fitting or modifying the test set.
    model = joblib.load(MODEL / "training/models/history__random_forest.joblib")
    test = read(MODEL / "history_test.csv", dates=True).sort_values(["Hospital", "date"]).reset_index(drop=True)
    x = test[selected["feature_columns"]].copy()
    for name in feature_meta["configurations"]["history"]["missing_indicator_features"]:
        x.loc[x[f"{name}_missing"].eq(1), name] = np.nan
    scores = model.predict_proba(x)[:, 1]
    assert pred[["Hospital", "date"]].equals(test[["Hospital", "date"]])
    np.testing.assert_allclose(scores, pred.predicted_probability.to_numpy(), rtol=1e-12, atol=1e-12)
    check["saved_model_max_score_difference"] = float(np.max(np.abs(scores-pred.predicted_probability.to_numpy())))

    # Verify all stated input hashes, without changing source artefacts.
    hash_mismatches = []
    for metadata_path, replacements in [
        (MODEL / "training/reproducibility_metadata.json", {}),
        (MODEL / "evaluation/evaluation_metadata.json", {
            "selected_model.json": MODEL / "training/selected_model.json",
            "feature_metadata.json": MODEL / "feature_metadata.json",
            "baseline_test_predictions.csv": DATA / "baseline/test_predictions.csv",
        }),
    ]:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key, expected in metadata.get("input_sha256", {}).items():
            path = replacements.get(key)
            if path is None and (ROOT / key).exists(): path = ROOT / key
            if path is None: continue
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != expected: hash_mismatches.append({"metadata": source(metadata_path), "file": source(path)})
    check["hash_mismatches_checked_paths"] = hash_mismatches
    (OUT / "annexes/audit_checks.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps(check, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

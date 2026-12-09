"""Draw WP2 conceptual architecture and data model; no deployment is implied.

Run: .venv/Scripts/python.exe final_memo/scripts/build_architecture.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "final_memo"
FIG = OUT / "figures"
ANN = OUT / "annexes"
NAVY, LIGHT, GREY = "#254B70", "#A9C6DF", "#667085"
EDGE = "#8BA8C1"


def box(ax, x, y, w, h, title, detail="", implemented=False, size=11):
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.08",
                           linewidth=1.5, edgecolor=NAVY, facecolor=LIGHT if implemented else "white",
                           linestyle="solid" if implemented else (0, (5, 3)))
    ax.add_patch(patch)
    ax.text(x+w/2, y+h*.64, title, ha="center", va="center", color=NAVY,
            fontsize=size, weight="bold", linespacing=1.05)
    if detail: ax.text(x+w/2, y+h*.25, detail, ha="center", va="center", color=GREY, fontsize=size-2,
                       linespacing=1.15)


def arrow(ax, x1, y1, x2, y2, color=EDGE, style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=13, linewidth=1.6, color=color,
                                 connectionstyle="arc3,rad=0"))


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(16, 5.2)); ax.set(xlim=(0, 16), ylim=(0, 5.2)); ax.axis("off")
    fig.text(.035, .94, "Proposed production architecture", fontsize=18, weight="bold", color=NAVY)
    fig.text(.035, .895, "Historical CSV and notebook evidence is implemented; the service stack is a WP2 design.",
             fontsize=10, color=GREY)
    # Cross-cutting orchestrator is intentionally not shown as a deployed service.
    box(ax, 2.95, 4.02, 10.0, .64, "Apache Airflow · proposed orchestration", "Scheduling · retries · monitoring · lineage", False, 11)
    centers = [1.0, 3.8, 6.05, 8.45, 10.95, 13.65]
    starts = [0.2, 2.95, 5.18, 7.57, 10.05, 12.78]
    widths = [1.65, 1.7, 1.75, 1.75, 1.8, 1.82]
    y, h = 1.63, 1.58
    box(ax, starts[0], y, widths[0], h, "Data sources", "ED attendance\nAir quality\nFacilities registry", True, 10)
    box(ax, starts[1], y, widths[1], h, "MinIO", "Landing + Raw\nproposed", False, 11)
    box(ax, starts[2], y, widths[2], h, "Python ETL", "Validate · map\naggregate", False, 10)
    box(ax, starts[3], y, widths[3], h, "PostgreSQL", "Silver + Gold\nproposed schemas", False, 10)
    box(ax, starts[4], y, widths[4], h, "Prediction\nservice", "Saved model exists\nbatch scoring proposed", False, 10)
    box(ax, starts[5], y, widths[5], h, "Dashboard +\nnotifications", "Human review\nproposed", False, 10)
    for i in range(5): arrow(ax, starts[i]+widths[i]+.05, y+h/2, starts[i+1]-.08, y+h/2)
    ax.text(8.0, .90, "Quality gates  ·  freshness checks  ·  batch IDs  ·  model and input versioning  ·  alert audit",
            ha="center", color=GREY, fontsize=10)
    ax.plot([.6, 15.5], [.72, .72], color="#D0D5DD", linewidth=.8)
    box(ax, .6, .16, .43, .32, "", implemented=True)
    ax.text(1.17, .32, "Historical data / retrospective notebooks or model artefact available", va="center", color=GREY, fontsize=9)
    box(ax, 9.0, .16, .43, .32, "", implemented=False)
    ax.text(9.58, .32, "WP2 production component proposed; deployment not evidenced", va="center", color=GREY, fontsize=9)
    save(fig, "architecture_diagram")


def data_model():
    fig, ax = plt.subplots(figsize=(14, 8.3)); ax.set(xlim=(0, 14), ylim=(0, 8.3)); ax.axis("off")
    fig.text(.045, .95, "Data model · WP2 logical design", fontsize=17, weight="bold", color=NAVY)
    fig.text(.045, .915, "All SQL entities below are proposed. Implemented equivalents are CSV outputs, not PostgreSQL tables.",
             fontsize=10, color=GREY)
    entities = [
        ("dim_hospital", "Silver · hospital version\nhospital_sk PK", .5, 6.05),
        ("hospital_source_map", "Silver · source mapping\nkeys not specified", 3.28, 6.05),
        ("fact_ed_visit", "Silver · attendance event\nvisit_id PK (conditional)", 6.06, 6.05),
        ("fact_hospital_day", "Gold · hospital × day\nhospital_sk + date PK", 9.28, 6.05),
        ("dim_station", "Silver · station\nstation_id PK", .5, 3.85),
        ("hospital_station_map", "Silver · assignment\nvalidity dates proposed", 3.28, 3.85),
        ("fact_station_day", "Silver · station × day\nstation_id + date PK", 6.06, 3.85),
        ("hospital_environment_day", "Gold · hospital × day\nhospital_sk + date PK", 9.28, 3.85),
        ("fact_alert", "Operational · generated alert\nalert_id PK", 6.06, 1.65),
        ("alert_status_history", "Operational · status change\nalert_id FK; PK unspecified", 9.28, 1.65),
    ]
    widths = {"fact_hospital_day": 3.0, "hospital_environment_day": 3.0,
              "fact_alert": 2.65, "alert_status_history": 3.0}
    positions = {}
    for name, detail, x, y in entities:
        w = widths.get(name, 2.5)
        box(ax, x, y, w, 1.2, name, detail, False, 10)
        positions[name] = (x, y, w, 1.2)
    # Lines express the proposed joins; WP2 does not provide complete DDL.
    connections = [
        ((3.0, 6.65), (3.28, 6.65)), ((5.78, 6.65), (6.06, 6.65)),
        ((8.56, 6.65), (9.28, 6.65)),
        ((3.0, 4.45), (3.28, 4.45)), ((5.78, 4.45), (6.06, 4.45)),
        ((8.56, 4.45), (9.28, 4.45)),
        ((7.38, 6.05), (7.38, 2.85)), ((10.78, 3.85), (10.78, 2.85)),
        ((8.71, 2.25), (9.28, 2.25)),
    ]
    for a, b in connections: arrow(ax, *a, *b, color="#A9C6DF")
    ax.text(.6, 1.03, "Implemented retrospective artefacts", color=NAVY, weight="bold", fontsize=10)
    ax.text(.6, .64, "hospital_daily_2022_2025.csv  ·  hospital_environmental_daily_2022_2025.csv  ·  mapping CSVs",
            color=GREY, fontsize=9)
    ax.text(.6, .32, "Logical joins are shown; exact FK columns and some types remain unspecified in WP2. No SQL DDL was found.",
            color=GREY, fontsize=8.5)
    save(fig, "data_model")


def dictionary():
    rows = []
    def add(status, layer, table, column, typ, pk, fk, grain, description, evidence):
        rows.append(dict(status=status, layer=layer, table=table, column=column, data_type=typ,
                         primary_key=pk, foreign_key=fk, grain=grain, description=description, evidence=evidence))
    wp = "docs/WP2/WP2-Report.pdf pp.14-19"
    proposed = [
        ("Silver", "dim_hospital", "hospital version", [
            ("hospital_sk", "BIGINT", "yes", "", "Hospital version surrogate key"),
            ("hospital_code", "VARCHAR", "no", "", "Stable business identifier"),
            ("validity period", "not specified", "not specified", "", "SCD2 validity fields proposed; exact names/types absent")]),
        ("Silver", "dim_station", "station", [("station_id", "VARCHAR", "yes", "", "Station identifier")]),
        ("Silver", "hospital_source_map", "source-hospital assignment", [("columns unspecified", "not specified", "not specified", "not specified", "Verified source mapping with validity period")]),
        ("Silver", "hospital_station_map", "hospital-station assignment", [("columns unspecified", "not specified", "not specified", "not specified", "Versioned geographical assignment, distance and validity period")]),
        ("Silver", "fact_ed_visit", "attendance event", [
            ("visit_id", "VARCHAR", "yes, if source ID available", "", "Stable attendance identifier conditional on Sacyl source"),
            ("arrival_time", "TIMESTAMP", "no", "", "ED arrival date and time"),
            ("triage", "VARCHAR", "no", "", "Recorded triage category"),
            ("hospital reference", "not specified", "no", "dim_hospital (logical)", "Exact FK column absent from dictionary")]),
        ("Silver", "fact_station_day", "station-day", [
            ("station_id", "VARCHAR", "composite", "dim_station.station_id", "Station identifier"),
            ("observation_date", "DATE", "composite", "", "Measurement date"),
            ("pm10", "DOUBLE PRECISION", "no", "", "PM10 µg/m³; WP2 assigns field to environmental facts without exact table"),
            ("no2", "DOUBLE PRECISION", "no", "", "NO2 µg/m³; WP2 assigns field to environmental facts without exact table")]),
        ("Gold", "fact_hospital_day", "hospital-day", [
            ("hospital_sk", "BIGINT", "composite", "dim_hospital.hospital_sk", "Hospital version identifier"),
            ("observation_date", "DATE", "composite", "", "Attendance date"),
            ("ed_visit_count", "INTEGER", "no", "", "Daily ED attendance count")]),
        ("Gold", "hospital_environment_day", "hospital-day", [
            ("hospital_sk", "BIGINT", "composite", "dim_hospital.hospital_sk", "Hospital version identifier"),
            ("observation_date", "DATE", "composite", "", "Hospital target date"),
            ("pm10", "DOUBLE PRECISION", "no", "", "Possible PM10 field; WP2 does not specify which environmental fact contains it"),
            ("no2", "DOUBLE PRECISION", "no", "", "Possible NO2 field; WP2 does not specify which environmental fact contains it")]),
        ("Operational", "fact_alert", "generated alert", [
            ("alert_id", "BIGINT", "yes", "", "Unique alert"),
            ("hospital_sk", "BIGINT", "no", "dim_hospital.hospital_sk", "Hospital reference"),
            ("target_date", "DATE", "no", "", "Prediction target date"),
            ("created_at", "TIMESTAMPTZ", "no", "", "Alert creation time"),
            ("data_as_of", "TIMESTAMPTZ", "no", "", "Latest ED data used"),
            ("risk_level", "VARCHAR", "no", "", "Risk category"),
            ("model_version", "VARCHAR", "no", "", "Model/rule version"),
            ("prediction_run_id", "VARCHAR", "no", "", "Scoring run identifier"),
            ("forecast_demand", "INTEGER", "no", "", "Optional forecast visits; not produced by frozen classifier"),
            ("baseline_demand", "INTEGER", "no", "", "Optional reference visits"),
            ("environment_freshness", "VARCHAR", "no", "", "Environmental freshness status"),
            ("status", "VARCHAR", "no", "", "Current alert status"),
            ("assigned_role", "VARCHAR", "no", "", "Review owner role"),
            ("acknowledged_at", "TIMESTAMPTZ", "no", "", "Acknowledgement time"),
            ("resolved_at", "TIMESTAMPTZ", "no", "", "Resolution time"),
            ("outcome", "TEXT", "no", "", "Documented response/outcome"),
            ("input_snapshot_ref", "VARCHAR", "no", "", "Scoring input snapshot reference")]),
        ("Operational", "alert_status_history", "one status transition", [
            ("alert_id", "BIGINT", "not specified", "fact_alert.alert_id", "Parent alert"),
            ("changed_at", "TIMESTAMPTZ", "not specified", "", "Transition time"),
            ("previous_status", "not specified", "not specified", "", "Previous state; name/type not fixed in dictionary"),
            ("new_status", "not specified", "not specified", "", "New state; name/type not fixed in dictionary"),
            ("responsible_role", "not specified", "not specified", "", "Responsible role; name/type not fixed"),
            ("review_comments", "not specified", "not specified", "", "Review comments; name/type not fixed")]),
    ]
    for layer, table, grain, fields in proposed:
        for column, typ, pk, fk, description in fields:
            add("proposed SQL, not deployed in repository", layer, table, column, typ, pk, fk, grain, description, wp)
    # Actual CSV exports are inspectable. Their dtype is an analytical inference,
    # not a SQL DDL declaration.
    exports = [
        ("data/processed/hospital_daily_2022_2025.csv", "hospital-day", ["Hospital", "date"]),
        ("data/processed/integration/hospital_environmental_daily_2022_2025.csv", "hospital-day", ["Hospital", "date"]),
        ("data/processed/integration/hospital_locations_selected.csv", "hospital", ["hospital_id"]),
        ("data/processed/integration/hospital_station_mapping.csv", "hospital assignment", ["hospital_id"]),
    ]
    for rel, grain, keys in exports:
        path = ROOT / rel
        data = pd.read_csv(path, sep=";", encoding="utf-8-sig", low_memory=False)
        assert not data.duplicated(keys).any(), rel
        for column in data.columns:
            dtype = "INTEGER" if pd.api.types.is_integer_dtype(data[column]) else (
                    "DOUBLE PRECISION" if pd.api.types.is_float_dtype(data[column]) else
                    "DATE" if column in ["date", "air_measurement_date", "first_date", "last_date"] else "TEXT")
            add("implemented CSV; no database constraint", "retrospective file", path.name, column,
                f"inferred {dtype}", "logical unique key" if column in keys else "no",
                "not enforced in CSV", grain, "Observed export column; SQL nullability and constraints unspecified", rel)
    ANN.mkdir(parents=True, exist_ok=True)
    with (ANN / "data_dictionary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    architecture(); data_model(); dictionary()

"""Recalculate source and quality summaries from repository CSVs, read only.

Run: .venv/Scripts/python.exe final_memo/scripts/build_engineering_tables.py
"""
from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "final_memo/tables"
OUT.mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str: return path.relative_to(ROOT).as_posix()


def row(path: Path, label: str, owner: str, grain: str, n: int, state: str, note: str) -> dict:
    return dict(dataset=label, path=rel(path), owner_as_documented_in_WP2=owner, grain=grain,
                records=n, file_size_bytes=path.stat().st_size, state=state, note=note)


def main() -> None:
    ed_paths = [ROOT / "data/raw/urgencias_2022_2023.csv", ROOT / "data/raw/urgencias_2024_2025.csv"]
    air_raw_path = ROOT / "data/raw/calidad_aire_1997_2025.csv"
    air_subset_path = ROOT / "data/processed/calidad_aire_2022_2025.csv"
    air_prepared_path = ROOT / "data/processed/air_quality_prepared_2022_2025.csv"
    registry_path = ROOT / "data/raw/registro_centros_sanitarios.csv"
    daily_path = ROOT / "data/processed/hospital_daily_2022_2025.csv"
    integrated_path = ROOT / "data/processed/integration/hospital_environmental_daily_2022_2025.csv"
    counts = {}; missing = {x: 0 for x in ["hospital", "date", "zbs", "origin", "zbs_or_origin", "age", "sex", "unknown_triage", "invalid_age"]}
    for path in ed_paths:
        n = 0
        for part in pd.read_csv(path, sep=";", encoding="utf-8-sig", chunksize=200_000, low_memory=False):
            n += len(part)
            hospital = part["Hospital"]
            date = pd.to_datetime(part["Fecha de atención"], errors="coerce")
            zbs = part["Zona Básica de Salud"].isna()
            origin = part["Ámbito de procedencia"].isna()
            age = pd.to_numeric(part["Edad"], errors="coerce")
            triage = part["Nivel de triaje"].astype("string").str.strip()
            missing["hospital"] += int(hospital.isna().sum())
            missing["date"] += int(date.isna().sum())
            missing["zbs"] += int(zbs.sum())
            missing["origin"] += int(origin.sum())
            missing["zbs_or_origin"] += int((zbs | origin).sum())
            missing["age"] += int(age.isna().sum())
            missing["sex"] += int(part["Sexo"].isna().sum())
            missing["unknown_triage"] += int((~triage.isin(["1", "2", "3", "4", "5"])).sum())
            missing["invalid_age"] += int((age.notna() & ~age.between(0, 120)).sum())
        counts[rel(path)] = n
    all_ed = sum(counts.values())
    assert all_ed == 4_342_654
    # The complete-period raw air file is larger; count its CSV records without
    # retaining the full historical series in memory.
    air_raw_n = sum(len(part) for part in pd.read_csv(air_raw_path, sep=";", encoding="utf-8-sig",
                                                     usecols=["Fecha"], chunksize=250_000))
    air_subset = pd.read_csv(air_subset_path, sep=";", encoding="utf-8-sig", low_memory=False)
    air_prepared = pd.read_csv(air_prepared_path, sep=";", encoding="utf-8-sig", low_memory=False)
    registry = pd.read_csv(registry_path, sep=";", encoding="utf-8-sig", low_memory=False)
    daily = pd.read_csv(daily_path, sep=";", encoding="utf-8-sig")
    integrated = pd.read_csv(integrated_path, sep=";", encoding="utf-8-sig")
    hospitals = pd.read_csv(ROOT / "data/processed/integration/hospital_locations_selected.csv", sep=";", encoding="utf-8-sig")
    station_map = pd.read_csv(ROOT / "data/processed/integration/hospital_station_mapping.csv", sep=";", encoding="utf-8-sig")
    sources = [
        row(ed_paths[0], "ED attendance 2022-2023", "Sacyl (WP2 p.2; production access assumed)", "one attendance", counts[rel(ed_paths[0])], "provided historical CSV", "No stable event ID in CSV"),
        row(ed_paths[1], "ED attendance 2024-2025", "Sacyl (WP2 p.2; production access assumed)", "one attendance", counts[rel(ed_paths[1])], "provided historical CSV", "No stable event ID in CSV"),
        row(air_raw_path, "Air-quality archive 1997-2025", "Junta de CyL environmental authority; other station operators (WP2 p.2)", "station-day", air_raw_n, "provided historical CSV", "Publication timestamps unavailable"),
        row(air_subset_path, "Air quality 2022-2025 subset", "same as air-quality archive", "station-day", len(air_subset), "processed CSV", "Notebook 00 date subset"),
        row(registry_path, "Healthcare facilities registry", "Junta de CyL healthcare registry; precise unit unconfirmed (WP2 p.2)", "facility", len(registry), "provided historical CSV", "No common hospital key with ED data"),
        row(daily_path, "Aggregated hospital demand", "derived from ED attendance", "hospital-day", len(daily), "implemented CSV", "Notebook 02 aggregation"),
        row(integrated_path, "Integrated hospital-environment", "derived from ED, air quality and registry", "hospital-day", len(integrated), "implemented CSV", "Notebook 05; provisional station mapping"),
    ]
    pd.DataFrame(sources).to_csv(OUT / "data_sources_summary.csv", index=False, encoding="utf-8-sig")

    quality = []
    def add(source: str, metric: str, count: int | None, denominator: int | None, interpretation: str, evidence: str):
        quality.append(dict(source=source, metric=metric, affected_records=count if count is not None else "not_available",
                            denominator=denominator if denominator is not None else "not_available",
                            rate_pct=100*count/denominator if count is not None and denominator else "",
                            interpretation=interpretation, evidence=evidence))
    for key, title, action in [
        ("hospital", "Missing hospital", "critical key; none observed"),
        ("date", "Invalid/missing date", "critical date; none observed"),
        ("zbs", "Missing health zone", "retained in historical source"),
        ("origin", "Missing origin", "retained in historical source"),
        ("zbs_or_origin", "Missing health zone or origin", "union; WP2 quality context"),
        ("age", "Missing/non-numeric age", "excluded from valid-age mean only"),
        ("sex", "Missing sex", "retained in historical source"),
        ("unknown_triage", "Unknown/invalid triage", "retained as unknown_triage"),
        ("invalid_age", "Age outside 0-120", "flagged/excluded from daily mean; no evidence of event-row quarantine"),
    ]:
        add("ED attendance 2022-2025", title, missing[key], all_ed, action,
            "data/raw/urgencias_*.csv; notebooks/01_data_understanding_preparation/02_data_preparation.ipynb cells 4-15")
    add("ED attendance 2022-2025", "Verified source-event duplicates", None, None,
        "not assessable: no stable visit ID in provided CSV; identical rows may be distinct visits",
        "data/raw/urgencias_*.csv; docs/WP2/WP2-Report.pdf p.11")
    add("Hospital-day", "Duplicate Hospital-date keys", int(daily.duplicated(["Hospital", "date"]).sum()), len(daily),
        "none; daily visits reconcile to original event count", rel(daily_path))
    add("Hospital-day", "Visits not reconciled to raw record total", abs(int(daily.daily_visits.sum())-all_ed), all_ed,
        "zero difference", rel(daily_path))
    pollutants = ["CO (mg/m3)", "NO (ug/m3)", "NO2 (ug/m3)", "O3 (ug/m3)", "PM10 (ug/m3)", "PM25 (ug/m3)", "SO2 (ug/m3)"]
    for col in pollutants:
        orig = pd.to_numeric(air_subset[col], errors="coerce")
        cleaned = pd.to_numeric(air_prepared[col], errors="coerce")
        add("Air quality 2022-2025", f"Missing {col}, raw subset", int(orig.isna().sum()), len(air_subset),
            "preserved as missing", rel(air_subset_path))
        add("Air quality 2022-2025", f"Negative {col}, raw subset", int(orig.lt(0).sum()), len(air_subset),
            "set to NULL in prepared dataset", "notebooks/01_data_understanding_preparation/02_data_preparation.ipynb cells 23-24")
        assert cleaned.notna().sum() <= orig.notna().sum()
    add("Air quality 2022-2025", "Duplicate station-date keys", int(air_prepared.duplicated(["station_id", "date"]).sum()), len(air_prepared),
        "none after preparation", rel(air_prepared_path))
    add("Air quality 2022-2025", "Invalid/missing dates", int(pd.to_datetime(air_prepared.date, errors="coerce").isna().sum()), len(air_prepared),
        "none after preparation", rel(air_prepared_path))
    station_catalogue = pd.read_csv(ROOT / "data/processed/integration/station_catalogue.csv", sep=";", encoding="utf-8-sig")
    add("Air quality 2022-2025", "Stations with no valid coordinates", int(station_catalogue.valid_coordinate_records.eq(0).sum()), len(station_catalogue),
        "excluded from spatial candidate set", "data/processed/integration/station_catalogue.csv; notebook 05 cell 34")
    for column, title in [("Nombre del Centro", "Missing facility name"),
                          ("Nº de Registro", "Missing registry ID"), ("Posición", "Missing coordinate text")]:
        add("Facilities registry", title, int(registry[column].isna().sum()), len(registry),
            "raw registry completeness; coordinate validity requires parsing",
            rel(registry_path))
    add("Facilities registry", "Duplicate non-null registry IDs",
        int(registry.loc[registry["Nº de Registro"].notna(), "Nº de Registro"].duplicated().sum()),
        int(registry["Nº de Registro"].notna().sum()),
        "not evidence of duplicated hospital attendances", rel(registry_path))
    add("Integrated hospital-environment", "Missing NO2 lag-2", int(integrated.no2_lag2.isna().sum()), len(integrated),
        "measurement date t-2; publication time unverified", rel(integrated_path))
    add("Integrated hospital-environment", "Missing PM10 lag-2", int(integrated.pm10_lag2.isna().sum()), len(integrated),
        "measurement date t-2; publication time unverified", rel(integrated_path))
    add("Registry-selected hospital mapping", "Hospital IDs with duplicate selected mapping", int(hospitals.duplicated("hospital_id").sum()), len(hospitals),
        "structurally unique; manual location verification pending", "data/processed/integration/hospital_locations_selected.csv; notebook 05 cell 29")
    add("Registry-selected hospital mapping", "Locations pending manual review",
        int(hospitals.verification_status.eq("pending_manual_review").sum()), len(hospitals),
        "all selected hospital coordinates require manual review",
        "data/processed/integration/hospital_locations_selected.csv")
    add("Hospital-station mapping", "Hospital IDs with duplicate station assignment", int(station_map.duplicated("hospital_id").sum()), len(station_map),
        "one provisional assignment per hospital", "data/processed/integration/hospital_station_mapping.csv; notebook 05 cell 42")
    add("Hospital-station mapping", "Assignments pending verification", int(station_map.mapping_status.eq("provisional_pending_verification").sum()), len(station_map),
        "all selected assignments remain provisional", "data/processed/integration/hospital_station_mapping.csv")
    pd.DataFrame(quality).to_csv(OUT / "data_quality_summary.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(sources)[["dataset", "records", "file_size_bytes"]].to_string(index=False))
    print("ED missing/invalid:", missing)
    print("Air stations:", len(station_catalogue), "without valid coordinates:", int(station_catalogue.valid_coordinate_records.eq(0).sum()))


if __name__ == "__main__": main()

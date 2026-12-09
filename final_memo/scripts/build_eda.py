"""Build executive EDA with the frozen 2022-2023 hospital-specific P90.

Run from the repository root: .venv/Scripts/python.exe final_memo/scripts/build_eda.py
No notebooks, models, or original data are changed.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "final_memo"
FIG = OUT / "figures"
TAB = OUT / "tables"
ANN = OUT / "annexes" / "eda_original"
NAVY, LIGHT, GREY = "#254B70", "#A9C6DF", "#667085"


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(FIG / f"{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.svg", facecolor="white", bbox_inches="tight")
    plt.close(fig)


def style(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    for side in ["top", "right", "left"]: ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#D0D5DD")
    ax.tick_params(axis="both", length=0, labelcolor=GREY, labelsize=8)
    ax.grid(axis="y", color="#E9EEF2", linewidth=.8)
    ax.set_axisbelow(True)


def weekday(ax: plt.Axes, table: pd.DataFrame, compact: bool = False) -> None:
    style(ax)
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    vals = table.prevalence_pct.to_numpy()
    bars = ax.bar(labels, vals, color=[NAVY if i == 0 else LIGHT for i in range(7)], width=.67)
    ax.set_ylim(0, 38)
    ax.set_yticks([0, 10, 20, 30], ["0%", "10%", "20%", "30%"])
    ax.set_ylabel("High-demand days", color=GREY, fontsize=8)
    ax.set_title("By weekday · 2022–2025", loc="left", color=NAVY, fontsize=11, weight="bold", pad=10)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x()+bar.get_width()/2, v+1, f"{v:.1f}%", ha="center", va="bottom",
                color=NAVY, fontsize=7 if compact else 8)


def annual(ax: plt.Axes, table: pd.DataFrame, compact: bool = False) -> None:
    style(ax)
    x = table.year.to_numpy(); y = table.prevalence_pct.to_numpy()
    ax.plot(x, y, color=NAVY, lw=2.2, marker="o", markersize=6, zorder=3)
    ax.fill_between(x, y, 0, color=LIGHT, alpha=.30)
    ax.set_xlim(2021.8, 2025.2); ax.set_ylim(0, 29)
    ax.set_xticks(x, [str(a) for a in x])
    ax.set_yticks([0, 10, 20], ["0%", "10%", "20%"])
    ax.set_ylabel("High-demand days", color=GREY, fontsize=8)
    ax.set_title("By year · 2022–2025", loc="left", color=NAVY, fontsize=11, weight="bold", pad=10)
    for xx, yy in zip(x, y):
        ax.annotate(f"{yy:.1f}%", (xx, yy), xytext=(0, 8), textcoords="offset points",
                    ha="center", color=NAVY, fontsize=8 if compact else 9)


def main() -> None:
    for directory in [FIG, TAB, ANN]: directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    daily_path = ROOT / "data/processed/hospital_daily_2022_2025.csv"
    p90_path = ROOT / "data/processed/modeling/hospital_thresholds.csv"
    daily = pd.read_csv(daily_path, sep=";", encoding="utf-8-sig", parse_dates=["date"])
    p90 = pd.read_csv(p90_path, sep=";", encoding="utf-8-sig").set_index("Hospital").historical_p90
    assert len(daily) == 20_454 and daily.Hospital.nunique() == len(p90) == 14
    daily["high_demand"] = daily.daily_visits.gt(daily.Hospital.map(p90)).astype(int)
    daily["weekday_index"] = daily.date.dt.dayofweek
    daily["year"] = daily.date.dt.year
    week = daily.groupby("weekday_index").high_demand.agg(["sum", "count"]).reindex(range(7)).reset_index()
    week.columns = ["weekday_index", "high_demand_days", "hospital_days"]
    week["weekday"] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    week["prevalence_pct"] = 100 * week.high_demand_days / week.hospital_days
    week["period"] = "2022-01-01/2025-12-31"
    week["target_definition"] = "daily_visits > hospital-specific P90 fitted on 2022-2023"
    week["source"] = "data/processed/hospital_daily_2022_2025.csv; data/processed/modeling/hospital_thresholds.csv"
    week.to_csv(TAB / "eda_weekday_prevalence.csv", index=False, encoding="utf-8-sig")
    annual_data = daily.groupby("year").agg(high_demand_days=("high_demand", "sum"), hospital_days=("high_demand", "size"),
                                             attendance_records=("daily_visits", "sum")).reset_index()
    annual_data["prevalence_pct"] = 100 * annual_data.high_demand_days / annual_data.hospital_days
    annual_data["target_definition"] = week.target_definition.iloc[0]
    annual_data["source"] = week.source.iloc[0]
    annual_data.to_csv(TAB / "eda_annual_demand_drift.csv", index=False, encoding="utf-8-sig")
    assert int(annual_data.loc[annual_data.year.eq(2025), "high_demand_days"].iloc[0]) == 1211
    assert int(annual_data.loc[annual_data.year.isin([2022, 2023]), "high_demand_days"].sum()) == 1001

    fig, ax = plt.subplots(figsize=(7.4, 3.8)); weekday(ax, week)
    fig.text(.01, .01, "Frozen hospital P90 (2022–2023) · 20,454 hospital-days", fontsize=7.5, color=GREY)
    fig.subplots_adjust(left=.10, right=.98, bottom=.16, top=.86)
    save(fig, "eda_weekday_prevalence")
    fig, ax = plt.subplots(figsize=(7.4, 3.8)); annual(ax, annual_data)
    fig.text(.01, .01, "Fixed 2022–2023 P90 applied to every year · 14 hospitals", fontsize=7.5, color=GREY)
    fig.subplots_adjust(left=.10, right=.98, bottom=.16, top=.86)
    save(fig, "eda_annual_demand_drift")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.05), gridspec_kw={"wspace": .32})
    weekday(axes[0], week, compact=True); annual(axes[1], annual_data, compact=True)
    fig.text(.04, .015, "High demand: visits > each hospital's fixed 2022–2023 P90 · 14 hospitals",
             color=GREY, fontsize=7)
    fig.subplots_adjust(left=.08, right=.99, top=.83, bottom=.19)
    save(fig, "eda_executive_summary")

    # Preserve the project's additional EDA verbatim, with a manifest that records
    # different definitions where applicable. These are copies, not regenerated data.
    originals = [
        ("figures/01_data_understanding_preparation/triage_distribution.png", "Triage distribution"),
        ("figures/01_data_understanding_preparation/monthly_demand_heatmap.png", "Seasonality: mean visits"),
        ("figures/01_data_understanding_preparation/weekly_demand_pattern.png", "Weekday demand volume"),
        ("figures/01_data_understanding_preparation/high_demand_weekday.png", "DESCRIPTIVE full-period P90; not the frozen target"),
        ("figures/01_data_understanding_preparation/air_quality_temporal_patterns.png", "Air-quality seasonality"),
        ("figures/01_data_understanding_preparation/environmental_high_demand_comparison.png", "Environmental association, retrospective"),
        ("figures/01_data_understanding_preparation/environmental_hospital_correlations.png", "Hospital-level environmental association"),
        ("data/processed/eda/triage_distribution.csv", "Triage counts"),
        ("data/processed/eda/monthly_demand.csv", "Monthly mean demand"),
        ("data/processed/eda/weekly_demand.csv", "Weekday demand volume"),
        ("data/processed/eda/high_demand_weekday.csv", "DESCRIPTIVE full-period P90; not the frozen target"),
        ("data/processed/environmental_analysis/environmental_coverage.csv", "Environmental coverage"),
        ("data/processed/environmental_analysis/adjusted_associations.csv", "Training-era adjusted associations"),
        ("data/processed/environmental_analysis/hospital_correlations.csv", "Hospital correlations"),
        ("data/processed/environmental_analysis/high_demand_pollution_comparison.csv", "Pollution and high demand"),
    ]
    rows = []
    for rel, description in originals:
        src = ROOT / rel
        assert src.exists(), rel
        dst = ANN / src.name
        shutil.copy2(src, dst)
        rows.append({"original_source": rel, "annex_copy": dst.relative_to(ROOT).as_posix(), "description": description})
    with (ANN / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    print(week[["weekday", "high_demand_days", "hospital_days", "prevalence_pct"]].to_string(index=False))
    print(annual_data[["year", "high_demand_days", "hospital_days", "prevalence_pct"]].to_string(index=False))


if __name__ == "__main__": main()

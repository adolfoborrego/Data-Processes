"""Draw the WP4 retrospective/proposed operational workflow (PNG 300 DPI + SVG)."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "figures"
OUT.mkdir(exist_ok=True)
NAVY, MID, LIGHT, GREY, GREEN = "#254B70", "#3975A9", "#A9C6DF", "#667085", "#2E7D5B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.facecolor": "white", "figure.facecolor": "white"})
fig, ax = plt.subplots(figsize=(11.8, 2.8))
ax.set_xlim(0, 12); ax.set_ylim(0, 3); ax.axis("off")
stages = [
    (0.25, "Historical data\nED + registry + air", "Existing CSVs"),
    (2.65, "Quality checks\n& hospital-day ETL", "Existing notebooks"),
    (5.05, "Frozen model\n& threshold 0.55", "Existing artefacts"),
    (7.45, "Human review\n& demo notes", "Local prototype"),
    (9.85, "Performance\nmonitoring", "Retrospective view"),
]
for x, label, status in stages:
    box = FancyBboxPatch((x, 1.15), 1.93, 1.07, boxstyle="round,pad=0.07,rounding_size=0.08",
                         linewidth=1.5, edgecolor=NAVY, facecolor="#F3F7FA")
    ax.add_patch(box)
    ax.text(x + .965, 1.77, label, ha="center", va="center", color=NAVY,
            fontsize=9.6, weight="bold", linespacing=1.35)
    ax.text(x + .965, .86, status, ha="center", va="center", color=GREY, fontsize=8.5)
for x in [2.26, 4.66, 7.06, 9.46]:
    ax.add_patch(FancyArrowPatch((x, 1.68), (x + .34, 1.68), arrowstyle="-|>",
                                 mutation_scale=15, color=MID, linewidth=1.6))
ax.text(.25, 2.63, "Operational decision-support workflow", color=NAVY, fontsize=14, weight="bold")
ax.text(.25, .31, "Prototype reads saved 2025 predictions; live ingestion, scheduling and notifications remain proposed.",
        color=GREY, fontsize=8.8)
fig.savefig(OUT / "operational_workflow.png", dpi=300, bbox_inches="tight", facecolor="white")
fig.savefig(OUT / "operational_workflow.svg", bbox_inches="tight", facecolor="white")
plt.close(fig)

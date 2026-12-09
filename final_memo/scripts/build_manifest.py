"""Inventory every final_memo file and recommend its memo placement."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "final_memo_manifest.md"

ANNEX_DOCS = {
    "annex_a_extended_eda.md": "Annex A",
    "annex_b_data_dictionary_model.md": "Annex B",
    "annex_c_architecture_engineering.md": "Annex C",
    "annex_d_features_model_development.md": "Annex D",
    "annex_e_evaluation_uncertainty.md": "Annex E",
    "annex_f_explainability.md": "Annex F",
    "annex_g_cost_sensitivity.md": "Annex G",
    "annex_h_supporting_code.md": "Annex H",
    "annex_i_prototype.md": "Annex I",
}
MAIN = {
    "figures/eda_executive_summary.png": "Main memo — EDA",
    "figures/chronological_validation.png": "Main memo — model protocol",
    "figures/confusion_matrix_2025.png": "Main memo — evaluation",
    "figures/weighted_error_4_to_1.png": "Main memo — business impact",
    "tables/candidate_models_compact.csv": "Main memo — candidate table",
    "tables/baseline_comparison_compact.csv": "Main memo — baseline table",
}


def placement(rel: str) -> str:
    if rel in MAIN:
        return MAIN[rel]
    path = Path(rel)
    name = path.name
    stem = path.stem.lower()
    if rel == "README.md":
        return "Package guide — not inserted"
    if rel == "final_memo_manifest.md":
        return "Package inventory — not inserted"
    if rel == "executive_summary_facts.md":
        return "Executive Summary drafting sheet"
    if rel == "final_consistency_check.md":
        return "Editorial consistency check"
    if rel == "references.md":
        return "References section"
    if rel in {"verification_report.md", "memo_results.md", "data_science_results.md"}:
        return "Audit / drafting support — Annex H"
    if rel in {"exploitation_summary.md", "prototype_readme.md"}:
        return "Annex I"
    if rel.startswith("scripts/"):
        return "Annex H — supporting code"
    if rel.startswith("prototype/"):
        return "Annex I — local demo code"
    if rel.startswith("annexes/eda_original/"):
        return "Annex A — original EDA"
    if rel.startswith("annexes/"):
        if name in ANNEX_DOCS:
            return ANNEX_DOCS[name]
        if name == "eda_summary.md":
            return "Annex A"
        if name == "data_dictionary.csv":
            return "Annex B"
        if name == "engineering_summary.md":
            return "Annex C"
        if name == "candidate_models_full.csv":
            return "Annex D"
        if name == "baseline_comparison_full.csv":
            return "Annex E"
        if name == "grouped_permutation_importance.csv":
            return "Annex F"
        if name == "cost_break_even_analysis.md":
            return "Annex G"
        return "Annex H — machine-readable audit"
    if rel.startswith("tables/"):
        if stem.startswith("eda_"):
            return "Annex A"
        if stem in {"dataset_summary", "data_sources_summary", "data_quality_summary"}:
            return "Annex C"
        if stem in {"feature_inventory", "model_candidate_metrics"}:
            return "Annex D"
        if stem in {"baseline_metrics", "monthly_performance", "hospital_performance"}:
            return "Annex E"
        if stem == "local_shap_contributions":
            return "Annex F"
        if stem in {"cost_sensitivity", "cost_cap_comparison_4to1", "weighted_error_reductions", "kpi_impact"}:
            return "Annex G"
        return "Annex H — supporting table"
    if rel.startswith("figures/"):
        if stem.startswith("eda_"):
            return "Annex A" if path.suffix == ".png" else "Annex A — vector alternate"
        if stem == "data_model":
            return "Annex B" if path.suffix == ".png" else "Annex B — vector alternate"
        if stem == "architecture_diagram":
            return "Annex C" if path.suffix == ".png" else "Annex C — vector alternate"
        if stem == "chronological_validation":
            return "Annex D — vector alternate" if path.suffix == ".svg" else "Annex D"
        if stem.startswith(("confusion_", "recall_", "metric_confidence", "paired_recall")):
            return "Annex E" if path.suffix == ".png" else "Annex E — vector alternate"
        if stem.startswith(("global_permutation", "local_shap")):
            return "Annex F" if path.suffix == ".png" else "Annex F — vector alternate"
        if stem.startswith(("cost_sensitivity", "weighted_error")):
            return "Annex G" if path.suffix == ".png" else "Annex G — vector alternate"
        if stem in {"network_overview", "hospital_detail", "operational_review", "model_monitoring", "operational_workflow"}:
            return "Annex I" if path.suffix == ".png" else "Annex I — vector alternate"
        return "Annex H — visual QA only"
    return "Annex H — supporting material"


def main() -> None:
    files = sorted({p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()
                    and "__pycache__" not in p.parts} | {OUTPUT.name})
    groups: dict[str, list[str]] = defaultdict(list)
    for rel in files:
        groups[placement(rel)].append(rel)
    order = ["Main memo", "Executive Summary", "References", "Annex A", "Annex B", "Annex C",
             "Annex D", "Annex E", "Annex F", "Annex G", "Annex H", "Annex I",
             "Audit", "Editorial", "Package"]
    sort_key = lambda k: next((i for i, prefix in enumerate(order) if k.startswith(prefix)), 99)
    lines = ["# Final Executive Memo manifest", "",
             f"This inventory lists **all {len(files)} files** currently under `final_memo/`. "
             "Paths are relative to this manifest. Recommended placement is editorial: annexes, code and "
             "references fall outside the 20-page main-memo limit. SVGs are vector alternatives to the PNG, "
             "not additional figures. Original project data and notebooks remain outside this package.", "",
             "The main memo should use only compact exhibits; the [README](README.md) suggests a 20-page budget. "
             "A file marked drafting or QA support is not intended for direct insertion.", ""]
    for location in sorted(groups, key=lambda x: (sort_key(x), x)):
        lines += [f"## {location}", "", "| File | Format | Recommended location |", "|---|---|---|"]
        for rel in groups[location]:
            lines.append(f"| [{rel}]({rel}) | {Path(rel).suffix.lstrip('.') or 'file'} | {location} |")
        lines.append("")
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()

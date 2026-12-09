# References and data-source provenance

## Project documents actually present

1. Group 5. *Hospital Emergency Demand Forecasting in Castilla y León — Data Processes, WP1 Report.* Repository file: [WP1-Report.pdf](../docs/WP1/WP1-Report.pdf). Business problem, target and original baselines. No publication venue, DOI or external URL is supplied in the report.
2. *WP2 — Data Engineering.* Repository file: [WP2-Report.pdf](../docs/WP2/WP2-Report.pdf). Source descriptions, proposed architecture, logical tables and quality constraints. An author list, publication venue, DOI and external URL are not supplied in the report.
3. *Hospital Emergency Demand Forecasting in Castilla y León — WP3 Report.* Repository files: [WP3-Report.md](../docs/WP3/WP3-Report.md) and [WP3-Report-v2.pdf](../docs/WP3/WP3-Report-v2.pdf). Frozen model development, evaluation, explainability, business scenarios and recommendation. The repository also contains [WP3-Report.pdf](../docs/WP3/WP3-Report.pdf) and the [WP3 presentation](../docs/WP3/WP3-Presentation.pdf); see the verified 73.29% versus presentation 73.39% discrepancy in [the consistency check](final_consistency_check.md). An author list, publication venue, DOI and external URL are not supplied.
4. Project notebooks [00–06](../notebooks/01_data_understanding_preparation/) and [07–11](../notebooks/02_modeling_evaluation/) and their saved artefacts under [data/processed](../data/processed/) are the executable evidence. The root [README](../README.md) records the project's code-repository clone URL, but it does not supply a bibliographic data-source citation.

## Supplied datasets and source descriptions

| Supplied project file | Source as described in WP2 | Granularity | Citation limit |
|---|---|---|---|
| [urgencias_2022_2023.csv](../data/raw/urgencias_2022_2023.csv) and [urgencias_2024_2025.csv](../data/raw/urgencias_2024_2025.csv) | Sacyl emergency-department attendance extract | One recorded attendance | No public dataset URL, licence or extract identifier in the repository |
| [calidad_aire_1997_2025.csv](../data/raw/calidad_aire_1997_2025.csv) | Castilla y León air-quality monitoring data as described by WP2 | Station record/day in supplied file | No source URL, licence or station publication timestamp supplied |
| [registro_centros_sanitarios.csv](../data/raw/registro_centros_sanitarios.csv) | Castilla y León healthcare facilities registry as described by WP2 | Facility record | No source URL or licence supplied; hospital mapping remains pending manual review |

These are **internal provenance descriptions**, not independently verified ownership/licence claims. The reports and notebook Markdown contain no formal bibliography or external data-source URLs to reproduce. WP2 and WP3 mention AEMET weather, Copernicus CAMS, respiratory surveillance and other potential sources as **future proposals**; none supplied an integrated dataset or a verified citation for this analysis. No external article, DOI, author list, URL or access date has been invented. Ask the data owners for official dataset titles, publication URLs, licences and extract metadata before a public-facing reference list is finalized.

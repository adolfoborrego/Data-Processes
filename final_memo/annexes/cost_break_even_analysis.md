# Cost sensitivity and break-even analysis

**Population:** the same 5,110 hospital-days in the independent 2025 test, including 1,211 actual high-demand days. **Decision rule:** frozen Random Forest probability `>= 0.55`. All four strategies use their original saved decisions. Source: `data/processed/modeling/evaluation/test_predictions.csv`, `data/processed/baseline/test_predictions.csv`, `data/processed/modeling/business/cost_sensitivity.csv`, and `data/processed/modeling/business/break_even_conditions.csv`. Reproducible calculation: `final_memo/scripts/build_data_science_chapter.py`; output: `final_memo/tables/cost_sensitivity.csv`.

Weighted error is `r × FN + FP`, where `r` is the hypothetical weight of a missed high-demand day relative to a false alert. These are **hypothetical error units, not euros or measured financial benefits**. The decisions and confusion counts stay fixed as `r` changes; no threshold is re-optimized.

| Strategy | FN | FP | Alert rate | r=1 | r=2 | r=4 | r=8 | Eligible at hypothetical alert cap <=35%? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Random Forest | 718 | 509 | 19.61% | 1,227 | 1,945 | **3,381** | 6,253 | Yes |
| Always Alert | 0 | 3,899 | 100.00% | 3,899 | 3,899 | 3,899 | **3,899** | No |
| Monday Alert | 866 | 383 | 14.25% | 1,249 | 2,115 | 3,847 | 7,311 | Yes |
| Historical Demand (Lag-2) | 817 | 821 | 23.78% | 1,638 | 2,455 | 4,089 | 7,357 | Yes |

At the primary 4:1 ratio, the Random Forest reduces weighted error by 518 units (13.29%) versus Always Alert, 466 units (12.11%) versus Monday Alert, and 708 units (17.31%) versus Historical Demand. The last comparison is the reported 17.3% reduction. Source counts: `data/processed/modeling/evaluation/baseline_comparison.csv`; independently recalculated in `final_memo/annexes/baseline_comparison_full.csv` and `final_memo/tables/weighted_error_reductions.csv`.

## Break-even points

For two strategies, equality occurs when `r × (FN_RF − FN_baseline) + (FP_RF − FP_baseline) = 0`. The algebra verifies the values in `data/processed/modeling/business/break_even_conditions.csv`:

| Random Forest versus | Difference in weighted error, RF minus baseline | Nonnegative break-even ratio | Interpretation |
|---|---|---:|---|
| Always Alert | `718r − 3390` | 4.721448 | RF has fewer weighted errors below this ratio; Always Alert above it, without the alert cap. |
| Monday Alert | `126 − 148r` | 0.851351 | RF has fewer weighted errors above this ratio. |
| Historical Demand (Lag-2) | `−312 − 99r` | None | RF has fewer weighted errors for every nonnegative ratio. |

Under the **hypothetical** alert cap of <=35%, Always Alert is ineligible. Random Forest has the lowest weighted error among eligible strategies at each reported ratio (1, 2, 4 and 8). At `r=8`, Always Alert has the lowest unrestricted weighted error, but its 100% alert rate exceeds that cap. An alert cap is an operational assumption here; the repository does not establish financial costs or an observed capacity constraint.

**Figure sources:** `final_memo/figures/weighted_error_4_to_1.png` and `cost_sensitivity.png` use the recalculated table above; the corresponding SVGs are in the same folder.

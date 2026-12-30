# Contact forecasts, coding and replay

Run the commands below from the repository root. Use the three unmodified files in the [contact data instructions](../../docs/data.md#contact-data). Choose an empty or new output directory.

```bash
python -m pip install -e '.[analysis]' 'pandas>=2.2,<3' 'matplotlib>=3.8'
python reproduction/contacts/run.py --data data --out results/contacts --runs 512
python reproduction/contacts/verify.py results/contacts
```

For a shorter run, omit `--runs 512` to skip the school epidemic simulations and their figures. Use `--no-plots` to skip all figure rendering. The driver works in a temporary directory and exports summaries, checks and plots. It reuses the school preprocessing, point comparisons, coding and simulation kernels in [CODE/school](../../CODE/school). The [reference](reference) tables contain aggregate outputs from the 512-replicate configuration. Verification compares the selected summaries with absolute and relative tolerances of 1e-8. Simulation results can vary across numerical environments.

## Output map

| Paper | Files in the output directory |
| --- | --- |
| Tables S13–S15 | `school/empirical_results.json` contains school retention by class relation and order, scores by test date, replay and the 20-second sensitivity analysis. Multiply normalized duration errors by 300 for seconds and prevalence distances by 100 for percentage points. |
| Table S16 | `matched/scores.csv`, `paired.csv`, `paired_blocks.csv` and `decomposition.csv` give forecast errors in seconds, Brier scores, time-block contrasts and contributions to the gain. `saturation.csv`, `conditional_positive_duration.csv` and `continued_contact.csv` give results for selected contact histories. |
| Tables S18–S19 | `school/point_days.csv`, `point_summary.csv` and `conditional_codes.csv` compare point predictions and conditional coding for the 1,608 training groups of size three or larger. |
| Tables S20–S21 | `matched/params.csv`, `scores.csv`, `days.csv`, `description_lengths.csv` and `code_params.csv` compare memory budgets and the two coefficient fits. `school/budget_replay.csv` gives peak distances in percentage points for four memory rules across 18 school settings. |
| Tables S22–S23 | `ward/role_matching.csv`, `role_pairs.csv`, `mechanism.csv` and `mechanism_mc_check.csv` give role-pair structure, 32 relabelings and the 32,768-path variance check. |
| Tables S24–S26 | `ward/forecast_scores.csv`, `forecast_blocks.csv`, `block_coverage.csv` and `endpoint_routing_*.csv` give duration and partner scores, including seven consecutive test blocks. |
| Figures | `plots/` contains Fig. 8a–g and Figs. S59–S63, S65 and S67. Panels S67b and S67a show the ward comparisons in Fig. 8f and 8g. Plot typography and panel layout can differ from the typeset figures. |

School training covers December 2–4 and evaluation covers December 5–6. The school `catalog` includes all 7,818 groups, with zero forecasts for the 1,929 absent in training. The `seen` subset covers the 5,889 training groups. The ward comparison uses 320 groups observed in the first 576 windows. All matched forecasts score the duration in a single five-minute window at leads of 5, 15 and 30 minutes.

M0 draws independently. M1, M2 and M20 fit a common coefficient, two order-specific coefficients and 20 class-by-order coefficients, respectively. The occurrence control (`occ`) shares the retention rule of M20 at school and M1 in the ward. On retention after positive contact it draws from the group's positive training distribution. The driver checks equality of occurrence probabilities and compares the conditional codes with the separate higher-order implementation. A positive paired difference means that the second model has lower CRPS.

## Data attribution

The SocioPatterns collaboration provides the [high school records](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/) ([Mastrandrea, Fournet and Barrat, 2015](https://doi.org/10.1371/journal.pone.0136497)) and [Lyon hospital records](https://sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/) ([Vanhems et al., 2013](https://doi.org/10.1371/journal.pone.0073970)). The reference tables summarize group reconstructions, aggregated durations, predictions and simulations derived from those records. Use the source datasets and these derived tables under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Keep the input data local.

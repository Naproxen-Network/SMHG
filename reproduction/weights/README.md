# Weight variance, memory and activation

Run these commands from the repository root. Each command creates a new directory and puts results under its `weights/` subdirectory. Existing directories are rejected to protect the reference data.

```sh
# Render the panels from the archived estimates.
python reproduction/weights/run.py --plots-only --out results/weight_plots

# Recompute the estimates and paired intervals from the stored simulations.
python reproduction/weights/run.py --out results/weight_checks

# Generate new runs with the published parameters and seeds, then analyze them.
python reproduction/weights/run.py --simulate --out results/weight_runs
```

The analysis uses NumPy, SciPy, pandas, Numba and Matplotlib. The reference environment used NumPy 2.0.2, SciPy 1.13.1, pandas 2.3.3, Numba 0.60.0 and Matplotlib 3.9.4. Fresh quasi-stationary simulations also require a C++17 compiler. Set `CXX` to a compiler executable if needed. The standard library implementation of random sampling can affect individual trajectories. The analysis uses the archived moments to preserve the original Monte Carlo sample across platforms.

## Experiments and outputs

| Figure or table | Calculation | Numerical output in the working copy |
| --- | --- | --- |
| Fig. 7a,b,i–p and Figs. S10–S11, Tables S6–S7 | `distributions.py` draws four families at the nominal mean. `calibrated_families.py` matches their means after clipping. `plot.py` evaluates the one-group activation deficit using the Beta Laplace transform. | `si_distribution_data.json`, `calibrated_families.json` |
| Fig. 7c, Table S8 | `dense_phase.py` computes 63 shifts from the same constant-strength reference. The 15 overlapping conditions must exactly match the initial scan. | `dense_phase.json` |
| Tables S9–S10 | `phase.py` records 2% crossings, isolated-group predictions and five paired outcomes. `linear_response.py` uses 64 paths per condition for network growth. `confirmation.py` repeats four selected conditions with 1,024 new pairs. | `phase_results.json`, `linear_response.json`, `confirmation.json` |
| Fig. 7g and Fig. S64a–c,i | `checks/repeat_map.py` repeats the full grid using independent seeds. The network growth prediction is calibrated at the original constant crossing. | `checks/grid_repeat.csv`, `checks/grid_agreement.json`, `linear_response_dense.json` |
| Fig. 7e,f and Fig. S64d,e,g,h | `transition/qs_kernel.cpp` restores both node activity and the weight environment from a reservoir. Fixed-graph runs resample whole trajectories. Graph ensembles resample whole topologies. | `transition/fig7_fixed/`, `transition/fig7_multisize/`, including `summary.json` and `curves.csv` |
| Fig. S12 and Table S11 | `feedback/new_runs.py` computes weight enrichment and the conditional expected activation increment on a fixed node state. `feedback/summarize.py` estimates intervals using paired resampling. | `feedback/summary.csv`, `feedback/time_bins.csv`, `feedback/correlations.csv`, `feedback/independent_axes.csv` |
| Additional controls | `checks/check_memory.py` and `checks/exact_layer_budget.py` each use 512 pairs. `feedback/reactivation.py` disables immediate reactivation. | `checks/crossings.csv`, `checks/primary_contrasts.csv`, `checks/exact_budget.csv`, `feedback/reactivation.csv` |
| Mean and alignment controls | `exp_matched_mean_dynamics.py` uses 96 pairs on synthetic and Senate networks and one permutation of the Senate alignment. | `matched_mean_dynamics.json` |

The script draws individual panels from the analysis outputs. See [six-network controls](../six_networks/) for Fig. 7d, [interlayer transfer](../transfer/) for Fig. 7h, and [synchronization](../synchronization/) for Fig. S64f,j.

## How to read the archives

- In the 200-node experiment the topology seed is 99. The nominal family scan uses five trajectories per rate, the two-dimensional scan uses three per cell and the calibrated scan uses 160 pairs per rate. The simulations clip Gamma, lognormal and normal variates. The density panel illustrates the continuous reference laws. The one-dimensional onset level is 2% and the two-dimensional contour uses 5%.
- The main and repeated 63-cell scans use 256 trajectories each. Their phase arrays are indexed by replicate, condition and transmission rate, with the deterministic reference first. The 7 concentrations and 9 retention probabilities are listed in `dense_phase.py`. The two scans use distinct master seeds 654192 and 67231859. Their shift correlation is about 0.9401.
- `feedback/events.npz` contains fixed-state diagnostics for those two cohorts. The reanalysis compares 96,768 late prevalence values to the original trajectories. `feedback/new_runs.npz` contains a separate 1,024-pair analysis with simulation seed 12260497. Its first three axes are replicate, concentration and memory. For Table S11, select cohort `new`, window `all`, transmission rate 0.135, concentration 1.4 and memory 0, 3 or infinity. The onset uses all 15 rates.
- **Table S11 interval.** Resampling the 1,024 pairs 5,000 times with seed 1961417 gives a finite-memory crossing of 0.12813 and a 95% interval of [0.12734, 0.12901]. The upper limit printed in the original table is 0.12893. The supplied analysis preserves the estimate and interval calculated from the archived pairs.
- The 288 files in `transition/trajectories.zip` store first and second count moments and rescue counts by rate, protocol and half-window. They include 64 coarse and 64 fine fixed-graph runs, 72 trajectories across 24 graphs with 200 or 400 nodes and two fixed-budget ensembles of 48 and 40 trajectories at sizes 150 and 300. The estimator computes susceptibility within each trajectory before averaging. The peak is the first grid maximum.

The default run compares 28 recalculated CSV and JSON summaries to the archived results. The nominal scans and 96-pair alignment study only retained aggregate results. Use `--simulate` to recompute these two experiments from their seeds. Scripts invoked individually write beside their own inputs, so run them only inside a working copy.

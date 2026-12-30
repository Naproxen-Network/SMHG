# Synchronization and early interlayer transfer

Run commands from the repository root. Use Python with NumPy, SciPy, Numba, Matplotlib and NetworkX. The separate crossing scan also requires the installed `smhg` package. The [reference directory](reference/) contains numerical results. The commands below write new files under `results/` and leave those reference files unchanged.

## Check the results and draw the panels

```sh
python reproduction/synchronization/verify.py
python reproduction/synchronization/figures.py
```

The check recalculates the four crossing estimates on each of 17 networks, the sample means and variances in Table S12, the refinement statistics and crossing intervals in Fig. S64f,j, and the topology bootstrap in Sec. S12.1. It reads the archived arrays. The second command integrates the four Senate snapshots and plots the remaining panels from the archived summaries. It produces 13 PDFs under `results/synchronization/figures/`. The S64 PDF contains only the two synchronization panels. Layouts and fonts may vary.

| Paper location | Data in reference/ | Calculation |
| --- | --- | --- |
| Fig. 5 | Senate crossings in kuramoto_all.json | Reintegrate four trajectories with seed 42 at step 0.05 through time 10. Each panel shows terminal phases and coherence averaged over the last quarter. |
| Fig. 6 | kuramoto_all.json | Four coupling scans and time series near the SMHG crossing. The lower row displays the second half of 40 independent trajectories, with the pointwise mean and 10th–90th percentiles. |
| Fig. S8 and synchronization in Table S4 | kuramoto_synthetic.json | Synthetic SMHG, BA, WS and ER networks, with 12 runs at each of 40 couplings. |
| Figs. S50–S58 | kuramoto_all.json | Nine additional network scans, in the order given by SI_NETWORKS in sweep.py. |
| Table S12 | kuramoto_renewal.json and table_s12.csv | Four step sizes at fixed coupling, with 96 paired realizations. |
| Fig. S64f | replicates.csv, summary.csv and design_and_contrasts.json | Independent 128-pair check. Panel f uses the finest step, 0.00625. |
| Fig. S64j | crossing_replicates.npz and crossing_summary.csv | Unsmoothed crossings on the six-coupling grid and paired shifts relative to constant weights. |
| Sec. S12.1 | connector_runs.npz and connector.csv | Mean activity in layer 2 during the first 40 updates, with uncertainty from 6,000 paired topology resamples. |

## Regenerate the simulations

```sh
python reproduction/synchronization/sweep.py main
python reproduction/synchronization/sweep.py synthetic
python reproduction/synchronization/renewal.py
python reproduction/synchronization/renewal.py --fine
python reproduction/synchronization/connector.py
python CODE/experiments/kuramoto/run.py --out results/synchronization
python reproduction/synchronization/verify.py --runs results/synchronization
```

The optional `--runs` argument compares recognized outputs in that directory with the reference values and prints the checks performed. To draw a fresh main scan, use `python reproduction/synchronization/figures.py --data results/synchronization --only main`.

The [Senate incidence archive](../../CODE/data/congress.npz) provides all 315 committees and the 400 bills selected for synchronization. The fixed-coupling runs use the Senate SMHG crossing in the archived scan, 3.6330771126390404. Each pair shares initial phases and natural frequencies. Unit-time renewal reuses the same weight sequence across resolutions. The terminal distance is the root mean square chordal distance between phase vectors. Late coherence is sampled every 0.1 time unit over [7,10). The additional six-coupling scan uses a separate seed and a paired bootstrap with 5,000 draws. The [late-activity transfer experiment](../../CODE/experiments/connectors/) for Fig. S66 uses a different observation window and sample size from Sec. S12.1.

## Additional network inputs

The main and synthetic suites above run with the repository inputs. For the full 13-network scan, the three externally sourced multiplex inputs must also be prepared under `reproduction/inputs/data/multiplex_hgx/`. See [the multiplex loader](../core/multiplex_hgx_loader.py) for the source conventions. Use the high-school contact file under `hs/`, the two labeled hyperedge files in `mag10/cat-edge-MAG-10/` and the eight genre directories under `imdb/layers/`. Use the source providers’ terms of access. The two-layer school reconstruction and the five-day measured HS network are separate inputs.

```sh
python reproduction/synchronization/sweep.py all --out results/all_networks
python reproduction/synchronization/verify.py --runs results/all_networks
python reproduction/synchronization/figures.py --data results/all_networks --only supplement
```

To select networks independently, use `python reproduction/synchronization/sweep.py network --network "U.S. House" --network "BBC Pandemic" --out results/selected`. Each invocation writes the selected networks to a single kuramoto_all.json. Use separate output directories to keep different selections.

The four-representation scans store per-coupling means and standard deviations. The SMHG band uses 1.5 standard deviations on each side of the mean. The crossing uses the first upward passage through 0.3 after three-point smoothing, with linear interpolation and a null result if the grid ends below the threshold. The independent Fig. S64j comparison uses unsmoothed ensemble means. All crossing estimates refer to the specified finite networks and simulation horizons.

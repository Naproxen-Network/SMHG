# Reproducing the selected analyses

**[Download the Python dynamics modules](experiments/README.md)** · [Run the two-layer example](experiments/README.md#run-a-two-layer-example) · [Choose an experiment](experiments/README.md#paper-experiments)

Run commands from the [repository root](../README.md). The public entry point is [run_reproduction.py](run_reproduction.py). It runs the numerical checks below. It does not regenerate the full figure archive or reconstruct all 13 networks.

## Environment and commands

The reference environment uses Python 3.12, NumPy 2.0.2, SciPy 1.13.1, NetworkX 3.2.1 and Numba 0.60.0. In a fresh virtual environment, install the tested versions with the following command.

```bash
python -m pip install '.[analysis]' numpy==2.0.2 scipy==1.13.1 networkx==3.2.1 numba==0.60.0
```

| Command | Output under `results/` |
| --- | --- |
| `python CODE/run_reproduction.py` | `demo.json`, `weight_families/`, `table_s15.csv`, `sync.csv`, `memory.csv` |
| `python CODE/run_reproduction.py --dynamics quick` | A short simulation under `quick/` in each of `contagion/`, `kuramoto/`, `connectors/` and `percolation/` |
| `python CODE/run_reproduction.py --dynamics full` | The same four Python simulations at full size, directly under each experiment folder |
| `python CODE/run_reproduction.py --data data --runs 0` | Also `ward.json` and the school forecast and coding results in `school/` |
| `python CODE/run_reproduction.py --data data` | All of the above plus the school replay in `school/school.json` |

Use `--out DIR` to change the output directory. The contact analyses require the [three original files](../README.md#measured-contacts). Keep the compressed files intact. The school time conversion uses the Europe/Paris time zone. Install `tzdata` if the system lacks a time zone database.

## Simulations and paired inference

### Weight families on the Figure 7 topology

```bash
python CODE/experiments/weight_families/run.py
```

The [two scans](experiments/weight_families/) use the same network and interpolate the first 2% crossing of mean late prevalence. The original scan uses five runs at each of 22 rates. The mean-matched scan uses 160 paired runs at each of 13 rates and reports shifts from its constant-weight control. Each scan writes its own curves and thresholds under `results/weight_families/`.

### High variance on the Figure 7 topology

```bash
python CODE/memory.py
```

The simulation constructs two layers of 100 hyperedges on 200 nodes (topology seed 99). Each of 512 replicates shares the initial state and node events across rates and protocols (seed 43086193). Each stochastic weight has a Beta(0.4, 1) marginal with mean 2/7. The memory conditions retain a weight with probability exp(−0.3/m) per step for m = 1, 3 or 6. Independent redraws and frozen weights give the two endpoints.

The script interpolates the activity crossings using the final 30 of 150 steps. It computes simultaneous 95% intervals across three contrasts at each activity level using 4,000 paired bootstrap draws (seed 81390473). At 2% activity the constant, independent, m = 3 and frozen crossings round to 0.1352, 0.1371, 0.1274 and 0.1170.

### Six fixed networks and Senate synchronization

To simulate the trajectories from scratch, see the [six-network SIS protocols](experiments/contagion/) and [Senate Kuramoto experiment](experiments/kuramoto/). The commands below run just the inference on the archived arrays.

```bash
python CODE/table_s15.py
python CODE/sync.py
```

Both commands need only NumPy. They recompute estimates and intervals from paired simulation outputs. The two archives contain no contact records, individual identifiers or network memberships.

- **Table S15.** [s15_counts.npz](data/s15_counts.npz) stores counts of active node-steps over the last 50 of 200 updates, with axes network, replicate, protocol and transmission rate. The independent Beta(2, 5) comparison uses 1,792 pairs in three cohorts. The two other contrasts use 1,152 pairs in two cohorts with a fixed weight multiset in each layer. Here “IID” means a fresh permutation every step. The persistent arm retains the assignment with probability 0.9. The script resamples within cohorts 12,000 times, sharing replicate indices across rates and protocols. It uses seed components 20261202, design and network index. Shifts are multiplied by 1,000 and sample variances by 1,000,000. The adjusted percentile intervals control for six networks within each contrast. The Watts–Strogatz interval for persistence includes zero after adjustment.
- **Figure S62J.** [crossing_replicates.npz](data/crossing_replicates.npz) stores late Senate coherence for 96 paired replicates, three Euler steps, three weight protocols and six couplings. The original simulation used seed 5662718 and averaged over times 7 to 10, excluding 10. For each protocol the script interpolates the unique upward crossing of 0.3 and reports the number of bracketed pairs among 5,000 bootstrap draws (seed 5662719). At step 0.0125, the crossings are 3.6286 for the constant mean, 3.6293 for per-step redraws and 3.6277 for renewal every unit of physical time.

## Measured contacts

### High school

```bash
python CODE/school/run.py --data data --out results/school --runs 512
```

Maximal cliques in each 20-second frame define groups. The first three days supply the training data, and the last two are held out. Use `--runs 0` to skip the simulated replay.

- **Forecasts.** The five-minute continuous ranked probability score (CRPS) in `school.json` falls from 0.7620 to 0.5805 seconds with persistence. The forecast and replay use retention stratified by layer and group size. The `point_*.csv` files compare point predictors and their costs.
- **Conditional coding.** `conditional_codes.csv` and `fitted_retention.csv` compare zero, one and ten retention coefficients. The shared coefficient shortens the independent code in all nine settings. The ten-coefficient code beats the shared code only with Jeffreys smoothing at 7 bits (9,754 versus 9,793 bits).
- **Replay.** This experiment simulates spreading over observed contacts. Its reference is a model trajectory driven by measured group durations. Across 18 day, rate and seed-count combinations, the mean Wasserstein distance from the reference peak distribution falls from 2.467 to 0.981 percentage points. Six conditions also compare against 20-second resolution.

### Lyon hospital ward

```bash
python CODE/ward.py data/hospital_lyon_contacts.dat.gz
```

Within-role cliques define group durations. Cross-role contacts supply routing weights. The five-minute CRPS falls from 0.4090 to 0.3176 seconds. The full-record routing comparison reports 30-minute receiver variance. For held-out partner identity, the uniform within-role baseline scores 4.0523 bits, slightly better than the observed connector at 4.0948 bits. Lower scores indicate better predictions.

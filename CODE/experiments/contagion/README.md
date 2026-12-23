# SIS spreading · Table 2 and Table S15

After [installation](../../README.md), run one protocol from the repository root. Add `--quick` for a small run in `results/contagion/quick/` or `--jobs 1` to run one simulation task at a time. Full results go to `results/contagion/`.

```bash
python CODE/experiments/contagion/run.py
python CODE/experiments/contagion/run.py --protocol paired
python CODE/experiments/contagion/run.py --protocol s15
python CODE/table_s15.py --input results/contagion/s15_counts.npz
```

All scans start with ten active nodes and use 200 updates, recovery probability 0.3 and a 25% group quorum. The threshold is the first 2% crossing of mean activity over the last 50 steps. [The networks](networks.py) include two [Congress samples](../../../docs/data.md), a two-layer synthetic model and three-layer preferential attachment, small-world and random hypergraphs.

| Protocol | Simulation | Output |
| --- | --- | --- |
| Default | 40 runs at 50 rates. Simple pairwise SIS, first layer, static multilayer with the first layer’s total weight, and Beta(2, 5) redraws. | `curves.csv` and `thresholds.csv`. The status column marks grid endpoints. |
| `paired` | 192 pairs at 13 rates. Constant 2/7, independent redraws, 90% retention, frozen weights and a frozen layer-mean control. | `paired_counts.npz` and `paired_thresholds.csv`. The first four arms appear in Table 2. |
| `s15` | Five cohorts at 25 rates, with 1,792 independent-draw pairs and 1,152 fixed-budget pairs per network. | `s15_counts.npz` for [paired inference](../../table_s15.py). Use full cohorts for this step. |

Quick mode uses four runs at seven rates for the default scan and three replicates per cohort for the other protocols. Use these outputs to check the workflow. Only full runs reproduce the estimates.

The default seed is 1,000 times the replicate index plus the rate index. The other protocols use [paired streams](paired.py) and compile the [trajectory kernel](kernel.cpp) in a temporary directory. Set `CXX` to a C++17 compiler if `c++` is unavailable. The reference runs used Apple Clang 17 with libc++. Random draws can differ across C++ standard libraries.

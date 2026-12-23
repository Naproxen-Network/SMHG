# SIS spreading on six networks

Run from the [repository root](../../../README.md) after installation. The paired simulations compile [kernel.cpp](kernel.cpp) in a temporary directory. Set `CXX` to a C++17 compiler if `c++` is unavailable. Random draws can vary across C++ standard libraries.

```bash
python CODE/experiments/contagion/run.py --protocol representations
python CODE/experiments/contagion/run.py --protocol paired
python CODE/experiments/contagion/run.py --protocol refined
python CODE/experiments/contagion/intervals.py --input results/contagion/refined_counts.npz
```

Each run starts with ten active nodes and uses 200 updates, recovery probability 0.3 and a 25% group quorum. The onset is the first 2% crossing of mean activity over the last 50 updates.

- `representations` compares pairwise, single-layer, static multilayer and independent Beta(2, 5) weights at 50 rates with 40 runs each. It writes `curves.csv` and `thresholds.csv`.
- `paired` compares constant, independently redrawn, persistent, frozen and frozen layer-mean weights at 13 rates with 192 paired trajectories. It writes `paired_counts.npz` and `paired_thresholds.csv`.
- `refined` adds intermediate rates and runs five cohorts with independent draws or fixed weight budgets. It writes `refined_counts.npz`. The interval command resamples paired trajectories within cohorts 12,000 times and prints CSV with pointwise and Bonferroni-adjusted intervals.

The full paired and refined scans use the static multilayer crossings from `thresholds.csv` to center their grids after rescaling the group weight to 2/7. Use the same `--out` directory for all three scans (default `results/contagion`) or pass `--thresholds PATH` to select the full scan CSV.

Add `--quick` to any simulation for a demonstration under `OUT/quick/`. The representation scan uses four runs at seven rates. The other scans use eight pairs per cohort and a logarithmic grid from 0.005 to 0.9. Supplying `--thresholds` in quick mode adds these endpoints to the calibrated grid instead. For a demonstration with 200 bootstrap draws, pass `--input results/contagion/quick/refined_counts.npz` to the interval command.

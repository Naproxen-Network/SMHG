# Kuramoto synchronization

Run from the repository root after installing SMHG.

```bash
python CODE/experiments/kuramoto/run.py --out results/kuramoto
```

The simulation compares constant weights of 2/7 with independent Beta(2, 5) draws at every Euler step or every unit of physical time. Each of 96 replicates shares initial phases and frequencies across six coupling strengths, three step sizes and all three protocols on the Senate network.

The run writes replicate means to `crossing_replicates.npz`, mean coherence curves to `curves.csv` and interpolated crossings of 0.3 with paired bootstrap intervals to `crossing_summary.csv`. Add `--quick` for four replicates and 200 bootstrap draws in a separate `quick/` subdirectory.

To change the number of bootstrap draws after a run, pass its NPZ file to the interval estimator. It prints CSV to standard output.

```bash
python CODE/experiments/kuramoto/intervals.py --input results/kuramoto/crossing_replicates.npz --draws 1000
```

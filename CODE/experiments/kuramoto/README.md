# Kuramoto synchronization · Figure S62J

Run from the [repository root](../../../README.md) after installation. Add `--quick` for four replicates and 200 bootstrap draws under `results/kuramoto/quick/`.

```bash
python CODE/experiments/kuramoto/run.py
```

On the [Senate network](../../../docs/data.md), 96 replicates share initial phases and frequencies across six couplings, three Euler steps and three weight policies. Group strengths are constant at 2/7, redrawn from Beta(2, 5) every Euler step, or redrawn every unit of physical time. The last policy shares a weight path across step sizes. The simulation seed is 5662718.

Under `results/kuramoto/`, `crossing_replicates.npz` records mean coherence sampled every 0.1 time units over [7, 10). `curves.csv` averages replicates. [The paired bootstrap](../../sync.py) writes the unique upward crossing of 0.3, shifts and 95% intervals to `crossing_summary.csv`. With 5,000 draws and step 0.0125, the three point estimates are 3.6286, 3.6293 and 3.6277 in policy order.

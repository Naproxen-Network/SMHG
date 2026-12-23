# Interlayer transfer

Install the analysis dependencies and run from the repository root.

```bash
python CODE/experiments/connectors/run.py --out results/connectors
```

The simulation compares one and two partners per state while holding total transfer capacity fixed. Each layer has 60 states and 60 groups. The full run uses 16 topologies and 128 trajectories per topology. Add `--quick` for a smaller run in a separate `quick/` subdirectory.

The simulator writes trajectory averages to `onset_runs.npz` and `connector_memory_runs.npz`. NaNs mark unsampled rates. The analysis interpolates 2% mean activity over updates 151–200 and resamples topologies to estimate paired intervals. It writes transmission thresholds to `onsets.csv` and compares fresh and persistent weight assignments in `memory_contrasts.csv`.

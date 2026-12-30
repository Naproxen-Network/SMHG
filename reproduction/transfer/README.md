# Interlayer transfer

Run `python reproduction/transfer/plot.py --figure-only` from the repository root to render Fig. 7h and Fig. S66 under `reproduction/results/`. The two NPZ files contain the onset scan and the memory comparison for 16 two-layer topologies with 128 paired trajectories per topology. The analysis resamples whole topologies to estimate uncertainty in the one-partner and two-partner contrasts.

Run `python CODE/experiments/connectors/run.py --out results/connectors` to repeat the simulations. To draw from the new results, copy them into this directory in a working copy and run `python reproduction/transfer/plot.py`. This also recomputes the CSV summaries. The [early transfer experiment](../synchronization/) uses a separate 256-trajectory design.

# Interlayer transfer · Figure 7h and Figure S64

Run from the [repository root](../../../README.md) with the analysis dependencies installed. Add `--quick` for a small demonstration under `results/connectors/quick/`.

```bash
python CODE/experiments/connectors/run.py
```

[The simulation](simulation.py) generates two layers with 60 states and 60 groups each. With *m* active partners out of *d* and active group weight *w*, the probability of escaping activation is $(1-\beta)^w(1-q)^{m/d}$. Splitting the incoming log hazard equally keeps total transfer capacity fixed. A shared-state reference merges matched pairs.

The full run uses 16 topologies, 128 paired trajectories per topology, seven transfer probabilities and 6,000 paired topology resamples. Each onset interpolates 2% mean activity over updates 151–200. The two NPZ files under `results/connectors/` retain trajectory averages. NaNs mark unsampled rates.

- `onsets.csv` compares one and two partners with group weights 2/7. At *q* = 0.18 the two-partner onset is 0.07866 versus 0.08822 for one partner.
- `memory_contrasts.csv` compares fresh and 90% retained permutations of recentered Beta(0.4, 1) quantiles at *q* = 0.18. The difference between memory shifts is 0.00019 with a 95% interval of [−0.00053, 0.00082].

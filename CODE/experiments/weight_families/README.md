# Annealed weight families · Figure 7a

The four laws assign fresh hyperedge weights at every update. Both scans use the same synthetic incidence as the [memory experiment](../../memory.py), with 200 nodes, two layers of 100 groups and topology seed 99.

Run from the [repository root](../../../README.md) after installing the package. The default runs both scans. Use `--protocol original` or `--protocol paired` to select one.

```bash
python CODE/experiments/weight_families/run.py --out results/weight_families
```

| Scan | Transmission rates | Replicates per rate | Output directory |
| --- | --- | --- | --- |
| [Original](original.py) · SI §S6.3 | 22 equally spaced values from 0.005 to 0.500 | 5 | `original/` |
| [Mean-matched](paired.py) · SI §S6.5 | 13 values from 0.10 to 0.22 in steps of 0.01 | 160 paired | `paired/` |

Each trajectory starts with eight active nodes. The group activation fraction is 0.25 and the recovery probability is 0.3 per update. Each scan averages prevalence over updates 121–150 and then across replicates at each rate. Linear interpolation gives the first 2% crossing.

The original scan sets the nominal mean to 2/7 and seeds replicate `r` at grid index `j` with `1000*r + j` (zero-based). The paired scan matches the mean after clipping to [0, 1]. The [weight laws](common.py) use Beta(2, 5) directly in both scans. For Gamma, Lognormal and Normal draws the paired scan solves for the parameter that yields the target mean after clipping.

The paired scan shares starting nodes and update draws across laws and rates. Each law has its own sequence of weights shared across rates. The simulation seed is 2212017. The bootstrap resamples 3,000 sets of whole replicate curves using seed 62542.

## Output files

- `curves.csv` contains mean late prevalence at each rate. The original scan also reports the 10th and 90th percentiles across trajectories.
- `thresholds.csv` records the grid, replicate count, weight moments and crossing for each law. In the paired scan, `delta` is the crossing minus the constant-weight crossing from the same replicates. Both estimates and their 95% intervals use the original transmission-rate units. Multiply `delta_variance` by 1,000,000 for the variance units in SI Table S7.
- `paired/runs.npz` stores `beta_grid` and a 13 × 160 array of late prevalence values for each law and the constant control. The axes are transmission rate and replicate.

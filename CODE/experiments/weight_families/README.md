# Annealed weight distributions

Run from the repository root after installing SMHG.

```bash
python CODE/experiments/weight_families/run.py --out results/weight_families
```

Both scans draw new weights at each update on one synthetic network with 200 nodes and two layers. Each scan estimates the first 2% crossing of mean activity over the last 30 of 150 updates. By default both run. Use `--protocol` to select one.

- `nominal` sets the mean to 2/7 before clipping weights to [0, 1]. It uses five runs at each of 22 rates.
- `paired` matches the mean after clipping and compares each distribution with constant weights. It uses 160 paired runs at each of 13 rates and resamples whole curves 3,000 times.

Each protocol writes `curves.csv` and `thresholds.csv` in its own subdirectory. The paired scan also writes replicate activity by rate to `paired/runs.npz` and reports paired differences, variances and 95% intervals in its threshold file.

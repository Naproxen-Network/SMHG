# Station removal on a synthetic transport network

Run from the [repository root](../../../README.md) after installing the package. No external data are required.

```bash
python CODE/experiments/percolation/run.py --out results/percolation
```

The script samples routes across three transport layers. It ranks stations once by degree counting repeated co-memberships, clique eigenvector centrality, or mean cross-layer overlap over 20 independent Beta(2, 5) weight draws. A fixed random order provides a baseline.

Removal ranges from 0% to 8% in one-percentage-point steps. The largest connected component fraction uses all surviving stations as its denominator, including isolates.

Degree and overlap use NumPy quicksort on negated scores. The order of tied stations can vary across NumPy builds. Eigenvector scores are divided by their maximum and rounded to 12 decimal places, with ties resolved by station index.

The sensitivity check applies the same normalization and rounding to all three scores. It uses 1,000 random tie orders, each shared across methods and removal levels. Add `--quick` for a 10-order demonstration in the `quick/` subdirectory.

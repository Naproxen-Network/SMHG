# Station removal · Figure 4 and Table S3

Run from the [repository root](../../../README.md) after installation. Add `--quick` to use 10 random tie orders instead of 1,000 and save under `results/percolation/quick/`.

```bash
python CODE/experiments/percolation/run.py
```

The [London-inspired reconstruction](../../../docs/data.md#source-informed-reconstructions) generates 300 stations and 200 segments. Rank stations once by repeated co-membership degree, clique eigenvector centrality, mean overlap over 20 weight draws, or random order. Remove 0–8% of stations. The largest connected component fraction counts all surviving stations in the denominator.

At 7% removal, the overlap, eigenvector, degree and random orders leave 70, 139, 147 and 153 of 279 survivors in the largest component. Only 16 stations have positive overlap. [Tie priorities](tie_priority.csv) preserve the original ordering within equal degree and overlap scores. The sensitivity check shares each random tie order across all scores and removal levels.

See `results/percolation/curves.csv` and `summary.csv` for the removal curves and their summaries. `rankings.csv`, `paired_ties.csv` and `paired_comparisons.csv` give the rankings and tie analysis.

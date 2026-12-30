# Six-network onset controls

The [Table 2 workflow](../table2/) pools the original 192 pairs per rate with eight further batches on the same grid. This directory also holds the distinct simulations used to study grid resolution and weight budgets.

| Result | Simulation sample |
| --- | --- |
| Table S5 and primary series of Fig. S9 | 192 paired runs on the original 13-rate grid |
| Fig. S9 | Primary, refined and fixed-budget comparisons |
| Fig. 7d | 1,024 paired runs on the refined grid for independent versus constant weights |
| Table S17 | 1,792 pairs for the pooled independent comparison and 1,152 for the fixed-budget comparison |

Run from the repository root to draw the two figures from archived counts.

```sh
python reproduction/six_networks/cloud.py
python reproduction/six_networks/plot.py reproduction/results/S9.pdf
```

The following commands regenerate the trajectory files, summaries and paired intervals. Use a working copy of the repository because these scripts replace the reference files. The first six commands require a C++17 compiler. For analysis of the existing counts, run only the final command.

```sh
cd reproduction/six_networks
python r12b_six_networks.py
python r12b_six_networks.py --sensitivity
python r12b_six_networks.py --cloud
python r12b_six_networks.py --exact-budget
python confirm.py
python confirm.py --fixed-budget
python reestimate.py
```

Each compressed CSV stores the active node-step count during the last 50 updates, with one row per network, run, protocol and rate. The analysis resamples whole replicate indices across rates and protocols. The [estimates](thresholds_and_contrasts.csv) include the cutoffs 0.01, 0.02, 0.03 and 0.05. The [primary contrasts](primary_comparisons.csv) use 0.02. The fixed-budget protocol preserves each layer's multiset of weights and varies their assignment over time.

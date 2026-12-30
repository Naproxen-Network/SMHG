# Table 2 replication

The mean-matched columns of Table 2 use the original 192 pairs plus eight independent batches of 192 on the same 13 transmission rates. All batches are included. All networks use the same rule for pooling. The representation columns use the original separate 40-trajectory experiment.

The original 192 pairs remain the basis of SI Table S5 and the primary series in SI Fig. S9. The other series in Fig. S9 use a different grid or weight protocol. The middle contrast in SI Table S17 comes from a different control that retains or randomly permutes an entire layer's fixed weight multiset. These controls do not enter the pooled Table 2.

## Running the analysis

From the repository root, run `python reproduction/verify.py --numerical` for a read-only comparison. On a working copy, `python reproduction/table2/analyse.py` rewrites the four summary CSVs from archived counts. The optional `ws_tail_check.py` checks the WS confidence limit with 120,000 resamples.

From this directory, `python prepare.py` rebuilds the six incidence lists and the simulation plan from [the original network controls](../six_networks/). The archived plan designates the eight new batches as the independent replication and the pooled series as the combined estimate. Both are reported separately in `estimates.csv`.

To regenerate the new batches, work in a fresh copy without the runs directory. Run `python simulate.py` and then `python analyse.py` from that copy. The C++17 kernel is unchanged. The script first checks the initial eight pairs of every network against the original raw counts. Exact trajectory agreement requires the original standard library implementation of shuffle and gamma sampling. The calculations here used Apple Clang 17 with libc++ on arm64, Python 3.9 and NumPy 2.0.2. The six input files include the original rates and incidence lists. The hashes of all six incidence lists match the source archive.

## Estimator

Every trajectory starts with ten active nodes. The quorum fraction is 0.25 and the recovery probability is 0.3. The weight law is Beta(2,5), with independent retention probability 0.9 per edge per step in the persistent arm. Common random draws pair the protocols and rates. The output count is the number of active node-steps during steps 151 to 200. At each rate, divide the total by the number of trajectories, 50 and the network size. Interpolate the first crossing of 2% on the resulting mean curve. The contrast uses the unrounded persistent crossing minus the unrounded independent crossing.

The estimates.csv file gives four thresholds and contrasts for the original, new-only and pooled samples. Limits are paired percentile intervals, with adjlo and adjhi using the tail probability 0.025/6. All 12,000 draws resample whole replicate indices within batches jointly over rates and protocols. Intervals describe simulation uncertainty conditional on each fixed graph. The 4,000 draws listed under the original settings in plan.json refer to historical SI analyses. The top-level bootstrap entry gives the number of draws for this replication.

The batches.csv file lists the original sample as batch 0 and each new batch separately. The curves.csv file gives the rate-specific means. The leave_one_batch_out.csv file omits each of the nine batches in turn. The files inputs/primary.csv.gz and runs/*.csv.gz contain the original and new counts. In the new data, modes 0 to 4 denote constant, independent, persistent, frozen and frozen layer mean.

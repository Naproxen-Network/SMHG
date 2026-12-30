# Reproducing the SMHG study

This directory accompanies *Stochastic Multilayer Hypergraph Model for Complex Systems*. It contains the simulation code, reference outputs and analysis scripts for the paper. Run the commands from the repository root in a Python 3.10 or newer virtual environment. Use a full Git checkout or the repository ZIP so that the shared modules in [CODE](../CODE/) are available.

## Verify a download

```sh
python reproduction/verify.py
python -m pip install -e '.[analysis]' -r reproduction/requirements.txt
python reproduction/verify.py --numerical
```

The first command checks the [SHA-256 manifest](SHA256SUMS) using the Python standard library. The numerical check recalculates Table 2 from the nine batches, checks Fig. 2 against the sampled congressional networks and verifies the synchronization and early transfer summaries. It uses local reference files and writes temporary results outside their directories.

## Find an experiment

| Article location | Workflow | What can be checked |
| --- | --- | --- |
| Figs. 1–4, S1–S7 and Tables S1–S4 | [Network structure and spreading](structure/) | Incidence samples, measures, growth, station removal and finite-network onset estimates |
| Figs. 5–6, S8, S50–S58, S64f,j and Tables S4, S12 | [Synchronization](synchronization/) | Coupling scans, renewal intervals, paired crossings and early transfer |
| Table 2 | [Pooled onset estimates](table2/) | Six networks, nine batches of 192 pairs per rate, new batches alone and omission of each batch |
| Fig. 7d, Fig. S9 and Tables S5, S17 | [Six-network controls](six_networks/) | Primary and refined grids, paired contrasts and conservation of each layer's realized weight distribution |
| Fig. 7a–c,e–g,i–p, Figs. S10–S12, S64a–e,g–i and Tables S6–S11 | [Weight distributions and memory](weights/) | Matched means, variance and memory scans, fixed-state activation and finite-size susceptibility |
| Fig. 7h and Fig. S66 | [Interlayer transfer](transfer/) | One or two sending partners under a common incoming capacity |
| Fig. 8, Figs. S59–S63, S65, S67 and Tables S13–S16, S18–S26 | [Contact records](contacts/) | Duration forecasts, occurrence controls, conditional description lengths, school epidemic replay and ward routing |
| Figs. S13–S49 | [Layer pairs](layers/) | 99 pairs, 500 draws per network, numerical checks and panel rendering |

The [core](core/) directory preserves the original generators and sampling conventions. The public [Python API](../docs/model.md) is also available for new networks. Some scripts write to the same paths as their archived outputs. Use a working copy when rerunning simulations. A C++17 compiler is required to generate fresh trajectories for the paired network and quasi-stationary experiments. The compiled kernels use standard-library random distributions, so individual draws may vary across platforms.

## Inputs and interpretation

* The congressional samples use integer memberships. The [sample sizes](structure/#congressional-samples) vary by experiment. The two chambers in Fig. 2 each use 800 bills.
* Obtain the three contact files from the [data providers](../docs/data.md#contact-data) for school and ward predictions. The [layer-pair guide](layers/) lists the separate HS, MAG-10 and IMDb inputs needed for the full structural and synchronization sweeps. Source providers' terms apply. The 99 derived arrays take about 3.56 GB and can be regenerated locally from the specified inputs. Their reference checksums are in [reference.csv](layers/reference.csv).
* A lower point estimate of the contagion onset does not by itself establish a statistically resolved difference. The [paired results](table2/estimates.csv) give both ordinary and six-network adjusted intervals. The [feedback notes](weights/#how-to-read-the-archives) document a small difference between the archived and printed upper confidence limit in Table S11.
* The figure scripts draw the numerical panels. Fonts, line breaks and final panel assembly can differ from the typeset paper.

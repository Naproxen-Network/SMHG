# SMHG · Stochastic Multilayer Hypergraph Model

How does a group influence its members when the strength of their interaction changes over time? **SMHG** holds group memberships fixed and lets interaction strengths vary across groups, layers and time. This repository accompanies *Stochastic Multilayer Hypergraph Model for Complex Systems*.

**[Download Python & run dynamics](CODE/experiments/README.md)** · [Quick start](#quick-start) · [Reproduce results](#reproduce-results) · [Python reference](docs/model.md) · [Data sources](docs/data.md)

For your own network, download [dynamics.py](https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/dynamics.py) and [representations.py](https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/representations.py). The [two-layer example](CODE/experiments/README.md#run-a-two-layer-example) runs SIS spreading and Kuramoto synchronization with NumPy and SciPy.

[![Pairwise graphs, hypergraphs and their multilayer versions, followed by examples of layer types, interlayer links and changing weights](docs/figures/fig1-representations.png)](docs/figures/fig1-representations.png)

**Figure 1. How the model represents groups.** The upper row compares four network representations. The lower row shows groups of different sizes, links between layers and changing weights on fixed groups.

## Quick start

Use Python 3.10 or later. The demo needs only NumPy and SciPy and runs without external data.

```bash
git clone https://github.com/Naproxen-Network/SMHG.git
cd SMHG
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python examples/run_core_demo.py
```

The [demo](examples/run_core_demo.py) builds a two-layer network with 80 nodes and 200 hyperedges. It compares guided and uniform sampling, then reports SIS prevalence and Kuramoto coherence under three network representations. See the [Python reference](docs/model.md) to supply your own groups or change the weight distribution.

## Reproduce results

Install the analysis dependencies once. Run these commands from the repository root.

```bash
python -m pip install '.[analysis]'
python CODE/run_reproduction.py
```

The runner saves results under `results/`. It simulates the weight-family and memory experiments from scratch and recomputes two sets of confidence intervals from the included simulation summaries. The [analysis guide](CODE/README.md) describes the inputs, estimators, seeds and expected values.

To try [SIS spreading](CODE/experiments/contagion/), [Kuramoto synchronization](CODE/experiments/kuramoto/), [interlayer transfer](CODE/experiments/connectors/) and [station removal](CODE/experiments/percolation/) together, run `python CODE/run_reproduction.py --dynamics quick`. Use `--dynamics full` for the full Python scans.

| Experiment | Input | What to check |
| --- | --- | --- |
| [Weight families, Fig. 7a](CODE/experiments/weight_families/) | Four weight laws on one fixed network | In the paired scan, all four 2% crossings lie between 0.1330 and 0.1339, close to the constant-weight crossing of 0.1337. |
| [Weight memory](CODE/memory.py) | Seeded synthetic network, 512 paired runs | At high variance the 2% activity crossing falls from 0.1371 under independent redraws to 0.1274 with memory lasting three mean recovery times. |
| [Six networks, Table S15](CODE/table_s15.py) | Paired activity counts | At reference variance the adjusted intervals for persistent versus freshly permuted weights exclude zero only on the synthetic and Erdős–Rényi networks. |
| [Senate synchronization, Fig. S62J](CODE/sync.py) | Paired coherence curves | At all three Euler steps the 95% intervals for both shifts from constant weights include zero. |

### Synchronization across layers

<p align="center">
  <a href="docs/figures/fig5a.png"><img src="docs/figures/fig5a.png" width="24%" alt="a. Scattered phases below the onset of synchronization"></a><a href="docs/figures/fig5b.png"><img src="docs/figures/fig5b.png" width="24%" alt="b. Low coherence at the pairwise crossing"></a><a href="docs/figures/fig5c.png"><img src="docs/figures/fig5c.png" width="24%" alt="c. Coherent domains near the hypergraph crossing"></a><a href="docs/figures/fig5d.png"><img src="docs/figures/fig5d.png" width="24%" alt="d. Near-global synchrony at strong coupling"></a>
</p>

**Figure 5. Phase snapshots on the U.S. Senate network.** Colors encode oscillator phase. As coupling increases from **a** to **d**, phases align across the bills and committees layers. These snapshots illustrate independent redraws. The separate Fig. S62J analysis compares three weight protocols.

## Measured contacts

Download the three original files from SocioPatterns into a local `data/` directory. The scripts check SHA-256 digests before analysis. The repository excludes participant records.

```bash
mkdir -p data
for file in HighSchool2013_proximity_net.csv.gz HighSchool2013_metadata.txt hospital_lyon_contacts.dat.gz; do
  curl -fL "https://sociopatterns.org/assets/data/$file" -o "data/$file"
done
python CODE/run_reproduction.py --data data
```

- **[High school](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/)** · [Mastrandrea et al. (2015)](https://doi.org/10.1371/journal.pone.0136497). Fit on the first three days and evaluate on the last two. The analysis covers duration forecasts, conditional description lengths and simulated spreading on recorded contacts.
- **[Lyon hospital ward](https://sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/)** · [Vanhems et al. (2013)](https://doi.org/10.1371/journal.pone.0073970). Test duration forecasts, routing variance and partner identity, including the uniform baseline.

Both datasets are distributed by SocioPatterns under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Please credit the original studies when using the data.

This compact release covers the analyses listed above. The [source index](docs/data.md) documents all 13 structural benchmarks, including the source-informed reconstructions. Full network exports, every sensitivity run and figure-generation scripts are outside this release.

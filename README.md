# SMHG · Stochastic multilayer hypergraphs

Build networks where groups share members across layers and interaction strengths change over time. Use the same groups to simulate spreading, track synchronization or compare a hypergraph with its pairwise projection.

[**Python downloads**](CODE/experiments/README.md) · [Quick start](#quick-start) · [Paper reproduction](reproduction/) · [Experiments](CODE/README.md) · [Python API](docs/model.md) · [Data sources](docs/data.md)

[![Pairwise graphs, hypergraphs, multiple layers and time-varying group weights](docs/images/representations.png)](docs/images/representations.png)

## Reproduce the paper

The [reproduction guide](reproduction/README.md) maps the figures and tables to simulation code, archived numerical results and external data sources. After cloning the repository, run `python reproduction/verify.py` to check the archived files. The [Table 2 analysis](reproduction/table2/) includes the original and eight additional batches on all six networks.

## Quick start

**For your own groups**, save [dynamics.py](https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/dynamics.py) and [representations.py](https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/representations.py) in the same folder. The [two-layer example](CODE/experiments/README.md#run-a-two-layer-example) uses only NumPy and SciPy.

**For the full library**, use Python 3.10 or newer. [Download the ZIP](https://github.com/Naproxen-Network/SMHG/archive/refs/heads/main.zip) or clone the repository.

```bash
git clone https://github.com/Naproxen-Network/SMHG.git
cd SMHG
python -m pip install .
python examples/run_core_demo.py
```

The [demo](examples/run_core_demo.py) builds a synthetic network and compares pairwise, fixed-weight and stochastic group interactions. The [Python API](docs/model.md) shows how to define your own layers and choose a weight distribution.

## Synchronization across layers

<p align="center">
  <a href="docs/images/phase-a.png"><img src="docs/images/phase-a.png" width="24%" alt="a. Oscillator phases on the bills and committees layers at weak coupling"></a><a href="docs/images/phase-b.png"><img src="docs/images/phase-b.png" width="24%" alt="b. The same layers at a higher coupling"></a><a href="docs/images/phase-c.png"><img src="docs/images/phase-c.png" width="24%" alt="c. Phase colors at intermediate coupling"></a><a href="docs/images/phase-d.png"><img src="docs/images/phase-d.png" width="24%" alt="d. Phase colors at strong coupling"></a>
</p>

Each dot represents an oscillator. Its color encodes phase. The two layers represent bill sponsorship and committee membership. Coupling increases from left to right.

## Run simulations

Install the optional dependencies once and try four short simulations.

```bash
python -m pip install '.[analysis]'
python CODE/run.py --dynamics quick
```

| Model | What you can vary |
| --- | --- |
| [SIS spreading](CODE/experiments/contagion/) | Network representation, transmission rate and weight retention |
| [Kuramoto synchronization](CODE/experiments/kuramoto/) | Coupling, integration step and weight renewal interval |
| [Interlayer transfer](CODE/experiments/connectors/) | Transfer probability and number of partners |
| [Network percolation](CODE/experiments/percolation/) | Station ranking and removal fraction |

See the [experiment guide](CODE/README.md) for longer runs, weight distributions, memory and contact data.

# Multilayer hypergraph dynamics

[Download the repository ZIP](https://github.com/Naproxen-Network/SMHG/archive/refs/heads/main.zip) · [Python API](../../docs/model.md) · [Paper experiments](#paper-experiments)

## Start with two Python files

For simulations on your own groups, save both files in the same folder. Use Python 3.10 or newer with NumPy and SciPy. If a link opens the source in your browser, save it with the filename shown.

| Download | What it does |
| --- | --- |
| [`dynamics.py`](https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/dynamics.py) | Simulates SIS spreading and Kuramoto synchronization on groups or pairwise projections. |
| [`representations.py`](https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/representations.py) | Converts layers of groups into a sparse incidence matrix or a simple pairwise graph. |

You can also download both files from a terminal in an empty folder.

```bash
curl -fLO https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/dynamics.py
curl -fLO https://raw.githubusercontent.com/Naproxen-Network/SMHG/main/smhg/representations.py
python -m pip install numpy scipy
```

## Run a two-layer example

Save this as `example.py` beside the two files and run `python example.py`. Each dictionary key identifies a layer. Each tuple lists the members of one group. A node keeps the same state in both layers.

```python
from representations import build_incidence_matrix
from dynamics import simulate_hypergraph_sis, simulate_hypergraph_kuramoto

layers = {
    0: [(0, 1, 2), (3, 4, 5)],
    1: [(1, 2, 3), (0, 4, 5)],
}
B, sizes = build_incidence_matrix(layers, number_of_nodes=6)
weights = dict(annealed_weight_distribution="beta", weight_parameters=(2, 5))

activity = simulate_hypergraph_sis(
    B, sizes, infection_rate=0.45, recovery_rate=0.2,
    steps=100, initially_infected=2, seed=42, **weights
)
coherence = simulate_hypergraph_kuramoto(
    B, sizes, coupling=4.0, duration=10, time_step=0.1, seed=42, **weights
)
print(B.shape, len(activity), len(coherence))
print(f"Late activity {activity[-20:].mean():.3f}")
print(f"Late coherence {coherence[-20:].mean():.3f}")
```

The incidence matrix has six rows and four columns. SIS records the initial state plus 100 updates. Kuramoto records coherence before each of 100 Euler steps. With the [reference environment](../README.md#environment-and-commands), the final 20 samples average **0.567** for activity and **0.900** for coherence. These are single trajectories.

To use your own network, replace `layers` and set `number_of_nodes`. Assign consecutive node IDs starting at zero. The example redraws each group weight at every step. For constant strengths, replace `weights` with `dict(fixed_weights=[2 / 7] * B.shape[1])`. For pairwise baselines, pass `build_pairwise_projection(layers, 6)` to `simulate_pairwise_sis` or `simulate_pairwise_kuramoto`.

## Paper experiments

Extract the [repository ZIP](https://github.com/Naproxen-Network/SMHG/archive/refs/heads/main.zip) and run these commands from the folder containing `pyproject.toml`.

```bash
python -m pip install '.[analysis]'
python CODE/run_reproduction.py --dynamics quick
```

| Experiment | Question | First output to open |
| --- | --- | --- |
| [SIS spreading](contagion/) | How does the 2% activity crossing change across four representations of six networks? | `contagion/quick/thresholds.csv` |
| [Kuramoto synchronization](kuramoto/) | How does the weight renewal interval affect coherence on the Senate network? | `kuramoto/quick/curves.csv` |
| [Interlayer transfer](connectors/) | What changes when the same transfer capacity is split between two partners? | `connectors/quick/onsets.csv` |
| [Network percolation](percolation/) | How much of the network remains connected after station removal? | `percolation/quick/curves.csv` |

Paths are relative to `results/`. Use `--dynamics full` for the original Python run sizes, or open a folder above to run one experiment. Quick runs use smaller samples and write only to `quick/`. The additional [paired SIS scans](contagion/) use C++17. Separate scripts cover [weight families](weight_families/), [weight memory](../memory.py) and [measured contacts](../README.md#measured-contacts).

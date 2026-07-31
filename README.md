# SMHG_CODE

`SMHG_CODE` is a compact implementation of the stochastic multilayer
hypergraph (SMHG) model. It contains only the model, its principal structural
measures, distribution estimators, representation conversions, and two
dynamical processes. All examples generate their networks in memory, so the
package does not require external data files.

## Scope

Included:

- synthetic and explicit-topology SMHG construction;
- independent Beta, exponential, or uniform hyperedge weights;
- stochastic multilayer hyperdegree, strength, overlap, and clustering;
- learning-automata guided distribution estimation;
- uniform-sampling baseline and distribution comparison metrics;
- pairwise projection and sparse incidence representations;
- threshold SIS contagion;
- pairwise and higher-order Kuramoto synchronization;
- one deterministic, data-free demonstration.

Deliberately excluded:

- plotting scripts and generated figures;
- cached numerical results and plotting data;
- domain-specific loaders and raw empirical data;
- one-off preprocessing utilities;
- historical implementations and duplicate experiment runners.

The omitted files are not required to understand or execute the core model.

## Directory layout

```text
SMHG_CODE/
├── pyproject.toml
├── requirements.txt
├── README.md
├── smhg/
│   ├── __init__.py
│   ├── model.py
│   ├── estimation.py
│   ├── metrics.py
│   ├── representations.py
│   └── dynamics.py
└── examples/
    └── run_core_demo.py
```

### Module responsibilities

- `smhg/model.py`: topology, stochastic weights, four structural measures,
  and Monte Carlo measure distributions.
- `smhg/estimation.py`: learning automata, guided sampling, and the uniform
  baseline.
- `smhg/metrics.py`: KS statistic, empirical-CDF correlation, normalized CDF
  RMSE, and histogram KL divergence.
- `smhg/representations.py`: sparse incidence matrices, pairwise projection,
  and interaction-budget weights for a deterministic multilayer baseline.
- `smhg/dynamics.py`: SIS contagion and Kuramoto synchronization on pairwise,
  static hypergraph, and annealed stochastic hypergraph representations.

## Installation

Python 3.10 or later is recommended.

```bash
cd SMHG_CODE
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
python3 -m pip install -e .
```

The runtime dependencies are only NumPy and SciPy.

## Quick start

Run the complete compact demonstration:

```bash
python3 examples/run_core_demo.py
```

It constructs a two-layer synthetic SMHG and prints a JSON summary containing:

1. network size;
2. guided and uniform distribution-estimation accuracy;
3. final SIS prevalence under three representations;
4. final Kuramoto order under three representations.

No files are written by the demonstration.

## Constructing a model

### Synthetic topology

```python
from smhg import StochasticMultilayerHypergraph

model = StochasticMultilayerHypergraph(
    n_nodes=200,
    n_layers=3,
    hyperedges_per_layer=300,
    average_edge_size=4.0,
    weight_distribution="beta",
    weight_parameters=(2.0, 5.0),
    seed=42,
)
```

For each synthetic hyperedge, the size is generated as
`2 + Poisson(average_edge_size - 2)`, clipped to the valid node count.
Members are sampled without replacement.

### Explicit topology

```python
from smhg import StochasticMultilayerHypergraph

hyperedges = {
    0: [(0, 1, 2), (2, 3)],
    1: [(0, 2), (1, 2, 3)],
}

model = StochasticMultilayerHypergraph.from_hyperedges(
    n_nodes=4,
    hyperedges=hyperedges,
    weight_distribution="beta",
    weight_parameters=(2.0, 5.0),
    seed=42,
)
```

Layer IDs must be consecutive integers beginning at zero. Node IDs must be
consecutive integers in `0, ..., n_nodes - 1`. Duplicate members inside an
explicit hyperedge are removed.

## Stochastic weights

One call samples a complete network realization:

```python
weights = model.sample_weights()
```

The returned object maps every layer ID to a NumPy array containing one weight
per hyperedge. Supported distributions are:

- `beta`, with `(alpha, beta)`;
- `exponential`, with `(scale,)`;
- `uniform`, on `[0, 1]`.

Weights are independent across hyperedges and layers. In the annealed
dynamical model, a new complete set of weights is sampled at every time step.

## Structural measures

Given node `i`, layer `a`, hyperedge weights `X`, and incident hyperedges
`E_a(i)`, the implementation provides:

- Hyperdegree:
  `D(i,a) = sum_{e in E_a(i)} X_e`.
- Strength:
  `S(i,a) = sum_{e in E_a(i)} |e| X_e`.
- Cross-layer overlap: weighted pairwise overlap between hyperedges incident
  to the same node in two layers, normalized by the geometric mean of the two
  stochastic hyperdegrees.
- Cross-layer clustering: weighted connectivity from neighbors reached in a
  source-layer hyperedge to target-layer hyperedges.

Example:

```python
weights = model.sample_weights()

degree = model.hyperdegree(node=0, layer=0, weights=weights)
strength = model.strength(node=0, layer=0, weights=weights)
overlap = model.overlap(
    node=0,
    source_layer=0,
    target_layer=1,
    weights=weights,
)
clustering = model.clustering(
    node=0,
    source_layer=0,
    target_layer=1,
    weights=weights,
)
```

A Monte Carlo distribution over all nodes and weight realizations is available
through:

```python
samples = model.sample_measure_distribution(
    "hyperdegree",
    layer=0,
    iterations=500,
    seed=42,
)
```

Accepted names are `hyperdegree`, `strength`, `overlap`, and `clustering`.

## Distribution estimation

The guided estimator assigns a two-action learning automaton to each node.
At every iteration an automaton chooses whether its node is sampled. Nodes
whose accumulated samples are stable under a two-sample KS test cause their
neighbors' current actions to be rewarded. Average automaton entropy supplies
the stopping criterion.

```python
from smhg import GuidedDistributionEstimator, compare_distributions

reference = model.sample_measure_distribution(
    "hyperdegree",
    layer=0,
    iterations=200,
)

estimator = GuidedDistributionEstimator(model, seed=42)
estimated, samples_per_iteration, ks_history = estimator.run(
    "hyperdegree",
    layer=0,
    max_iterations=300,
    reference_distribution=reference,
)

scores = compare_distributions(reference, estimated)
```

`UniformDistributionEstimator` has the same return format and provides a
fixed-fraction node-sampling baseline.

The reference distribution is used only for reporting the KS history. It does
not control the guided estimator's updates or stopping rule.

## Sparse representations

```python
from smhg import (
    build_incidence_matrix,
    build_pairwise_projection,
    interaction_budget_weights,
)

incidence, edge_sizes = build_incidence_matrix(
    model.hyperedges,
    model.n_nodes,
)
adjacency = build_pairwise_projection(
    model.hyperedges,
    model.n_nodes,
)
baseline_weights = interaction_budget_weights(model.hyperedges)
```

The pairwise projection connects every pair of nodes that co-occurs in at
least one hyperedge. The deterministic multilayer baseline assigns every
hyperedge the same weight,

```text
number of hyperedges in the reference layer
------------------------------------------------- .
total number of hyperedges across all layers
```

This keeps its total interaction budget comparable to the selected
single-layer representation.

## SIS contagion

`simulate_hypergraph_sis` activates a hyperedge when its infected fraction is
at least `activation_threshold`. An active hyperedge contributes its weight
to every incident node. If a susceptible node receives total pressure
`pressure`, its infection probability is

```text
1 - (1 - infection_rate) ** pressure.
```

The update order is:

1. sample annealed weights, when enabled;
2. sample recoveries;
3. evaluate group activation from the pre-recovery state;
4. sample new infections.

Consequently, a node that recovers can be reinfected during the same step.

```python
from smhg import simulate_hypergraph_sis

trajectory = simulate_hypergraph_sis(
    incidence,
    edge_sizes,
    infection_rate=0.08,
    recovery_rate=0.3,
    steps=200,
    activation_threshold=0.25,
    annealed_weight_distribution="beta",
    weight_parameters=(2.0, 5.0),
    seed=42,
)
```

Use `fixed_weights=baseline_weights` for a quenched deterministic model, or
omit both weight arguments for unit weights. Fixed and annealed weights are
mutually exclusive.

## Kuramoto synchronization

`simulate_hypergraph_kuramoto` integrates the higher-order Kuramoto equations
with an explicit Euler step. Each hyperedge contribution is normalized by its
size, and each node's aggregate coupling is normalized by its incidence
degree. The function returns the order parameter
`abs(mean(exp(1j * phase)))` at every time step.

```python
from smhg import simulate_hypergraph_kuramoto

order_parameter = simulate_hypergraph_kuramoto(
    incidence,
    edge_sizes,
    coupling=4.0,
    duration=10.0,
    time_step=0.1,
    annealed_weight_distribution="beta",
    weight_parameters=(2.0, 5.0),
    seed=42,
)
```

The same fixed/unit/annealed weight modes used by the SIS function are
available here. `simulate_pairwise_kuramoto` provides the degree-normalized
pairwise baseline.

## Reproducibility

- All public stochastic entry points accept a seed.
- The implementation uses local NumPy random states and does not modify the
  process-wide random seed.
- Reusing a seed reproduces a call when the software versions and inputs are
  unchanged.
- The compact example intentionally uses small networks and short trajectories
  for fast verification; increase the sizes and ensemble counts for numerical
  studies.

## Extending the package

Empirical data can be used without changing the model. Convert node labels to
consecutive integer IDs, group hyperedges by consecutive layer IDs, and call
`StochasticMultilayerHypergraph.from_hyperedges`. Keep dataset parsing outside
the `smhg` package so that the model remains independent of file formats and
domain-specific assumptions.

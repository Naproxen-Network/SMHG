"""Fixed substrates shared by the representation and paired SIS scans."""

from pathlib import Path

import numpy as np

from smhg import StochasticMultilayerHypergraph


NETWORKS = ("Senate", "House", "Synthetic", "BA", "WS", "ER")


def congress(name):
    """Read the two incidence layers in their original group and member order."""
    path = Path(__file__).resolve().parents[2] / "data" / "congress.npz"
    with np.load(path, allow_pickle=False) as data:
        nodes = int(data[name + "_nodes"])
        counts = data[name + "_layers"]
        sizes = data[name + "_sizes"]
        members = data[name + "_members"]
    if counts.sum() != len(sizes) or sizes.sum() != len(members) or members.max() >= nodes:
        raise ValueError(f"Invalid {name} incidence data")
    groups = [tuple(map(int, edge)) for edge in np.split(members, sizes.cumsum()[:-1])]
    return nodes, {0: groups[:counts[0]], 1: groups[counts[0]:]}


def structured(name):
    """Preferential attachment or local groups with random rewiring."""
    rng = np.random.RandomState(42)
    n = 300
    layers = {}
    for layer in range(3):
        edges = []
        degree = np.ones(n)
        for center in range(200):
            size = min(n, 2 + rng.poisson(4))
            if name == "BA":
                members = rng.choice(n, size=size, replace=False, p=degree / degree.sum())
                degree[members] += 1
            else:
                members = [(center - size // 2 + j) % n for j in range(size)]
                for j in range(size):
                    if rng.random() < 0.1:
                        candidate = rng.randint(n)
                        if candidate not in members:
                            members[j] = candidate
            edges.append(tuple(sorted(members)))
        layers[layer] = edges
    return n, layers


def network(name):
    if name in ("Senate", "House"):
        return congress(name)
    if name in ("BA", "WS"):
        return structured(name)
    layers, seed = {"Synthetic": (2, 99), "ER": (3, 42)}[name]
    graph = StochasticMultilayerHypergraph(300, layers, 200, average_edge_size=6, seed=seed)
    return graph.n_nodes, graph.hyperedges

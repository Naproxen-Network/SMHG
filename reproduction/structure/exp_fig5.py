"""
Experiment for Figure 5 – Classical hypergraph models under SMHG measures.
Output: data/fig5_data.json.gz
"""
import os, sys, json
import gzip
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

from core.smhg_model import SMHG, compute_true_distribution

print("[exp_fig5] Classical hypergraph analysis: BA vs WS vs ER ...")

n_nodes, n_layers, E, avg_size = 50, 3, 80, 3.2
n_iter = 500
layer = 0


# ---- Hypergraph builders ----
def _empty_hypergraph(n, L, seed=42):
    rng = np.random.RandomState(seed)
    hg = object.__new__(SMHG)
    hg.n = n
    hg.L = L
    hg.weight_dist = 'beta'
    hg.weight_params = (2, 5)
    hg.rng = rng
    hg.hyperedges = {}
    return hg


def _draw_edge_size(rng, avg_s, n):
    size = max(2, int(rng.poisson(max(0, avg_s - 2)) + 2))
    return min(size, n)


def build_ba_hypergraph(n, L, E_per_layer, avg_s, seed=42):
    rng = np.random.RandomState(seed)
    hg = _empty_hypergraph(n, L, seed=seed)
    for alpha in range(L):
        edges, degree = [], np.ones(n)
        for _ in range(E_per_layer):
            size = _draw_edge_size(rng, avg_s, n)
            probs = degree / degree.sum()
            members = tuple(sorted(rng.choice(n, size=size, replace=False, p=probs)))
            edges.append(members)
            for v in members:
                degree[v] += 1
        hg.hyperedges[alpha] = edges
    hg._build_incidence()
    return hg


def build_ws_hypergraph(n, L, E_per_layer, avg_s, p_rewire=0.1, seed=42):
    rng = np.random.RandomState(seed)
    hg = _empty_hypergraph(n, L, seed=seed)
    for alpha in range(L):
        edges = []
        for i in range(E_per_layer):
            center = i % n
            size = _draw_edge_size(rng, avg_s, n)
            half = size // 2
            members = [(center + j) % n for j in range(-half, half + 1)][:size]
            for idx in range(len(members)):
                if rng.random() < p_rewire:
                    new_node = rng.randint(0, n)
                    if new_node not in members:
                        members[idx] = new_node
            members = list(dict.fromkeys(members))
            while len(members) < size:
                new_node = rng.randint(0, n)
                if new_node not in members:
                    members.append(new_node)
            edges.append(tuple(sorted(members)))
        hg.hyperedges[alpha] = edges
    hg._build_incidence()
    return hg


def build_er_hypergraph(n, L, E_per_layer, avg_s, seed=42):
    rng = np.random.RandomState(seed)
    hg = _empty_hypergraph(n, L, seed=seed)
    for alpha in range(L):
        edges = []
        for _ in range(E_per_layer):
            size = _draw_edge_size(rng, avg_s, n)
            members = tuple(sorted(rng.choice(n, size=size, replace=False)))
            edges.append(members)
        hg.hyperedges[alpha] = edges
    hg._build_incidence()
    return hg


# ---- Build and compute ----
models = {
    'BA-Hyper': build_ba_hypergraph(n_nodes, n_layers, E, avg_size, seed=42),
    'WS-Hyper': build_ws_hypergraph(n_nodes, n_layers, E, avg_size,
                                     p_rewire=0.1, seed=42),
    'ER-Hyper': build_er_hypergraph(n_nodes, n_layers, E, avg_size, seed=42),
}

result = {}
for name, model in models.items():
    print(f"  Computing distributions for {name} ...")
    result[name] = {}
    for measure in ['hyperdegree', 'strength', 'clustering']:
        dist = compute_true_distribution(model, measure, layer,
                                         n_iter=n_iter, seed=99)
        arr = np.array(dist)
        result[name][measure] = {
            'dist': [round(float(x), 6) for x in arr],
            'mean': round(float(np.mean(arr)), 6),
            'std':  round(float(np.std(arr)), 6),
        }

out_path = os.path.join(DATA_DIR, 'fig5_data.json.gz')
with gzip.open(out_path, 'wt', encoding='utf-8') as f:
    json.dump(result, f)
print(f"[exp_fig5] Done -> {out_path}")

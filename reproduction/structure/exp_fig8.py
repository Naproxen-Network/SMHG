"""
Experiment for Figure 8 – Evolution of network parameters as SMHG grows.
Output: data/fig8_data.json.gz
"""
import os, sys, json
import gzip
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

from core.smhg_model import SMHG

N       = 100
L       = 3
E_FINAL = 200
AVG_S   = 3.5
STAGES  = [20, 40, 70, 100, 140, 180, 200]
N_MC    = 30

print("[exp_fig8] Generating full edge pool ...")
rng_gen = np.random.RandomState(42)
all_edges = {}
for alpha in range(L):
    layer_edges = []
    for _ in range(E_FINAL):
        size = max(2, int(rng_gen.poisson(max(0, AVG_S - 2)) + 2))
        size = min(size, N)
        members = tuple(sorted(rng_gen.choice(N, size=size, replace=False)))
        layer_edges.append(members)
    all_edges[alpha] = layer_edges

# Collect statistics at each growth stage
record = {
    'stage': [], 'avg_deg': [], 'std_deg': [],
    'avg_str': [], 'std_str': [],
    'avg_cc': [], 'std_cc': [],
}
deg_dists = {}
avg_edge_sizes = {}
avg_edge_sq_sizes = {}

for stage in STAGES:
    print(f"  Stage E={stage} ...")
    smhg = object.__new__(SMHG)
    smhg.n = N
    smhg.L = L
    smhg.weight_dist = 'beta'
    smhg.weight_params = (2, 5)
    smhg.rng = np.random.RandomState(42)
    smhg.hyperedges = {a: all_edges[a][:stage] for a in range(L)}
    smhg._build_incidence()

    degs, strs, ccs = [], [], []
    for _ in range(N_MC):
        weights = smhg.sample_all_weights()
        for v in range(N):
            degs.append(float(smhg.hyperdegree(v, 0, weights)))
            strs.append(float(smhg.strength(v, 0, weights)))
            ccs.append(float(smhg.clustering(v, 0, 1, weights)))

    record['stage'].append(stage)
    record['avg_deg'].append(float(np.mean(degs)))
    record['std_deg'].append(float(np.std(degs)))
    record['avg_str'].append(float(np.mean(strs)))
    record['std_str'].append(float(np.std(strs)))
    record['avg_cc'].append(float(np.mean(ccs)))
    record['std_cc'].append(float(np.std(ccs)))
    deg_dists[str(stage)] = [round(float(x), 6) for x in degs]

    sizes = [len(e) for e in smhg.hyperedges[0]]
    avg_edge_sizes[str(stage)] = float(np.mean(sizes)) if sizes else AVG_S
    avg_edge_sq_sizes[str(stage)] = float(np.mean([s**2 for s in sizes])) if sizes else AVG_S**2

result = {
    'record': record,
    'deg_dists': deg_dists,
    'avg_edge_sizes': avg_edge_sizes,
    'avg_edge_sq_sizes': avg_edge_sq_sizes,
    'params': {
        'N': N, 'L': L, 'E_FINAL': E_FINAL,
        'AVG_S': AVG_S, 'STAGES': STAGES, 'N_MC': N_MC,
    },
}

out_path = os.path.join(DATA_DIR, 'fig8_data.json.gz')
with gzip.open(out_path, 'wt', encoding='utf-8') as f:
    json.dump(result, f)
print(f"[exp_fig8] Done -> {out_path}")

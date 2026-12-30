"""
Experiment for Figure 2 – Measure distribution data on SMHG-S.
Output: data/fig2_data.json.gz
"""
import os, sys, json
import gzip
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

from core.smhg_model import SMHG, compute_true_distribution

print("[exp_fig2] Creating SMHG-S and computing measure distributions ...")

smhg = SMHG(n_nodes=200, n_layers=4, hyperedges_per_layer=400,
             avg_size=4.1, weight_dist='beta', weight_params=(2, 5), seed=42)

measures = ['hyperdegree', 'strength', 'overlap', 'clustering']
layer = 0
n_iter = 500
mu_w = 2.0 / 7.0

result = {}
for measure in measures:
    print(f"  Computing {measure} ...")
    dist = compute_true_distribution(smhg, measure, layer, n_iter=n_iter, seed=99)

    # theoretical expected value
    if measure == 'hyperdegree':
        degrees = [len([e for e in smhg.hyperedges[layer] if v in e])
                   for v in range(smhg.n)]
        theo_mean = float(np.mean(degrees) * mu_w)
    elif measure == 'strength':
        sizes = [sum(len(e) for e in smhg.hyperedges[layer] if v in e)
                 for v in range(smhg.n)]
        theo_mean = float(np.mean(sizes) * mu_w)
    else:
        theo_mean = None

    result[measure] = {
        'dist': [round(float(x), 6) for x in dist],
        'theo_mean': theo_mean,
        'obs_mean': round(float(np.mean(dist)), 6),
        'obs_std': round(float(np.std(dist)), 6),
    }

out_path = os.path.join(DATA_DIR, 'fig2_data.json.gz')
with gzip.open(out_path, 'wt', encoding='utf-8') as f:
    json.dump(result, f)
print(f"[exp_fig2] Done → {out_path}")

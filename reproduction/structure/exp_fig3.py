"""
Experiment for Figure 3 – Weight distribution sensitivity analysis.
Output: data/fig3_data.json.gz
"""
import os, sys, json
import gzip
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

from core.smhg_model import SMHG, compute_true_distribution

print("[exp_fig3] Running weight sensitivity experiments ...")

CONFIGS = [
    {'label': 'Beta(2,5)',     'dist': 'beta',        'params': (2, 5),     'mu': 2.0/7.0, 'var': 2.0 * 5.0 / (7.0**2 * 8.0)},
    {'label': 'Exp(1)',        'dist': 'exponential',  'params': (1.0,),     'mu': 1.0,     'var': 1.0},
    {'label': 'Uniform(0,1)',  'dist': 'uniform',      'params': (0, 1),     'mu': 0.5,     'var': 1.0/12.0},
    {'label': 'Beta(0.5,0.5)', 'dist': 'beta',         'params': (0.5, 0.5), 'mu': 0.5,     'var': 1.0/8.0},
]

n_nodes, n_layers, E_per_layer, avg_size = 50, 3, 80, 3.2
n_iter = 500
layer = 0

results = []
for cfg in CONFIGS:
    print(f"  Config: {cfg['label']} ...")
    smhg = SMHG(n_nodes=n_nodes, n_layers=n_layers,
                 hyperedges_per_layer=E_per_layer, avg_size=avg_size,
                 weight_dist=cfg['dist'], weight_params=cfg['params'], seed=42)

    hd = compute_true_distribution(smhg, 'hyperdegree', layer, n_iter=n_iter, seed=99)
    st = compute_true_distribution(smhg, 'strength',    layer, n_iter=n_iter, seed=99)

    # Topology-dependent theoretical stats
    degrees = [len([e for e in smhg.hyperedges[layer] if v in e])
               for v in range(smhg.n)]
    mean_d = float(np.mean(degrees))
    theo_mean = mean_d * cfg['mu']
    theo_std  = float(np.sqrt(mean_d * cfg['var']))

    rec = {
        'label':   cfg['label'],
        'hd_dist': [round(float(x), 6) for x in hd],
        'st_dist': [round(float(x), 6) for x in st],
        'hd_mean_obs':  round(float(np.mean(hd)), 6),
        'hd_std_obs':   round(float(np.std(hd)), 6),
        'hd_mean_theo': round(theo_mean, 6),
        'hd_std_theo':  round(theo_std, 6),
        'str_mean_obs': round(float(np.mean(st)), 6),
        'str_std_obs':  round(float(np.std(st)), 6),
        'mu': cfg['mu'],
        'var': cfg['var'],
    }
    results.append(rec)

out_path = os.path.join(DATA_DIR, 'fig3_data.json.gz')
with gzip.open(out_path, 'wt', encoding='utf-8') as f:
    json.dump(results, f)
print(f"[exp_fig3] Done -> {out_path}")

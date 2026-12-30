"""
Experiment for Figure 4 – Theoretical validation: scaling laws + CLT.
Output: data/fig4_data.json.gz
"""
import os, sys, json
import gzip
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

from core.smhg_model import SMHG, compute_true_distribution

print("[exp_fig4] Theoretical validation experiments ...")

mu_w = 2.0 / 7.0
var_w = 2.0 * 5.0 / (7.0**2 * 8.0)  # Beta(2, 5)
avg_size = 3.2
n_nodes = 100
n_layers = 3
n_reps = 30
n_iter = 500

# ============================================================
# (a) & (d): Scaling of E[D] and E[S] with E
# ============================================================
E_vals = list(range(20, 201, 20))
obs_D_means, obs_D_stds = [], []
obs_S_means, obs_S_stds = [], []
theo_D, theo_S = [], []
edge_sq_moment = []

for E in E_vals:
    print(f"  Scaling E={E} ...")
    D_means, S_means, edge_sq_rep = [], [], []
    for rep in range(n_reps):
        smhg = SMHG(n_nodes=n_nodes, n_layers=n_layers,
                     hyperedges_per_layer=E, avg_size=avg_size,
                     weight_dist='beta', weight_params=(2, 5),
                     seed=1000 + rep)
        edge_sq_rep.append(float(np.mean([len(e) ** 2
                                           for e in smhg.hyperedges[0]])))
        vals_d, vals_s = [], []
        rng = np.random.RandomState(2000 + rep)
        for _ in range(50):
            weights = rng.beta(2, 5, size=len(smhg.hyperedges[0]))
            for v in range(smhg.n):
                d_val = sum(weights[j] for j, e in enumerate(smhg.hyperedges[0]) if v in e)
                s_val = sum(len(e) * weights[j] for j, e in enumerate(smhg.hyperedges[0]) if v in e)
                vals_d.append(d_val)
                vals_s.append(s_val)
        D_means.append(np.mean(vals_d))
        S_means.append(np.mean(vals_s))

    obs_D_means.append(float(np.mean(D_means)))
    obs_D_stds.append(float(np.std(D_means)))
    obs_S_means.append(float(np.mean(S_means)))
    obs_S_stds.append(float(np.std(S_means)))
    theo_D.append(float(E * avg_size / n_nodes * mu_w))
    edge_sq_moment.append(float(np.mean(edge_sq_rep)))
    theo_S.append(float(E * edge_sq_moment[-1] / n_nodes * mu_w))

# ============================================================
# (b): Lyapunov CLT validation
# ============================================================
print("  Lyapunov CLT validation ...")
L_vals = [3, 10, 50]
layer_dists = [
    ('beta',    (2, 5),  mu_w,    var_w),
    ('exp',     (1.0,),  1.0,     1.0),
    ('uniform', (0, 1),  0.5,     1.0/12.0),
]

clt_data = {}
for L in L_vals:
    print(f"    L={L} ...")
    smhg = SMHG(n_nodes=50, n_layers=L, hyperedges_per_layer=80,
                 avg_size=3.2, weight_dist='beta', weight_params=(2, 5), seed=42)

    layer_configs = []
    for alpha in range(L):
        dist_name, dist_params, mu_l, var_l = layer_dists[alpha % len(layer_dists)]
        d_alpha = len([e for e in smhg.hyperedges[alpha] if 0 in e])
        layer_configs.append((dist_name, dist_params, mu_l, var_l, d_alpha))

    agg_samples = []
    rng = np.random.RandomState(123)
    for _ in range(2000):
        agg = 0.0
        for alpha in range(L):
            edges = smhg.hyperedges[alpha]
            dist_name, dist_params, _, _, _ = layer_configs[alpha]
            if dist_name == 'beta':
                weights = rng.beta(dist_params[0], dist_params[1], size=len(edges))
            elif dist_name == 'exp':
                weights = rng.exponential(dist_params[0], size=len(edges))
            else:
                weights = rng.uniform(dist_params[0], dist_params[1], size=len(edges))
            for j, e in enumerate(edges):
                if 0 in e:
                    agg += weights[j]
        agg_samples.append(agg)

    theo_mean = sum(cfg[2] * cfg[4] for cfg in layer_configs)
    theo_var  = sum(cfg[3] * cfg[4] for cfg in layer_configs)
    total_Ni  = sum(cfg[4] for cfg in layer_configs)

    clt_data[str(L)] = {
        'samples':   [round(float(x), 6) for x in agg_samples],
        'theo_mean': float(theo_mean),
        'theo_std':  float(np.sqrt(theo_var)),
        'total_Ni':  int(total_Ni),
    }

# ============================================================
# (c): Distribution evolution
# ============================================================
print("  Distribution evolution ...")
E_show = [20, 70, 140, 200]
evo_dists = {}
for E in E_show:
    smhg = SMHG(n_nodes=100, n_layers=3, hyperedges_per_layer=E,
                 avg_size=3.2, weight_dist='beta', weight_params=(2, 5), seed=42)
    dist = compute_true_distribution(smhg, 'hyperdegree', 0, n_iter=300, seed=99)
    evo_dists[str(E)] = [round(float(x), 6) for x in dist]

# ============================================================
# Save
# ============================================================
out = {
    'scaling': {
        'E_vals': E_vals,
        'obs_D_means': obs_D_means, 'obs_D_stds': obs_D_stds,
        'obs_S_means': obs_S_means, 'obs_S_stds': obs_S_stds,
        'theo_D': theo_D, 'theo_S': theo_S,
        'edge_sq_moment': edge_sq_moment,
    },
    'clt': clt_data,
    'evolution': evo_dists,
    'L_vals': L_vals,
    'E_show': E_show,
}
out_path = os.path.join(DATA_DIR, 'fig4_data.json.gz')
with gzip.open(out_path, 'wt', encoding='utf-8') as f:
    json.dump(out, f)
print(f"[exp_fig4] Done -> {out_path}")

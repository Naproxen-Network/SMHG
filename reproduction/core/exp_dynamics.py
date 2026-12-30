"""
Experiment for dynamics figures – SIS epidemic dynamics under four network
representations, tested on six networks.

Real-world:  Senate, House
Synthetic:   SMHG, BA-Hypergraph, WS-Hypergraph, ER-Hypergraph

Output: data/dynamics_data.json
"""

import os, sys, json
import numpy as np
import scipy.sparse as sp

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'structure', 'data')
os.makedirs(DATA_DIR, exist_ok=True)

from core.senate_loader import build_senate_smhg, build_house_smhg
from core.smhg_model import SMHG


# ====================================================================
#  Hypergraph builders for BA, WS, ER
# ====================================================================

def _empty_hypergraph(n, L, seed=42):
    rng = np.random.RandomState(seed)
    hg = object.__new__(SMHG)
    hg.n = n; hg.L = L
    hg.weight_dist = 'beta'; hg.weight_params = (2, 5)
    hg.rng = rng; hg.hyperedges = {}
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


# ====================================================================
#  Sparse-structure builders
# ====================================================================

def build_incidence(hyperedges_dict, n):
    rows, cols, sizes = [], [], []
    idx = 0
    for alpha in sorted(hyperedges_dict):
        for e in hyperedges_dict[alpha]:
            for v in e:
                rows.append(v); cols.append(idx)
            sizes.append(len(e))
            idx += 1
    B = sp.csc_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n, idx))
    return B, np.array(sizes, dtype=np.float64)


def build_adjacency(hyperedges_dict, n):
    rows, cols = [], []
    for alpha in sorted(hyperedges_dict):
        for e in hyperedges_dict[alpha]:
            m = list(e)
            for i in range(len(m)):
                for j in range(i + 1, len(m)):
                    rows.extend([m[i], m[j]])
                    cols.extend([m[j], m[i]])
    A = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n, n))
    A.data[:] = 1.0
    return A


# ====================================================================
#  Vectorised SIS simulators
# ====================================================================

def sis_pairwise(A, n, beta, gamma, T, n_init=5, seed=0):
    rng = np.random.RandomState(seed)
    state = np.zeros(n)
    deg = np.array(A.sum(1)).ravel()
    active = np.where(deg > 0)[0]
    seeds = rng.choice(active, min(n_init, len(active)), replace=False)
    state[seeds] = 1.0
    prev = [state.sum() / n]
    for _ in range(T):
        rec = (rng.random(n) < gamma) & (state == 1)
        ns = state.copy(); ns[rec] = 0
        pressure = np.array(A.dot(state)).ravel()
        p_inf = 1.0 - (1.0 - beta) ** pressure
        ns[(ns == 0) & (rng.random(n) < p_inf)] = 1
        state = ns; prev.append(state.sum() / n)
    return np.asarray(prev)


def sis_hypergraph(B, sizes, n, beta, gamma, T,
                   weights=None, theta=0.25, n_init=5, seed=0,
                   weight_dist=None, weight_params=None):
    """SIS on hypergraph with threshold-based group contagion.

    Weight modes
    ------------
    - weights=None, weight_dist=None  → unit weights (ML / SL)
    - weights=array                   → quenched (fixed for all T steps)
    - weight_dist + weight_params     → **annealed** (resampled every step)
    """
    rng = np.random.RandomState(seed)
    M = B.shape[1]
    annealed = (weight_dist is not None and weight_params is not None)
    if not annealed:
        w = np.ones(M) if weights is None else weights

    state = np.zeros(n)
    deg = np.array(B.sum(1)).ravel()
    active = np.where(deg > 0)[0]
    seeds = rng.choice(active, min(n_init, len(active)), replace=False)
    state[seeds] = 1.0
    prev = [state.sum() / n]
    for _ in range(T):
        if annealed:
            if weight_dist == 'beta':
                w = rng.beta(*weight_params, size=M)
            elif weight_dist == 'exponential':
                w = rng.exponential(weight_params[0], size=M)
            else:
                w = rng.uniform(0, 1, size=M)
        rec = (rng.random(n) < gamma) & (state == 1)
        ns = state.copy(); ns[rec] = 0
        frac = np.array(B.T.dot(state)).ravel() / sizes
        active_e = (frac >= theta).astype(np.float64)
        pressure = np.array(B.dot(active_e * w)).ravel()
        p_inf = np.clip(1.0 - (1.0 - beta) ** pressure, 0, 1)
        ns[(ns == 0) & (rng.random(n) < p_inf)] = 1
        state = ns; prev.append(state.sum() / n)
    return np.asarray(prev)


def find_threshold(bs, ps, cutoff=0.02):
    for i, p in enumerate(ps):
        if p > cutoff:
            if i == 0:
                return bs[0]
            b0, b1 = bs[i - 1], bs[i]
            p0, p1 = ps[i - 1], ps[i]
            return b0 + (cutoff - p0) * (b1 - b0) / (p1 - p0 + 1e-12)
    return bs[-1]


# ====================================================================
#  Generic experiment runner
# ====================================================================

def run_experiment(smhg, label, gamma, theta, T, n_init, betas, n_runs):
    N = smhg.n
    B_full,   sz_full   = build_incidence(smhg.hyperedges, N)
    B_single, sz_single = build_incidence({0: smhg.hyperedges[0]}, N)
    A_pw = build_adjacency(smhg.hyperedges, N)

    w_dist   = smhg.weight_dist
    w_params = smhg.weight_params

    E_0     = len(smhg.hyperedges[0])
    E_total = sum(len(v) for v in smhg.hyperedges.values())
    w_ml    = E_0 / max(E_total, 1)
    ml_weights = np.full(B_full.shape[1], w_ml)

    print(f"  [{label}] N={N}, L={smhg.L}, "
          f"PW edges={A_pw.nnz // 2}, "
          f"total hedges={E_total}, "
          f"weight_dist={w_dist}{w_params} (annealed), "
          f"ML w_budget={w_ml:.4f}")

    nb = len(betas)
    prev_pw, prev_sl, prev_ml = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    prev_sm_mu, prev_sm_sig   = np.zeros(nb), np.zeros(nb)

    for bi, beta in enumerate(betas):
        if bi % 5 == 0:
            print(f"  [{label}]   beta={beta:.4f}  ({bi+1}/{nb})")
        buf_pw, buf_sl, buf_ml, buf_sm = [], [], [], []
        for r in range(n_runs):
            s = r * 1000 + bi
            buf_pw.append(sis_pairwise(A_pw, N, beta, gamma, T, n_init, s)
                          [-50:].mean())
            buf_sl.append(sis_hypergraph(B_single, sz_single, N, beta, gamma, T,
                                         theta=theta, n_init=n_init, seed=s)
                          [-50:].mean())
            buf_ml.append(sis_hypergraph(B_full, sz_full, N, beta, gamma, T,
                                         weights=ml_weights,
                                         theta=theta, n_init=n_init, seed=s)
                          [-50:].mean())
            buf_sm.append(sis_hypergraph(B_full, sz_full, N, beta, gamma, T,
                                         theta=theta, n_init=n_init, seed=s,
                                         weight_dist=w_dist,
                                         weight_params=w_params)
                          [-50:].mean())
        prev_pw[bi]    = np.mean(buf_pw)
        prev_sl[bi]    = np.mean(buf_sl)
        prev_ml[bi]    = np.mean(buf_ml)
        prev_sm_mu[bi] = np.mean(buf_sm)
        prev_sm_sig[bi] = np.std(buf_sm)

    thr = {
        'PW': float(find_threshold(betas, prev_pw)),
        'SL': float(find_threshold(betas, prev_sl)),
        'ML': float(find_threshold(betas, prev_ml)),
        'SM': float(find_threshold(betas, prev_sm_mu)),
    }
    print(f"  [{label}] Thresholds  PW={thr['PW']:.4f}  SL={thr['SL']:.4f}  "
          f"ML={thr['ML']:.4f}  SM={thr['SM']:.4f}")

    # Pick trajectory beta near SMHG transition
    idx_crit = None
    for target in [0.20, 0.15, 0.25, 0.10, 0.30, 0.35, 0.05]:
        candidate = np.argmin(np.abs(prev_sm_mu - target))
        if prev_sm_mu[candidate] > 0.02:
            idx_crit = candidate
            break
    if idx_crit is None:
        nonzero = np.where(prev_sm_mu > 0.005)[0]
        if len(nonzero) > 0:
            idx_crit = nonzero[-1]
        else:
            idx_crit = nb * 2 // 3
    beta_c = float(betas[idx_crit])
    print(f"  [{label}] Trajectory beta = {beta_c:.4f}")

    ts_pw = sis_pairwise(A_pw, N, beta_c, gamma, T, n_init, seed=0)
    ts_sl = sis_hypergraph(B_single, sz_single, N, beta_c, gamma, T,
                            theta=theta, n_init=n_init, seed=0)
    ts_ml = sis_hypergraph(B_full, sz_full, N, beta_c, gamma, T,
                            weights=ml_weights,
                            theta=theta, n_init=n_init, seed=0)
    ts_sm_all = []
    for r in range(25):
        ts_sm_all.append(
            sis_hypergraph(B_full, sz_full, N, beta_c, gamma, T,
                           theta=theta, n_init=n_init, seed=r,
                           weight_dist=w_dist, weight_params=w_params))
    ts_sm_arr  = np.array(ts_sm_all)
    ts_sm_mean = ts_sm_arr.mean(0)
    ts_sm_lo   = np.percentile(ts_sm_arr, 10, axis=0)
    ts_sm_hi   = np.percentile(ts_sm_arr, 90, axis=0)

    return {
        'betas':      [float(b) for b in betas],
        'N': N, 'T': T,
        'beta_c':     beta_c,
        'prev_pw':    [float(x) for x in prev_pw],
        'prev_sl':    [float(x) for x in prev_sl],
        'prev_ml':    [float(x) for x in prev_ml],
        'prev_sm_mu': [float(x) for x in prev_sm_mu],
        'prev_sm_sig':[float(x) for x in prev_sm_sig],
        'ts_pw':      [float(x) for x in ts_pw],
        'ts_sl':      [float(x) for x in ts_sl],
        'ts_ml':      [float(x) for x in ts_ml],
        'ts_sm_mean': [float(x) for x in ts_sm_mean],
        'ts_sm_lo':   [float(x) for x in ts_sm_lo],
        'ts_sm_hi':   [float(x) for x in ts_sm_hi],
        'thr':        thr,
    }


# ====================================================================
#  Build all six networks and run experiments
# ====================================================================
if __name__ == '__main__':
    gamma  = 0.3
    theta  = 0.25
    T      = 200
    n_init = 10
    n_runs = 40

    SYNTH_N = 300
    SYNTH_L = 2
    CLASSICAL_L = 3
    SYNTH_E = 200
    SYNTH_S = 6.0

    networks = []

    print("=" * 60 + "\n  (1) U.S. SENATE\n" + "=" * 60)
    smhg_senate, _ = build_senate_smhg(seed=42, max_edges_per_layer=650)
    networks.append(('U.S. Senate', smhg_senate,
                     np.linspace(0.001, 0.25, 50)))

    print("\n" + "=" * 60 + "\n  (2) U.S. HOUSE\n" + "=" * 60)
    smhg_house, _ = build_house_smhg(seed=42, max_edges_per_layer=650)
    networks.append(('U.S. House', smhg_house,
                     np.linspace(0.001, 0.25, 50)))

    print("\n" + "=" * 60 + "\n  (3) SYNTHETIC SMHG\n" + "=" * 60)
    smhg_synth = SMHG(n_nodes=SYNTH_N, n_layers=SYNTH_L,
                       hyperedges_per_layer=SYNTH_E, avg_size=SYNTH_S,
                       weight_dist='beta', weight_params=(2, 5), seed=99)
    networks.append(('SMHG (synthetic)', smhg_synth,
                     np.linspace(0.005, 0.45, 50)))

    print("\n" + "=" * 60 + "\n  (4) BA-HYPERGRAPH\n" + "=" * 60)
    ba = build_ba_hypergraph(SYNTH_N, CLASSICAL_L, SYNTH_E, SYNTH_S, seed=42)
    networks.append(('BA-Hypergraph', ba,
                     np.linspace(0.005, 0.45, 50)))

    print("\n" + "=" * 60 + "\n  (5) WS-HYPERGRAPH\n" + "=" * 60)
    ws = build_ws_hypergraph(SYNTH_N, CLASSICAL_L, SYNTH_E, SYNTH_S,
                             p_rewire=0.1, seed=42)
    networks.append(('WS-Hypergraph', ws,
                     np.linspace(0.005, 0.45, 50)))

    print("\n" + "=" * 60 + "\n  (6) ER-HYPERGRAPH\n" + "=" * 60)
    er = build_er_hypergraph(SYNTH_N, CLASSICAL_L, SYNTH_E, SYNTH_S, seed=42)
    networks.append(('ER-Hypergraph', er,
                     np.linspace(0.005, 0.45, 50)))

    results = []
    for name, smhg, betas in networks:
        res = run_experiment(smhg, name, gamma, theta, T, n_init, betas, n_runs)
        results.append({'name': name, 'data': res})

    output = {
        'gamma': gamma,
        'theta': theta,
        'T': T,
        'n_init': n_init,
        'n_runs': n_runs,
        'fig_a_indices': [0, 1, 2],
        'fig_b_indices': [3, 4, 5],
        'results': results,
    }
    out_path = os.path.join(DATA_DIR, 'dynamics_data.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f)
    print(f"\n[exp_dynamics] Done -> {out_path}")

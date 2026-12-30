"""Four-representation phase curves for Figs. 5–6, S8 and S50–S58."""
import argparse
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
REFERENCE = HERE / "reference"
MAIN_FOUR = ("U.S. Senate", "Web of Life", "HCP Brain", "London Transport")
SI_NETWORKS = ("U.S. House", "SocioPatterns School", "BBC Pandemic",
               "IWDB Food Web", "NeuroData Connectome", "European Air",
               "HS", "IMDB", "MAG-10")


def senate():
    """Use the same 400 bills as the paired Senate crossing experiment."""
    with np.load(HERE.parents[1] / "CODE/data/congress.npz", allow_pickle=False) as a:
        groups = np.split(a["Senate_members"], np.cumsum(a["Senate_sizes"])[:-1])
        committee_count = int(a["Senate_layers"][0])
        edges = {0: groups[:committee_count], 1: [groups[i] for i in a["Senate_sync_bills"]]}
        return SimpleNamespace(n=int(a["Senate_nodes"]), L=2, hyperedges=edges,
                               weight_dist="beta", weight_params=(2, 5))


def networks():
    """Delay external loaders so archived results can be checked independently."""
    from core.cross_domain_loaders import (
        build_sociopatterns_school, build_bbc_pandemic, build_web_of_life,
        build_iwdb_food_web, build_hcp_brain, build_neurodata_connectome,
        build_london_transport, build_european_air,
    )
    from core.senate_loader import build_house_smhg
    from core.multiplex_hgx_loader import build_hs_smhg, build_mag10_smhg, build_imdb_smhg
    return {
        "U.S. Senate": senate,
        "U.S. House": lambda: build_house_smhg(seed=42, max_edges_per_layer=400)[0],
        "SocioPatterns School": lambda: build_sociopatterns_school(seed=42)[0],
        "BBC Pandemic": lambda: build_bbc_pandemic(seed=42)[0],
        "Web of Life": lambda: build_web_of_life(seed=42)[0],
        "IWDB Food Web": lambda: build_iwdb_food_web(seed=42)[0],
        "HCP Brain": lambda: build_hcp_brain(seed=42)[0],
        "NeuroData Connectome": lambda: build_neurodata_connectome(seed=42)[0],
        "London Transport": lambda: build_london_transport(seed=42)[0],
        "European Air": lambda: build_european_air(seed=42)[0],
        "HS": lambda: build_hs_smhg(seed=42, subset="dyn")[0],
        "IMDB": lambda: build_imdb_smhg(seed=42, subset="dyn")[0],
        "MAG-10": lambda: build_mag10_smhg(seed=42, subset="dyn")[0],
    }


def build_benchmarks():
    from core.exp_dynamics import build_ba_hypergraph, build_er_hypergraph, build_ws_hypergraph
    from core.smhg_model import SMHG
    n = 300
    edges_per_layer = 200
    avg_size = 6.0
    return [
        (
            "Synthetic SMHG",
            SMHG(
                n_nodes=n,
                n_layers=2,
                hyperedges_per_layer=edges_per_layer,
                avg_size=avg_size,
                weight_dist="beta",
                weight_params=(2, 5),
                seed=99,
            ),
        ),
        (
            "BA-Hypergraph",
            build_ba_hypergraph(
                n, 3, edges_per_layer, avg_size, seed=42
            ),
        ),
        (
            "WS-Hypergraph",
            build_ws_hypergraph(
                n, 3, edges_per_layer, avg_size, p_rewire=0.1, seed=42
            ),
        ),
        (
            "ER-Hypergraph",
            build_er_hypergraph(
                n, 3, edges_per_layer, avg_size, seed=42
            ),
        ),
    ]


def build_adjacency(he_dict, n):
    rows, cols = [], []
    for a in sorted(he_dict):
        for e in he_dict[a]:
            m = list(e)
            for i in range(len(m)):
                for j in range(i + 1, len(m)):
                    rows.extend([m[i], m[j]])
                    cols.extend([m[j], m[i]])
    if not rows:
        return sp.csr_matrix((n, n))
    A = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n, n))
    A.data[:] = 1.0
    return A


def build_incidence(he_dict, n):
    rows, cols, sizes = [], [], []
    idx = 0
    for a in sorted(he_dict):
        for e in he_dict[a]:
            for v in e:
                rows.append(v)
                cols.append(idx)
            sizes.append(len(e))
            idx += 1
    if not rows:
        return sp.csc_matrix((n, 0)), np.zeros(0)
    B = sp.csc_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(n, idx))
    return B, np.array(sizes, dtype=np.float64)


# ====================================================================
#  Vectorised Kuramoto integrators
# ====================================================================
def kuramoto_pw(A, n, K, T=10.0, dt=0.1, seed=0):
    """Pairwise Kuramoto on adjacency A. Returns r(t)."""
    rng = np.random.RandomState(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    omega = rng.standard_normal(n) * 0.5
    ns = int(T / dt)
    deg = np.array(A.sum(1)).ravel()
    deg_safe = np.maximum(deg, 1.0)
    order = np.empty(ns)
    for t in range(ns):
        order[t] = np.abs(np.mean(np.exp(1j * theta)))
        sin_th, cos_th = np.sin(theta), np.cos(theta)
        coupling = A.dot(sin_th) * cos_th - A.dot(cos_th) * sin_th
        theta += dt * (omega + K * coupling / deg_safe)
    return order


def kuramoto_hg(B, inv_sizes, n, K, T=10.0, dt=0.1,
                weights=None, seed=0,
                weight_dist=None, weight_params=None):
    """Higher-order Kuramoto on incidence B; if (weight_dist, weight_params)
    is given, weights are annealed (re-sampled at every Euler step), which
    is the SMHG dynamics."""
    rng = np.random.RandomState(seed)
    M = B.shape[1]
    annealed = weight_dist is not None and weight_params is not None
    if not annealed:
        w = np.ones(M) if weights is None else weights
    theta = rng.uniform(0, 2 * np.pi, n)
    omega = rng.standard_normal(n) * 0.5
    ns = int(T / dt)
    B_csr = B.tocsr()
    B_T = B.T.tocsr()
    he_deg = np.array(B_csr.dot(np.ones(M))).ravel()
    he_deg_safe = np.maximum(he_deg, 1.0)
    order = np.empty(ns)
    for t in range(ns):
        order[t] = np.abs(np.mean(np.exp(1j * theta)))
        if annealed:
            w = rng.beta(*weight_params, size=M)
        sin_th, cos_th = np.sin(theta), np.cos(theta)
        edge_sin = np.array(B_T.dot(sin_th)).ravel()
        edge_cos = np.array(B_T.dot(cos_th)).ravel()
        eff = w * inv_sizes
        node_sin = np.array(B_csr.dot(edge_sin * eff)).ravel()
        node_cos = np.array(B_csr.dot(edge_cos * eff)).ravel()
        coupling = node_sin * cos_th - node_cos * sin_th
        theta += dt * (omega + K * coupling / he_deg_safe)
    return order


def estimate_kc(K_arr, r_arr, threshold=0.3):
    """Smallest K such that smoothed r*(K) crosses threshold."""
    r = np.asarray(r_arr, dtype=np.float64)
    K = np.asarray(K_arr, dtype=np.float64)
    if len(r) >= 5:
        r_s = r.copy()
        for i in range(1, len(r) - 1):
            r_s[i] = 0.25 * r[i - 1] + 0.5 * r[i] + 0.25 * r[i + 1]
    else:
        r_s = r
    above = np.where(r_s >= threshold)[0]
    if len(above) == 0:
        return float('nan')
    i = above[0]
    if i == 0:
        return float(K[0])
    K0, K1 = K[i - 1], K[i]
    r0, r1 = r_s[i - 1], r_s[i]
    if r1 == r0:
        return float(K1)
    frac = (threshold - r0) / (r1 - r0)
    return float(K0 + frac * (K1 - K0))


# ====================================================================
#  Per-network sweep
# ====================================================================
def run_network(smhg, name, couplings, T, dt, n_runs, n_series):
    N = smhg.n
    A = build_adjacency(smhg.hyperedges, N)
    B_full, sz_full = build_incidence(smhg.hyperedges, N)
    B_single, sz_single = build_incidence({0: smhg.hyperedges[0]}, N)
    inv_full = 1.0 / np.maximum(sz_full, 1.0)
    inv_single = 1.0 / np.maximum(sz_single, 1.0)
    wd, wp = smhg.weight_dist, smhg.weight_params
    E_0 = len(smhg.hyperedges[0])
    E_total = sum(len(v) for v in smhg.hyperedges.values())
    w_ml = E_0 / max(E_total, 1)
    ml_weights = np.full(B_full.shape[1], w_ml)

    nc = len(couplings)
    tail = max(5, int(0.30 * T / dt))
    r_pw = np.zeros(nc); r_sl = np.zeros(nc)
    r_ml = np.zeros(nc); r_sm = np.zeros(nc)
    s_pw = np.zeros(nc); s_sl = np.zeros(nc)
    s_ml = np.zeros(nc); s_sm = np.zeros(nc)

    print(f'    [{name}] N={N} L={smhg.L}  E_0={E_0}  E_total={E_total}  '
          f'W_ML={w_ml:.4f}  sweep nK={nc} runs={n_runs}')
    t0 = time.time()
    for ci, K in enumerate(couplings):
        bp, bs, bm, bsm = [], [], [], []
        for r in range(n_runs):
            seed = r * 1000 + ci
            bp.append(kuramoto_pw(A, N, K, T, dt, seed)[-tail:].mean())
            bs.append(kuramoto_hg(B_single, inv_single, N, K, T, dt,
                                  seed=seed)[-tail:].mean())
            bm.append(kuramoto_hg(B_full, inv_full, N, K, T, dt,
                                  weights=ml_weights,
                                  seed=seed)[-tail:].mean())
            bsm.append(kuramoto_hg(B_full, inv_full, N, K, T, dt,
                                   seed=seed,
                                   weight_dist=wd,
                                   weight_params=wp)[-tail:].mean())
        r_pw[ci], s_pw[ci] = np.mean(bp), np.std(bp)
        r_sl[ci], s_sl[ci] = np.mean(bs), np.std(bs)
        r_ml[ci], s_ml[ci] = np.mean(bm), np.std(bm)
        r_sm[ci], s_sm[ci] = np.mean(bsm), np.std(bsm)
    elapsed = time.time() - t0
    print(f'    [{name}] sweep done in {elapsed:.1f}s')

    Kc = {
        'PW':   estimate_kc(couplings, r_pw),
        'SL':   estimate_kc(couplings, r_sl),
        'ML':   estimate_kc(couplings, r_ml),
        'SMHG': estimate_kc(couplings, r_sm),
    }
    print(f'    [{name}] K_c PW={Kc["PW"]} SL={Kc["SL"]} '
          f'ML={Kc["ML"]} SMHG={Kc["SMHG"]}')


    summary = {
        'name': name, 'N': int(N), 'L': int(smhg.L), 'E_0': int(E_0),
        'E_total': int(E_total), 'W_ML': float(w_ml),
        'couplings': couplings.tolist(),
        'r_pw': r_pw.tolist(), 'r_sl': r_sl.tolist(),
        'r_ml': r_ml.tolist(), 'r_sm': r_sm.tolist(),
        's_pw': s_pw.tolist(), 's_sl': s_sl.tolist(),
        's_ml': s_ml.tolist(), 's_sm': s_sm.tolist(),
        'Kc': {k: (None if np.isnan(v) else float(v)) for k, v in Kc.items()},
    }
    if n_series:
        # The four panels in Fig. 6 use 40 fresh trajectories at the SMHG crossing.
        coupling = Kc["SMHG"]
        if not np.isfinite(coupling):
            raise ValueError(f"No SMHG crossing for {name}")
        trajectories = np.array([
            kuramoto_hg(B_full, inv_full, N, coupling, 5*T, dt,
                        seed=10000+i, weight_dist=wd, weight_params=wp)
            for i in range(n_series)
        ])
        summary.update(K_emp=float(coupling), ts_mean=trajectories.mean(axis=0).tolist(),
                       ts_lo=np.percentile(trajectories, 10, axis=0).tolist(),
                       ts_hi=np.percentile(trajectories, 90, axis=0).tolist())
    return summary


def sweep(graph, name):
    # T, K maximum, number of K values, runs for each K
    settings = {"HS": (10, 14, 22, 4), "IMDB": (8, 14, 18, 3), "MAG-10": (8, 14, 18, 3)}
    horizon, stop, count, runs = settings.get(name, (10, 16, 30, 6))
    grid = np.linspace(0.2, stop, count)
    return run_network(graph, name, grid, horizon, 0.1, runs, 40 if name in MAIN_FOUR else 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("main", "all", "synthetic", "network"))
    parser.add_argument("--network", choices=MAIN_FOUR+SI_NETWORKS, action="append")
    parser.add_argument("--out", type=Path, default=Path("results/synchronization"))
    args = parser.parse_args()
    if (args.suite == "network") != bool(args.network):
        parser.error("Use one or more --network options only with the network suite.")
    if args.suite == "synthetic":
        filename = "kuramoto_synthetic.json"
        results = [run_network(model, name, np.linspace(0.2, 8.0, 40), 15., .1, 12, 0)
                   for name, model in build_benchmarks()]
    else:
        filename = "kuramoto_all.json"
        builders = networks()
        names = args.network or (MAIN_FOUR if args.suite == "main" else list(builders))
        results = [sweep(builders[name](), name) for name in names]
    args.out.mkdir(exist_ok=True, parents=True)
    target = args.out / filename
    target.write_text(json.dumps(dict(results=results), indent=1, allow_nan=False)+"\n")
    print(target)


if __name__ == "__main__":
    main()

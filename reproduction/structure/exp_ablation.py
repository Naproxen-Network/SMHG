"""
Experiment: Ablation study – SMHG structural measures vs traditional pairwise
centrality metrics (degree centrality, betweenness centrality).

For each network (U.S. Senate, Synthetic SMHG), this computes:
  - Per-node SMHG measures (averaged over MC weight realisations):
      aggregate hyperdegree, strength, overlap, clustering
  - Per-node pairwise centrality (from clique-expansion projection):
      degree centrality, betweenness centrality
  - Spearman rank correlation matrix between all six measures
  - Top-K overlap fractions for measure-pair comparisons

Output: data/ablation_data.json
"""

import os, sys, json, time
import numpy as np
from collections import defaultdict, deque

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

from core.smhg_model import SMHG
from core.senate_loader import build_senate_smhg


# ==================================================================
#  Pairwise projection utilities
# ==================================================================

def clique_expansion(smhg):
    """Build unweighted pairwise adjacency list from clique expansion."""
    adj = defaultdict(set)
    for alpha in range(smhg.L):
        for e in smhg.hyperedges[alpha]:
            members = list(e)
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    adj[members[i]].add(members[j])
                    adj[members[j]].add(members[i])
    return adj


def compute_degree_centrality(adj, n):
    """Degree centrality = |neighbors| / (n - 1)."""
    dc = np.zeros(n)
    for v in range(n):
        dc[v] = len(adj.get(v, set()))
    if n > 1:
        dc /= (n - 1)
    return dc


def compute_betweenness_brandes(adj, n):
    """Exact betweenness centrality via Brandes' algorithm (unweighted)."""
    bc = np.zeros(n, dtype=float)

    for s in range(n):
        S = []
        P = defaultdict(list)
        sigma = np.zeros(n)
        sigma[s] = 1.0
        d = -np.ones(n, dtype=int)
        d[s] = 0
        Q = deque([s])

        while Q:
            v = Q.popleft()
            S.append(v)
            for w in adj.get(v, set()):
                if d[w] < 0:
                    d[w] = d[v] + 1
                    Q.append(w)
                if d[w] == d[v] + 1:
                    sigma[w] += sigma[v]
                    P[w].append(v)

        delta = np.zeros(n)
        while S:
            w = S.pop()
            for v in P[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                bc[w] += delta[w]

    if n > 2:
        bc /= ((n - 1) * (n - 2))
    return bc


# ==================================================================
#  SMHG measures (per-node, averaged over MC replicates)
# ==================================================================

def compute_node_smhg_measures(smhg, n_mc=50, seed=42):
    """Compute per-node SMHG measures averaged over MC weight realisations.

    Returns aggregate measures (summed over layers) AND per-layer measures
    (kept separate for layer-decorrelation analysis).
    """
    rng = np.random.RandomState(seed)
    n = smhg.n
    L = smhg.L

    hd_per = np.zeros((n, L))
    st_per = np.zeros((n, L))
    ov = np.zeros(n)
    cl = np.zeros(n)

    for it in range(n_mc):
        if (it + 1) % 10 == 0:
            print(f"      MC replicate {it + 1}/{n_mc}")
        weights = smhg.sample_all_weights(rng=rng)

        for v in range(n):
            for alpha in range(L):
                hd_per[v, alpha] += smhg.hyperdegree(v, alpha, weights)
                st_per[v, alpha] += smhg.strength(v, alpha, weights)

            ov_vals = []
            for alpha in range(L):
                for beta in range(alpha + 1, L):
                    ov_vals.append(smhg.overlap(v, alpha, beta, weights))
            ov[v] += np.mean(ov_vals) if ov_vals else 0.0

            cl_vals = []
            for alpha in range(L):
                for beta in range(L):
                    if alpha != beta:
                        cl_vals.append(smhg.clustering(v, alpha, beta, weights))
            cl[v] += np.mean(cl_vals) if cl_vals else 0.0

    hd_per /= n_mc
    st_per /= n_mc
    hd_agg = hd_per.sum(axis=1)
    st_agg = st_per.sum(axis=1)

    return {
        'hyperdegree':    hd_agg.tolist(),
        'strength':       st_agg.tolist(),
        'overlap':        (ov / n_mc).tolist(),
        'clustering':     (cl / n_mc).tolist(),
        'hyperdeg_layer': hd_per.tolist(),
        'strength_layer': st_per.tolist(),
    }


# ==================================================================
#  Spearman rank correlation
# ==================================================================

def _rankdata(x):
    """Simple rank function (average ranks for ties)."""
    arr = np.asarray(x, dtype=float)
    order = arr.argsort()
    ranks = np.empty_like(arr)
    ranks[order] = np.arange(1, len(arr) + 1, dtype=float)
    # Handle ties: average ranks
    for val in np.unique(arr):
        mask = arr == val
        if mask.sum() > 1:
            ranks[mask] = ranks[mask].mean()
    return ranks


def spearman_corr(a, b):
    """Spearman rank correlation between two arrays."""
    ra = _rankdata(a)
    rb = _rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def spearman_matrix(measures_dict):
    """Compute pairwise Spearman rank correlations between all measures."""
    names = list(measures_dict.keys())
    n_m = len(names)
    mat = np.zeros((n_m, n_m))
    for i in range(n_m):
        for j in range(n_m):
            mat[i, j] = spearman_corr(
                np.array(measures_dict[names[i]]),
                np.array(measures_dict[names[j]])
            )
    return mat.tolist(), names


# ==================================================================
#  Top-K overlap analysis
# ==================================================================

def topk_overlap(vals_a, vals_b, k_fracs=None):
    """Compute fraction of overlap in top-K nodes for a range of K."""
    n = len(vals_a)
    if k_fracs is None:
        k_fracs = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0]

    rank_a = np.argsort(np.argsort(-np.array(vals_a)))   # 0 = highest
    rank_b = np.argsort(np.argsort(-np.array(vals_b)))

    results = []
    for frac in k_fracs:
        k = max(1, int(frac * n))
        set_a = set(np.where(rank_a < k)[0])
        set_b = set(np.where(rank_b < k)[0])
        jaccard = len(set_a & set_b) / max(1, len(set_a | set_b))
        precision = len(set_a & set_b) / max(1, k)
        results.append({
            'k': k, 'frac': round(frac, 4),
            'jaccard':   round(float(jaccard), 4),
            'precision': round(float(precision), 4),
        })
    return results


# ==================================================================
#  Main pipeline for one network
# ==================================================================

def process_network(smhg, name, n_mc=50, seed=42):
    """Full ablation analysis pipeline for one network."""
    n = smhg.n
    print(f"\n  [{name}] Nodes: {n}, Layers: {smhg.L}")

    # 1. Pairwise projection and centrality
    t0 = time.time()
    print(f"  [{name}] Building pairwise projection (clique expansion) ...")
    adj = clique_expansion(smhg)
    n_edges_pw = sum(len(v) for v in adj.values()) // 2
    print(f"  [{name}] Pairwise graph: {n_edges_pw} edges")

    print(f"  [{name}] Computing degree centrality ...")
    dc = compute_degree_centrality(adj, n)

    print(f"  [{name}] Computing betweenness centrality (Brandes) ...")
    bc = compute_betweenness_brandes(adj, n)
    print(f"  [{name}] Pairwise centrality done in {time.time() - t0:.1f}s")

    # 2. SMHG measures
    t0 = time.time()
    print(f"  [{name}] Computing SMHG measures ({n_mc} MC replicates) ...")
    smhg_m = compute_node_smhg_measures(smhg, n_mc=n_mc, seed=seed)
    print(f"  [{name}] SMHG measures done in {time.time() - t0:.1f}s")

    # 3. Combine all measures.
    # Pairwise + single-layer hyperdegree are the 4 baselines that an analyst
    # could compute without any cross-layer SMHG construct; SMHG Overlap and
    # SMHG Clustering are the genuinely cross-layer measures we want to test.
    hd_layer = np.array(smhg_m['hyperdeg_layer'])  # (n, L)
    L_actual = hd_layer.shape[1]

    baselines = {
        'Degree':            dc.tolist(),
        'Betweenness':       bc.tolist(),
        'L1 Hyperdeg':       hd_layer[:, 0].tolist(),
        'L2 Hyperdeg':       (hd_layer[:, 1].tolist() if L_actual >= 2
                              else hd_layer[:, 0].tolist()),
    }
    cross_layer = {
        'SMHG Overlap':      smhg_m['overlap'],
        'SMHG Clustering':   smhg_m['clustering'],
    }
    all_measures = {**baselines, **cross_layer}

    # Keep the older (full 6-measure) Spearman matrix for archive completeness.
    legacy_measures = {
        'Degree':            dc.tolist(),
        'Betweenness':       bc.tolist(),
        'SMHG Hyperdeg':     smhg_m['hyperdegree'],
        'SMHG Strength':     smhg_m['strength'],
        'SMHG Overlap':      smhg_m['overlap'],
        'SMHG Clustering':   smhg_m['clustering'],
    }
    legacy_matrix, legacy_names = spearman_matrix(legacy_measures)

    # 4. Focused 6x6 Spearman matrix:
    #     rows/cols = [Degree, Betweenness, L1 Hyperdeg, L2 Hyperdeg,
    #                  SMHG Overlap, SMHG Clustering]
    print(f"  [{name}] Computing focused Spearman matrix (4 baselines + 2 cross-layer) ...")
    corr_matrix, measure_names = spearman_matrix(all_measures)

    # 5. Layer decorrelation: ρ between L1 and L2 hyperdegree
    if L_actual >= 2:
        layer_decorr = float(spearman_corr(hd_layer[:, 0], hd_layer[:, 1]))
    else:
        layer_decorr = float('nan')

    # 6. Within-degree-bin heterogeneity:
    #     For each quartile of pairwise degree, store the SMHG-Overlap values
    #     to demonstrate that SMHG carries info beyond degree.
    deg_arr = np.array(dc)
    ov_arr  = np.array(smhg_m['overlap'])
    edges = np.quantile(deg_arr, [0.0, 0.25, 0.5, 0.75, 1.0])
    bins = []
    for q in range(4):
        if q < 3:
            mask = (deg_arr >= edges[q]) & (deg_arr < edges[q + 1])
        else:
            mask = (deg_arr >= edges[q]) & (deg_arr <= edges[q + 1])
        if mask.sum() == 0:
            bins.append({
                'q': q + 1,
                'deg_lo': float(edges[q]),
                'deg_hi': float(edges[q + 1]),
                'overlap_values': [],
            })
        else:
            bins.append({
                'q': q + 1,
                'deg_lo': float(edges[q]),
                'deg_hi': float(edges[q + 1]),
                'overlap_values': ov_arr[mask].tolist(),
            })

    # 7. Top-K Jaccard analysis, restricted to genuinely cross-layer pairs
    k_fracs = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.75, 1.0]
    topk = {
        'Deg_vs_Overlap':    topk_overlap(all_measures['Degree'],
                                          all_measures['SMHG Overlap'], k_fracs),
        'Deg_vs_Cluster':    topk_overlap(all_measures['Degree'],
                                          all_measures['SMHG Clustering'], k_fracs),
        'Betw_vs_Overlap':   topk_overlap(all_measures['Betweenness'],
                                          all_measures['SMHG Overlap'], k_fracs),
        'Betw_vs_Cluster':   topk_overlap(all_measures['Betweenness'],
                                          all_measures['SMHG Clustering'], k_fracs),
    }

    return {
        'name':            name,
        'n_nodes':         n,
        'n_layers':        smhg.L,
        'n_edges_pw':      n_edges_pw,
        'measures':        all_measures,
        'corr_matrix':     corr_matrix,
        'measure_names':   measure_names,
        'legacy_corr':     legacy_matrix,
        'legacy_names':    legacy_names,
        'layer_decorr':    layer_decorr,
        'deg_bin_overlap': bins,
        'topk':            topk,
    }


# ==================================================================
#  Main
# ==================================================================

if __name__ == '__main__':
    print("[exp_ablation] Starting ablation study ...")

    # Network 1: U.S. Senate
    print("\n[exp_ablation] Building U.S. Senate SMHG ...")
    senate_smhg, senate_info = build_senate_smhg(seed=42, max_edges_per_layer=650)
    result_senate = process_network(senate_smhg, 'U.S. Senate', n_mc=50, seed=42)

    # Network 2: Synthetic SMHG (same parameters as dynamics experiment)
    print("\n[exp_ablation] Building Synthetic SMHG ...")
    synth_smhg = SMHG(n_nodes=300, n_layers=2, hyperedges_per_layer=200,
                       avg_size=6.0, weight_dist='beta', weight_params=(2, 5),
                       seed=42)
    result_synth = process_network(synth_smhg, 'Synthetic SMHG', n_mc=50, seed=42)

    # Save
    output = {
        'senate':    result_senate,
        'synthetic': result_synth,
    }
    out_path = os.path.join(DATA_DIR, 'ablation_data.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2)
    print(f"\n[exp_ablation] Done -> {out_path}")

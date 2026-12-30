"""Load exported layers in their original order and compute constant-weight checks."""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SAVED_DIR  = os.path.join(SCRIPT_DIR, 'results', 'saved_networks')
OUT_DIR    = os.path.join(SCRIPT_DIR, 'results', 'constant')
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------------------------------------------------
# Fixed mean weight: E[Beta(2,5)] = 2/(2+5) = 2/7
# ----------------------------------------------------------------------
MU = 2.0 / 7.0

# ----------------------------------------------------------------------
# Networks to process (eleven excluded from main Fig.~2)
# ----------------------------------------------------------------------
NETWORKS = [
    # name on disk,            human-readable label,           thematic tag
    ('Multi-HG-SocioPatterns-School',   'SocioPatterns School',  'Epidemiology'),
    ('Multi-HG-BBC-Pandemic',           'BBC Pandemic',          'Epidemiology'),
    ('Multi-HG-Web-of-Life',            'Web of Life',           'Ecology'),
    ('Multi-HG-IWDB-Food-Web',          'IWDB Food Web',         'Ecology'),
    ('Multi-HG-HCP-Brain',              'HCP Brain',             'Neuroscience'),
    ('Multi-HG-NeuroData-Connectome',   'NeuroData Connectome',  'Neuroscience'),
    ('Multi-HG-London-Transport',       'London Transport',      'Transportation'),
    ('Multi-HG-European-Air',           'European Air',          'Transportation'),
    ('Multi-HG-HS',                     'HS',                    'Face-to-face'),
    ('Multi-HG-MAG-10',                 'MAG-10',                'Scholarly'),
    ('Multi-HG-IMDB',                   'IMDB',                  'Cinema'),
]


# ----------------------------------------------------------------------
# I/O helpers
# ----------------------------------------------------------------------
def load_layer(path: str) -> list[tuple[int, ...]]:
    edges = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            edges.append(tuple(int(x) for x in parts))
    return edges


def load_network(folder: str) -> dict:
    """Return a dict with N, L, layer_names, hyperedges (list of lists of tuples)."""
    info_path = os.path.join(folder, 'info.json')
    with open(info_path, 'r', encoding='utf-8') as f:
        info = json.load(f)

    layer_names = info.get('layer_names', None)

    layers = []
    layer_files = sorted(
        [fn for fn in os.listdir(folder) if fn.startswith('layer') and fn.endswith('.txt')],
        key=lambda s: int(s[len('layer'):-len('.txt')])
    )
    for fn in layer_files:
        layers.append(load_layer(os.path.join(folder, fn)))

    if layer_names is None:
        layer_names = [f'Layer {k}' for k in range(len(layers))]

    n_nodes = info.get('N', None)
    if n_nodes is None:
        max_node = -1
        for layer in layers:
            for e in layer:
                if e:
                    max_node = max(max_node, max(e))
        n_nodes = max_node + 1

    return {
        'N': int(n_nodes),
        'L': len(layers),
        'layer_names': layer_names,
        'hyperedges': layers,
    }


# ----------------------------------------------------------------------
# Per-pair SMHG measures (mean weights mu)
# ----------------------------------------------------------------------
def build_incidence(layers: list[list[tuple[int, ...]]]) -> dict:
    """Return {(v, alpha): list of edge indices in layer alpha containing v}."""
    inc = defaultdict(list)
    for alpha, edges in enumerate(layers):
        for idx, e in enumerate(edges):
            for v in e:
                inc[(int(v), alpha)].append(idx)
    return inc


def compute_pair_measures(layers, inc, alpha, beta, n_nodes, mu=MU):
    """
    Compute per-node SMHG measures for layer pair (alpha, beta) using mean
    Beta(2,5) weights mu.  Returns six lists, each of length |N_active|.
    """
    edges_a = layers[alpha]
    edges_b = layers[beta]

    # Hyperdegree and strength (under mean weights)
    d_a = np.zeros(n_nodes, dtype=np.float64)
    d_b = np.zeros(n_nodes, dtype=np.float64)
    s_a = np.zeros(n_nodes, dtype=np.float64)
    s_b = np.zeros(n_nodes, dtype=np.float64)
    for e in edges_a:
        sz = len(e)
        for v in e:
            d_a[v] += mu
            s_a[v] += sz * mu
    for e in edges_b:
        sz = len(e)
        for v in e:
            d_b[v] += mu
            s_b[v] += sz * mu

    active_mask = (d_a + d_b) > 0
    if not active_mask.any():
        return [], [], [], [], [], []

    # Pre-build hyperedge member sets for fast intersection
    sets_a = [set(e) for e in edges_a]
    sets_b = [set(e) for e in edges_b]

    ov = np.zeros(n_nodes, dtype=np.float64)
    cl = np.zeros(n_nodes, dtype=np.float64)

    active_idx = np.where(active_mask)[0]
    eps = 1e-12

    for v in active_idx:
        idx_a = inc.get((int(v), alpha), [])
        idx_b = inc.get((int(v), beta), [])

        if idx_a and idx_b:
            num_ov = 0.0
            for ia in idx_a:
                ea = sets_a[ia]
                for ib in idx_b:
                    inter = ea & sets_b[ib]
                    if inter:
                        num_ov += len(inter) * mu * mu
            denom_ov = np.sqrt(d_a[v] * d_b[v]) + eps
            ov[v] = num_ov / denom_ov

        # Cross-layer clustering: needs idx_a non-empty
        d_alpha_count = len(idx_a)
        if d_alpha_count > 0:
            denom_sum = 0
            for ia in idx_a:
                denom_sum += len(edges_a[ia]) - 1
            denom = d_alpha_count * denom_sum
            if denom > 0:
                num_cl = 0.0
                for ia in idx_a:
                    for vj in edges_a[ia]:
                        if vj == v:
                            continue
                        idx_bj = inc.get((int(vj), beta), [])
                        num_cl += mu * mu * len(idx_bj)
                cl[v] = num_cl / denom

    out_d_a = d_a[active_mask].tolist()
    out_d_b = d_b[active_mask].tolist()
    out_s_a = s_a[active_mask].tolist()
    out_s_b = s_b[active_mask].tolist()
    out_ov  = ov[active_mask].tolist()
    out_cl  = cl[active_mask].tolist()

    return out_d_a, out_d_b, out_s_a, out_s_b, out_ov, out_cl


def round_list(xs, ndigits=5):
    return [round(float(x), ndigits) for x in xs]


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def process_network(folder_name: str, label: str, domain_tag: str):
    folder = os.path.join(SAVED_DIR, folder_name)
    print(f'\n[{label}] Loading {folder_name} ...')
    net = load_network(folder)
    n_nodes, n_layers = net['N'], net['L']
    layers, names = net['hyperedges'], net['layer_names']
    print(f'  N={n_nodes}  L={n_layers}  layer_names={names}')

    inc = build_incidence(layers)

    pairs_out = []
    for a in range(n_layers):
        for b in range(a + 1, n_layers):
            print(f'  pair ({a},{b}): {names[a]} <-> {names[b]} ...', end=' ', flush=True)
            d_a, d_b, s_a, s_b, ov, cl = compute_pair_measures(
                layers, inc, a, b, n_nodes)
            print(f'active={len(d_a)}')
            pairs_out.append({
                'alpha': a,
                'beta':  b,
                'name_a': names[a],
                'name_b': names[b],
                'd_a':  round_list(d_a),
                'd_b':  round_list(d_b),
                's_a':  round_list(s_a),
                's_b':  round_list(s_b),
                'ov':   round_list(ov),
                'cl':   round_list(cl),
            })

    out = {
        'name': label,
        'domain': domain_tag,
        'N': n_nodes,
        'L': n_layers,
        'mu_weight': MU,
        'layer_names': names,
        'pairs': pairs_out,
    }

    out_path = os.path.join(OUT_DIR, f'{label.replace(" ", "_")}.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f'  -> {out_path}  ({size_kb:.1f} KB)')


def main():
    only = sys.argv[1:]  # optional: process a subset by label
    for folder, label, dom in NETWORKS:
        if only and label not in only and folder not in only:
            continue
        try:
            process_network(folder, label, dom)
        except Exception as exc:
            print(f'  !! {label} FAILED: {exc}')
            raise


if __name__ == '__main__':
    main()

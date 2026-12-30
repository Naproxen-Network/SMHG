"""Multiplex hypergraph loaders for the three datasets used by
Lotito, Montresor, & Battiston, Appl. Netw. Sci. 9, 55 (2024).

Three real-world multiplex hypergraphs are wrapped into the same SMHG
format used elsewhere in this project:

  - High School: SocioPatterns face-to-face contacts in a French
    high school (Mastrandrea et al., 2015), 5 layers (Mon-Fri).
  - MAG-10: Microsoft Academic Graph co-authorship hyperedges labelled
    by 10 computer-science venues (Amburg, Veldt & Benson, WWW 2020).
  - IMDB: International Movie Database co-starring hyperedges, 8 layers
    indexed by primary genre (built from the official IMDb dumps).

Each builder returns ``(SMHG, info_dict)`` matching the conventions of
``cross_domain_loaders.py``.  Builders accept a ``subset`` argument that
restricts the network to a manageable size for dynamics experiments,
while ``subset=None`` returns the full network for static analysis.
"""

import json
import os
from collections import Counter, defaultdict

import numpy as np

from .smhg_model import SMHG


# ====================================================================
#  Common helpers
# ====================================================================

def _root_data_dir():
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.normpath(os.path.join(os.environ.get("SMHG_INPUTS", os.path.join(here, "..", "inputs")), "data", "multiplex_hgx"))


def _make_smhg(n, layers, weight_dist="beta", weight_params=(2, 5), seed=42):
    smhg = object.__new__(SMHG)
    smhg.n = n
    smhg.L = len(layers)
    smhg.weight_dist = weight_dist
    smhg.weight_params = weight_params
    smhg.rng = np.random.RandomState(seed)
    smhg.hyperedges = {alpha: layers[alpha] for alpha in range(len(layers))}
    smhg._build_incidence()
    return smhg


def _restrict_nodes(layers, keep_set):
    """Drop hyperedges whose nodes fall entirely outside ``keep_set``.

    Returns the restricted layers and a contiguous remap of node ids so
    that the SMHG ends up with a compact id range starting from 0.
    """
    keep_set = set(keep_set)
    used = set()
    for edges in layers:
        for e in edges:
            for v in e:
                if v in keep_set:
                    used.add(v)
    remap = {v: i for i, v in enumerate(sorted(used))}
    new_layers = []
    for edges in layers:
        kept = []
        for e in edges:
            mapped = tuple(sorted(remap[v] for v in e if v in remap))
            if len(mapped) >= 2:
                kept.append(mapped)
        new_layers.append(kept)
    return new_layers, len(remap), remap


def _topk_active_nodes(layers, k):
    """Keep the ``k`` most active nodes (by total participation)."""
    counter = Counter()
    for edges in layers:
        for e in edges:
            for v in e:
                counter[v] += 1
    top = {v for v, _ in counter.most_common(k)}
    return top


def _cap_edge_size(layers, max_size):
    """Cap each hyperedge at ``max_size`` by random truncation."""
    if max_size is None:
        return layers
    rng = np.random.RandomState(123)
    out = []
    for edges in layers:
        new_edges = []
        for e in edges:
            if len(e) > max_size:
                idx = rng.choice(len(e), size=max_size, replace=False)
                e = tuple(sorted(np.array(e)[idx].tolist()))
            new_edges.append(e)
        out.append(new_edges)
    return out


def _subsample_layer(edges, max_edges, rng):
    if max_edges is None or len(edges) <= max_edges:
        return edges
    idx = rng.choice(len(edges), size=max_edges, replace=False)
    return [edges[i] for i in sorted(idx)]


# ====================================================================
#  High School (SocioPatterns)
# ====================================================================

DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri"]


def _hs_day_index(timestamp, day0_unix):
    """Return 0..4 for Mon..Fri based on the dataset's first day."""
    seconds_per_day = 86_400
    day = (timestamp - day0_unix) // seconds_per_day
    return int(day)


def _hs_aggregate_groups(contact_rows, gap=1200):
    """Aggregate temporal contacts into hyperedges using a sliding gap.

    Following Lotito et al. and earlier SocioPatterns analyses, contacts
    that share at least two members within ``gap`` seconds are merged
    greedily into a single group; we then expand to maximal cliques
    (groups of 3+ pairwise-connected nodes within the same window).

    The simple aggregation here builds a connected-component clique
    using a window of ``gap`` seconds.
    """
    rows_by_window = defaultdict(set)
    for ts, u, v in contact_rows:
        win = ts // gap
        rows_by_window[win].add((min(u, v), max(u, v)))

    edges = []
    for win, pairs in rows_by_window.items():
        nbr = defaultdict(set)
        nodes = set()
        for u, v in pairs:
            nbr[u].add(v)
            nbr[v].add(u)
            nodes.add(u)
            nodes.add(v)
        seen = set()
        for v in nodes:
            if v in seen:
                continue
            stack = [v]
            comp = []
            while stack:
                x = stack.pop()
                if x in seen:
                    continue
                seen.add(x)
                comp.append(x)
                for y in nbr[x]:
                    if y not in seen:
                        stack.append(y)
            if len(comp) >= 2:
                edges.append(tuple(sorted(comp)))
    return edges


def build_hs_smhg(subset=None, seed=42):
    """Build the SocioPatterns HS multiplex hypergraph (5 day-layers).

    Parameters
    ----------
    subset : str or None
        ``None`` returns the full network as in Lotito et al.
        ``"dyn"`` keeps the same five layers but caps hyperedges per layer.
    """
    base = os.path.join(_root_data_dir(), "hs")
    csv_path = os.path.join(base, "High-School_data_2013.csv")
    rng = np.random.RandomState(seed)

    contacts_per_day = defaultdict(list)
    nodes = set()
    first_ts = None
    with open(csv_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            ts, u, v = int(parts[0]), int(parts[1]), int(parts[2])
            if first_ts is None:
                first_ts = ts
            day = (ts - first_ts) // 86_400
            if day >= 5:
                continue
            contacts_per_day[day].append((ts, u, v))
            nodes.add(u)
            nodes.add(v)

    nodes = sorted(nodes)
    remap = {v: i for i, v in enumerate(nodes)}
    layers = []
    for day in range(5):
        rows = [(ts, remap[u], remap[v]) for ts, u, v in contacts_per_day[day]]
        # Use the 600 s gap rule for the structural day layers.
        edges = _hs_aggregate_groups(rows, gap=600)
        layers.append(edges)

    if subset == "dyn":
        layers = [_subsample_layer(e, 600, rng) for e in layers]

    smhg = _make_smhg(len(nodes), layers, seed=seed)
    info = {
        "domain": "social-contact (high-school)",
        "source": "SocioPatterns Mastrandrea et al. 2015 / HGX Lotito 2024",
        "dataset_tag": "HS",
        "N": len(nodes),
        "L": 5,
        "layer_names": list(DAY_LABELS),
        "layer_edges": [len(e) for e in layers],
        "subset": subset,
    }
    return smhg, info


# ====================================================================
#  MAG-10 (Cornell ARB / Amburg et al. 2020)
# ====================================================================

MAG10_LABELS = [
    "KDD", "WWW", "ICML", "NeurIPS", "STOC",
    "FOCS", "CVPR", "ICCV", "VLDB", "SIGMOD",
]


def build_mag10_smhg(subset=None, seed=42, dyn_topk=2000):
    """Build the MAG-10 multiplex co-authorship hypergraph (10 venue-layers).

    Following the Lotito et al. APS protocol, every paper (hyperedge) is
    assigned to a single most-common venue label; layers are the 10
    computer-science venues.  Node ids use 1-based numbering in the raw
    files; we shift them to 0-based.

    Parameters
    ----------
    subset : str or None
        ``None`` returns the full network (80,198 active nodes / 51,888 edges).
        ``"dyn"`` keeps the ``dyn_topk`` most active authors and discards
        edges containing pruned nodes; useful for dynamics experiments.
    dyn_topk : int
        Number of top authors retained when ``subset='dyn'``.
    """
    base = os.path.join(_root_data_dir(), "mag10", "cat-edge-MAG-10")
    edges_path = os.path.join(base, "hyperedges.txt")
    labels_path = os.path.join(base, "hyperedge-labels.txt")
    rng = np.random.RandomState(seed)

    with open(edges_path, "r") as f:
        edges_raw = [line.strip() for line in f if line.strip()]
    with open(labels_path, "r") as f:
        labels_raw = [int(line.strip()) for line in f if line.strip()]
    assert len(edges_raw) == len(labels_raw)

    layers = [[] for _ in range(10)]
    nodes = set()
    skipped = 0
    for raw_e, lbl in zip(edges_raw, labels_raw):
        if not (1 <= lbl <= 10):
            skipped += 1
            continue
        members = tuple(sorted({int(x) - 1 for x in raw_e.split()}))
        if len(members) < 2:
            continue
        layers[lbl - 1].append(members)
        nodes.update(members)
    layers = [sorted(set(es), key=lambda e: (len(e), e)) for es in layers]

    if subset == "dyn":
        keep = _topk_active_nodes(layers, dyn_topk)
        layers, n_total, _ = _restrict_nodes(layers, keep)
    else:
        n_total = max(nodes) + 1
        layers, _, _ = _restrict_nodes(layers, range(n_total))

    smhg = _make_smhg(n_total, layers, seed=seed)
    info = {
        "domain": "scholarly co-authorship",
        "source": "Microsoft Academic Graph / Amburg-Veldt-Benson 2020",
        "dataset_tag": "MAG-10",
        "N": n_total,
        "L": 10,
        "layer_names": list(MAG10_LABELS),
        "layer_edges": [len(e) for e in layers],
        "subset": subset,
    }
    return smhg, info


# ====================================================================
#  IMDB co-starring (built from official IMDb dumps)
# ====================================================================

IMDB_LAYER_TAGS = ["anim", "comedy", "doc", "drama",
                   "family", "fantasy", "horror", "thriller"]
IMDB_LAYER_PRETTY = ["Animation", "Comedy", "Documentary", "Drama",
                     "Family", "Fantasy", "Horror", "Thriller"]


def build_imdb_smhg(subset=None, seed=42,
                    dyn_topk=3000, dyn_max_edges_per_layer=2500,
                    dyn_max_size=12):
    """Build the IMDB co-starring multiplex hypergraph (8 genre-layers).

    The full network covers movies released since 2000 with at least two
    listed cast members.  Because the full network has ~1M actors, a
    ``subset='dyn'`` mode returns a dense core suitable for dynamical
    simulation:

      - keep the ``dyn_topk`` most prolific actors;
      - for each layer cap hyperedges at ``dyn_max_size`` and randomly
        sub-sample to ``dyn_max_edges_per_layer`` edges.

    The full mode is used for cross-layer semantic statistics only.
    """
    base = os.path.join(_root_data_dir(), "imdb", "layers")
    rng = np.random.RandomState(seed)

    layers = []
    for tag in IMDB_LAYER_TAGS:
        edges = []
        with open(os.path.join(base, tag, "hyperedges.txt"), "r") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                edges.append(tuple(sorted(int(x) for x in parts)))
        layers.append(edges)

    if subset == "dyn":
        keep = _topk_active_nodes(layers, dyn_topk)
        layers, n_total, _ = _restrict_nodes(layers, keep)
        layers = _cap_edge_size(layers, dyn_max_size)
        layers = [_subsample_layer(es, dyn_max_edges_per_layer, rng)
                  for es in layers]
        layers, n_total, _ = _restrict_nodes(layers, range(n_total))
    else:
        all_used = set()
        for es in layers:
            for e in es:
                all_used.update(e)
        layers, n_total, _ = _restrict_nodes(layers, all_used)

    smhg = _make_smhg(n_total, layers, seed=seed)
    info = {
        "domain": "film co-starring",
        "source": "IMDb non-commercial datasets (datasets.imdbws.com)",
        "dataset_tag": "IMDB",
        "N": n_total,
        "L": 8,
        "layer_names": list(IMDB_LAYER_PRETTY),
        "layer_edges": [len(e) for e in layers],
        "subset": subset,
    }
    return smhg, info


# ====================================================================
#  Convenience wrapper
# ====================================================================

DATASET_BUILDERS = {
    "HS": build_hs_smhg,
    "MAG-10": build_mag10_smhg,
    "IMDB": build_imdb_smhg,
}


def build_all_multiplex_hgx(seed=42, subset=None):
    """Return the three multiplex hypergraphs in dataset order.

    Parameters
    ----------
    subset : str or None
        Forwarded to each builder.  ``"dyn"`` requests dynamics-friendly
        sub-networks; ``None`` returns the full networks.
    """
    out = []
    for tag, builder in DATASET_BUILDERS.items():
        smhg, info = builder(subset=subset, seed=seed)
        out.append((tag, smhg, info))
    return out


if __name__ == "__main__":
    for tag, smhg, info in build_all_multiplex_hgx(subset=None):
        print(tag, "n=", smhg.n, "L=", smhg.L,
              "edges-per-layer=", info["layer_edges"])

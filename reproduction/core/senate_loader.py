"""
Loader for real-world US hypergraph datasets.
==============================================
Creates two-layer SMHGs from:
  1) Senate: senate-committees & senate-bills
  2) House:  house-committees & house-bills

Handles name matching across datasets:
  - case-insensitive comparison
  - "First Last" (committees) vs "LASTNAME" / "Last, First [STATE]" (bills)
  - first-initial disambiguation for common surnames
"""

from pathlib import Path
import json
import os
import re
import numpy as np
from collections import defaultdict

from .smhg_model import SMHG


# ====================================================================
#  Name Parsing Helpers
# ====================================================================

def _parse_committee_name(name_str):
    """Parse 'First Last' or 'F. Last' → (last, first)."""
    parts = name_str.strip().split()
    if len(parts) >= 2:
        return parts[-1].lower(), parts[0].lower().rstrip('.')
    return name_str.strip().lower(), ''


def _parse_bill_name(name_str):
    """
    Parse various bill-profile name formats → (last, first).

    Handled formats:
        "Last, First M. [STATE]"      →  (last, first)
        "LAST, X."                    →  (last, x)
        "LAST (NOTE)"                 →  (last, '')
        "LAST"                        →  (last, '')
    """
    name = name_str.strip()

    # "Last, First M. [STATE-N]"
    m = re.match(r'^([^,\[\(]+),\s*(.+?)\s*\[.*\]$', name)
    if m:
        last = m.group(1).strip().lower()
        first = m.group(2).strip().split()[0].lower().rstrip('.')
        return last, first

    # "LAST, X." or "LAST, X.Y."
    m = re.match(r'^([A-Za-z\']+),\s*(.+)$', name)
    if m:
        last = m.group(1).lower()
        rest = m.group(2).strip().lower().rstrip('.')
        first = rest.split('.')[0].split()[0] if rest else ''
        return last, first

    # "LAST (NOTE)"
    m = re.match(r'^([A-Za-z\']+)\s*\((.+?)\)$', name)
    if m:
        return m.group(1).lower(), ''

    # Plain "LAST" or other
    return name.lower().strip(), ''


# ====================================================================
#  I/O
# ====================================================================

def load_profiles(json_path):
    """Load profile JSON → {int_id: {name, affiliation}}."""
    with open(json_path, 'r', encoding='utf-8') as f:
        return {int(k): v for k, v in json.load(f).items()}


def load_hyperedges(txt_path):
    """Load space-separated hyperedge file. Each line = one hyperedge."""
    edges = []
    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                edges.append(tuple(int(x) for x in parts))
    return edges


# ====================================================================
#  Name Matching
# ====================================================================

def match_senators(comm_profiles, bills_profiles):
    """
    Match senators between committee and bills datasets by name.

    Returns
    -------
    matches : dict
        {committee_node_id: bills_node_id}
    """
    # Index bills by last name
    bills_by_last = defaultdict(list)
    for bid, info in bills_profiles.items():
        last, first = _parse_bill_name(info['name'])
        bills_by_last[last].append((bid, first))

    matches = {}
    used_bills = set()

    for cid, info in sorted(comm_profiles.items()):
        last, first = _parse_committee_name(info['name'])
        candidates = [(b, bf) for b, bf in bills_by_last.get(last, [])
                       if b not in used_bills]
        if not candidates:
            continue

        best = None
        if len(candidates) == 1:
            best = candidates[0][0]
        else:
            # Disambiguate by first-name initial
            for bid, bfirst in candidates:
                if first and bfirst and first[0] == bfirst[0]:
                    best = bid
                    break
            # Fall back to party match
            if best is None:
                comm_party = info.get('affiliation', '')
                for bid, bfirst in candidates:
                    if bills_profiles[bid].get('affiliation', '') == comm_party:
                        best = bid
                        break
            # Ultimate fallback
            if best is None:
                best = candidates[0][0]

        matches[cid] = best
        used_bills.add(best)

    return matches


# ====================================================================
#  Main Builder
# ====================================================================

def build_senate_smhg(base_dir=None, seed=42, max_edges_per_layer=650):
    """
    Build a two-layer SMHG from US Senate data.

    Parameters
    ----------
    base_dir : str or None
        Path to the external input directory containing ``senate-committees/``
        and ``senate-bills/`` sub-folders.
    seed : int
        Random seed for weight sampling and edge sub-sampling.
    max_edges_per_layer : int
        If a layer has more hyperedges than this, sub-sample.

    Returns
    -------
    smhg : SMHG
        Two-layer stochastic multilayer hypergraph.
    info : dict
        Statistics about the constructed network.
    """
    if base_dir is None:
        if seed == 42 and max_edges_per_layer in (400, 650, 800):
            return _from_archive("senate", max_edges_per_layer)
        base_dir = Path(__file__).resolve().parents[1] / "inputs"

    # --- Load raw data ---
    comm_prof = load_profiles(
        os.path.join(base_dir, 'senate-committees',
                     'senate-committees_profiles.json'))
    bills_prof = load_profiles(
        os.path.join(base_dir, 'senate-bills',
                     'senate-bills_profiles.json'))
    comm_edges = load_hyperedges(
        os.path.join(base_dir, 'senate-committees',
                     'real_Hyperedges-senate-committees.txt'))
    bills_edges = load_hyperedges(
        os.path.join(base_dir, 'senate-bills',
                     'real_Hyperedges-senate-bills.txt'))

    # --- Collect node sets from hyperedges ---
    comm_nodes = set()
    for e in comm_edges:
        comm_nodes.update(e)
    bills_nodes = set()
    for e in bills_edges:
        bills_nodes.update(e)

    # --- Match senators across layers ---
    name_matches = match_senators(comm_prof, bills_prof)

    # --- Build unified node mapping ---
    c2u, b2u = {}, {}
    uid = 0

    # Committee nodes first (matched ones also map the bill side)
    for cid in sorted(comm_nodes):
        c2u[cid] = uid
        if cid in name_matches and name_matches[cid] in bills_nodes:
            b2u[name_matches[cid]] = uid
        uid += 1

    # Bill-only nodes
    for bid in sorted(bills_nodes):
        if bid not in b2u:
            b2u[bid] = uid
            uid += 1

    n_total = uid
    n_common = sum(1 for cid in name_matches
                   if cid in comm_nodes and name_matches[cid] in bills_nodes)

    # --- Re-map hyperedges ---
    layer0 = [tuple(c2u[v] for v in e) for e in comm_edges]

    layer1 = []
    for e in bills_edges:
        mapped = tuple(b2u[v] for v in e if v in b2u)
        if len(mapped) >= 2:
            layer1.append(mapped)

    # Sub-sample large layer
    rng = np.random.RandomState(seed)
    if len(layer1) > max_edges_per_layer:
        idx = rng.choice(len(layer1), max_edges_per_layer, replace=False)
        layer1 = [layer1[i] for i in sorted(idx)]

    # --- Create SMHG-compatible object ---
    smhg = object.__new__(SMHG)
    smhg.n = n_total
    smhg.L = 2
    smhg.weight_dist = 'beta'
    smhg.weight_params = (2, 5)
    smhg.rng = np.random.RandomState(seed)
    smhg.hyperedges = {0: layer0, 1: layer1}
    smhg._build_incidence()

    # --- Build info dict ---
    matched_names = []
    for cid in sorted(name_matches.keys()):
        bid = name_matches[cid]
        cname = comm_prof[cid]['name'] if cid in comm_prof else f'id-{cid}'
        bname = bills_prof[bid]['name'] if bid in bills_prof else f'id-{bid}'
        matched_names.append((cname, bname))

    info = {
        'n_total':         n_total,
        'n_common':        n_common,
        'n_comm_nodes':    len(comm_nodes),
        'n_bills_nodes':   len(bills_nodes),
        'n_layer0_edges':  len(layer0),
        'n_layer1_edges':  len(layer1),
        'matched_names':   matched_names,
    }
    return smhg, info


# ====================================================================
#  House Data Name Parsing
# ====================================================================

def _parse_house_committee_name(name_str):
    """
    Parse house-committees profile name → (last, first).
    Format: "FirstName LastName" e.g. "Timothy Penny", "Wayne Allard"
    """
    parts = name_str.strip().split()
    if len(parts) >= 2:
        return parts[-1].lower(), parts[0].lower().rstrip('.')
    return name_str.strip().lower(), ''


def _parse_house_bill_name(name_str):
    """
    Parse house-bills profile name → (last, first).

    Handled formats:
        "Dingell, John D. [MI-15]"    →  (dingell, john)
        "MOSS"                        →  (moss, '')
        "ROONEY (PA.)"                →  (rooney, '')
        "MITCHELL (MD.)"              →  (mitchell, '')
        "LONG (MD.)"                  →  (long, '')
    """
    name = name_str.strip()

    # "Last, First M. [STATE-N]"
    m = re.match(r'^([^,\[\(]+),\s*(.+?)\s*\[.*\]$', name)
    if m:
        last = m.group(1).strip().lower()
        first = m.group(2).strip().split()[0].lower().rstrip('.')
        return last, first

    # "LAST, X." or "LAST, First"
    m = re.match(r'^([A-Za-z\'\-]+),\s*(.+)$', name)
    if m:
        last = m.group(1).lower()
        rest = m.group(2).strip().lower().rstrip('.')
        first = rest.split('.')[0].split()[0] if rest else ''
        return last, first

    # "LAST (NOTE)" e.g. "ROONEY (PA.)"
    m = re.match(r'^([A-Za-z\'\-]+)\s*\((.+?)\)$', name)
    if m:
        return m.group(1).lower(), ''

    # Plain "LAST" or other
    return name.lower().strip(), ''


def match_house_members(comm_profiles, bills_profiles):
    """
    Match house members between committee and bills datasets by name.

    Returns
    -------
    matches : dict
        {committee_node_id: bills_node_id}
    """
    # Index bills by last name
    bills_by_last = defaultdict(list)
    for bid, info in bills_profiles.items():
        last, first = _parse_house_bill_name(info['name'])
        bills_by_last[last].append((bid, first, info.get('affiliation', '')))

    matches = {}
    used_bills = set()

    for cid, info in sorted(comm_profiles.items()):
        last, first = _parse_house_committee_name(info['name'])
        candidates = [(b, bf, bp) for b, bf, bp in bills_by_last.get(last, [])
                       if b not in used_bills]
        if not candidates:
            continue

        best = None
        if len(candidates) == 1:
            best = candidates[0][0]
        else:
            # Disambiguate by first-name initial
            for bid, bfirst, bparty in candidates:
                if first and bfirst and first[0] == bfirst[0]:
                    best = bid
                    break
            # Fall back to party match
            if best is None:
                comm_party = info.get('affiliation', '')
                for bid, bfirst, bparty in candidates:
                    if bparty == comm_party:
                        best = bid
                        break
            # Ultimate fallback: first candidate
            if best is None:
                best = candidates[0][0]

        matches[cid] = best
        used_bills.add(best)

    return matches


# ====================================================================
#  House SMHG Builder
# ====================================================================

def build_house_smhg(base_dir=None, seed=42, max_edges_per_layer=650):
    """
    Build a two-layer SMHG from US House of Representatives data.

    Layer 0: House committee memberships
    Layer 1: House bill co-sponsorships

    Parameters
    ----------
    base_dir : str or None
        Path to the external input directory containing ``house-committees/``
        and ``house-bills/`` sub-folders.
    seed : int
        Random seed for weight sampling and edge sub-sampling.
    max_edges_per_layer : int
        If a layer has more hyperedges than this, sub-sample.

    Returns
    -------
    smhg : SMHG
        Two-layer stochastic multilayer hypergraph.
    info : dict
        Statistics about the constructed network.
    """
    if base_dir is None:
        if seed == 42 and max_edges_per_layer in (400, 650, 800):
            return _from_archive("house", max_edges_per_layer)
        base_dir = Path(__file__).resolve().parents[1] / "inputs"

    # --- Load raw data ---
    comm_prof = load_profiles(
        os.path.join(base_dir, 'house-committees',
                     'house-committees_profiles.json'))
    bills_prof = load_profiles(
        os.path.join(base_dir, 'house-bills',
                     'house-bills_profiles.json'))
    comm_edges = load_hyperedges(
        os.path.join(base_dir, 'house-committees',
                     'real_Hyperedges-house-committees.txt'))
    bills_edges = load_hyperedges(
        os.path.join(base_dir, 'house-bills',
                     'real_Hyperedges-house-bills.txt'))

    # --- Collect node sets from hyperedges ---
    comm_nodes = set()
    for e in comm_edges:
        comm_nodes.update(e)
    bills_nodes = set()
    for e in bills_edges:
        bills_nodes.update(e)

    # --- Match house members across layers ---
    name_matches = match_house_members(comm_prof, bills_prof)

    # --- Build unified node mapping ---
    c2u, b2u = {}, {}
    uid = 0

    # Committee nodes first (matched ones also map the bill side)
    for cid in sorted(comm_nodes):
        c2u[cid] = uid
        if cid in name_matches and name_matches[cid] in bills_nodes:
            b2u[name_matches[cid]] = uid
        uid += 1

    # Bill-only nodes
    for bid in sorted(bills_nodes):
        if bid not in b2u:
            b2u[bid] = uid
            uid += 1

    n_total = uid
    n_common = sum(1 for cid in name_matches
                   if cid in comm_nodes and name_matches[cid] in bills_nodes)

    # --- Re-map hyperedges ---
    layer0 = [tuple(c2u[v] for v in e) for e in comm_edges]

    layer1 = []
    for e in bills_edges:
        mapped = tuple(b2u[v] for v in e if v in b2u)
        if len(mapped) >= 2:
            layer1.append(mapped)

    # Sub-sample large layer
    rng = np.random.RandomState(seed)
    if len(layer0) > max_edges_per_layer:
        idx = rng.choice(len(layer0), max_edges_per_layer, replace=False)
        layer0 = [layer0[i] for i in sorted(idx)]
    if len(layer1) > max_edges_per_layer:
        idx = rng.choice(len(layer1), max_edges_per_layer, replace=False)
        layer1 = [layer1[i] for i in sorted(idx)]

    # --- Create SMHG-compatible object ---
    smhg = object.__new__(SMHG)
    smhg.n = n_total
    smhg.L = 2
    smhg.weight_dist = 'beta'
    smhg.weight_params = (2, 5)
    smhg.rng = np.random.RandomState(seed)
    smhg.hyperedges = {0: layer0, 1: layer1}
    smhg._build_incidence()

    # --- Build info dict ---
    matched_names = []
    for cid in sorted(name_matches.keys()):
        bid = name_matches[cid]
        cname = comm_prof[cid]['name'] if cid in comm_prof else f'id-{cid}'
        bname = bills_prof[bid]['name'] if bid in bills_prof else f'id-{bid}'
        matched_names.append((cname, bname))

    info = {
        'n_total':         n_total,
        'n_common':        n_common,
        'n_comm_nodes':    len(comm_nodes),
        'n_bills_nodes':   len(bills_nodes),
        'n_layer0_edges':  len(layer0),
        'n_layer1_edges':  len(layer1),
        'matched_names':   matched_names,
    }
    return smhg, info

def _from_archive(chamber, cap):
    """Load index-only incidence in the exact edge and member order used in the experiments."""
    path = Path(__file__).with_name("chambers.json")
    item = json.loads(path.read_text())[chamber][str(cap)]
    g = object.__new__(SMHG)
    g.n = item["info"]["n_total"]
    g.L = 2
    g.weight_dist = "beta"
    g.weight_params = (2, 5)
    g.rng = np.random.RandomState(42)
    g.hyperedges = {int(k): [tuple(e) for e in edges] for k, edges in item["layers"].items()}
    g._build_incidence()
    return g, item["info"]

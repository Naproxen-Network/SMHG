#!/usr/bin/env python3
"""500 exact weight realizations for all S8 layer pairs, as in Main Fig. 2.

Sparse contractions implement the existing SMHG measure definitions without
approximating the overlap denominator. Shared weights preserve joint samples.
Saved arrays have shape (realization, active node), in increasing node-ID order.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(ROOT))
from reference import NETWORKS, load_network, compute_pair_measures, build_incidence, round_list
from core.smhg_model import SMHG

OUT = CODE / 'results' / 'samples'
MU, VAR = 2 / 7, 10 / (49 * 8)
KEYS = ('d_a', 'd_b', 's_a', 's_b', 'ov', 'cl')


def incidence(edges, n):
    rr, cc = [], []
    for j, edge in enumerate(edges):
        assert len(edge) == len(set(edge)), 'Repeated node inside a hyperedge'
        rr.extend(edge); cc.extend([j] * len(edge))
    return sparse.csr_matrix((np.ones(len(rr)), (rr, cc)), shape=(n, len(edges)))


def overlap_operator(ha, hb, edges_a, edges_b, node_ids):
    """B[v,k] = intersection size for edge-pair k containing v in both layers."""
    cross = (ha.T @ hb).tocoo()
    local = {int(v): i for i, v in enumerate(node_ids)}
    sets_a, sets_b = [set(e) for e in edges_a], [set(e) for e in edges_b]
    rows, cols, vals = [], [], []
    for j, (ia, ib, count) in enumerate(zip(cross.row, cross.col, cross.data)):
        common = sets_a[ia] & sets_b[ib]
        assert len(common) == int(count)
        for v in common:
            rows.append(local[v]); cols.append(j); vals.append(count)
    matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(len(node_ids), cross.nnz))
    return matrix, cross.row, cross.col


def measures(ha, hb, wa, wb, size_a, size_b, bop, ia, ib, denominator):
    da, db = ha @ wa, hb @ wb
    sa, sb = ha @ (size_a[:, None] * wa), hb @ (size_b[:, None] * wb)
    num = bop @ (wa[ia] * wb[ib])
    ov = np.divide(num, np.sqrt(da * db), out=np.zeros_like(num), where=(da * db) > 0)
    # Group-neighbor exposure; subtract the focal node from each group sum.
    numc = ha @ (wa * (ha.T @ db)) - da * db
    # Roundoff in subtracting exactly zero terms must not create negative scores.
    numc = np.maximum(numc, 0.)
    cl = np.divide(numc, denominator[:, None], out=np.zeros_like(numc), where=denominator[:, None] > 0)
    return da, db, sa, sb, ov, cl


def direct_check(model, a, b, ids, weights, calculated):
    # Include high-degree, shared, exclusive and reproducibly sampled participants.
    counts = np.array([len(model.incident.get((int(v), a), [])) + len(model.incident.get((int(v), b), [])) for v in ids])
    rng = np.random.RandomState(221)
    positions = np.unique(np.r_[np.argsort(counts)[-5:], rng.choice(len(ids), min(15, len(ids)), replace=False)])
    largest = 0.
    for j in positions:
        v = int(ids[j])
        expected = [model.hyperdegree(v, a, weights), model.hyperdegree(v, b, weights),
                    model.strength(v, a, weights), model.strength(v, b, weights),
                    model.overlap(v, a, b, weights), model.clustering(v, a, b, weights)]
        actual = [x[j, 0] for x in calculated]
        np.testing.assert_allclose(actual, expected, rtol=2e-11, atol=2e-11)
        largest = max(largest, float(np.max(np.abs(np.array(expected) - actual))))
    return len(positions), largest


def run(folder_name, label, domain, args):
    begin = time.monotonic()
    stem = label.replace(' ', '_')
    dest = args.out / stem; dest.mkdir(parents=True, exist_ok=True)
    folder = CODE / 'results' / 'saved_networks' / folder_name
    net = load_network(str(folder)); layers = net['hyperedges']; n = net['N']; L = len(layers)
    inc = build_incidence(layers)
    h = [incidence(e, n) for e in layers]
    sizes = [np.array([len(e) for e in layer], dtype=float) for layer in layers]
    weights = [np.empty((len(e), args.draws)) for e in layers]
    rng = np.random.RandomState(args.seed)
    for rep in range(args.draws):
        for a in range(L):
            weights[a][:, rep] = rng.beta(2, 5, len(layers[a]))
    model = SMHG.__new__(SMHG); model.n = n; model.L = L
    model.hyperedges = dict(enumerate(layers)); model._build_incidence()
    meta = dict(name=label, domain=domain, N=n, L=L, layer_names=net['layer_names'],
                draws=args.draws, seed=args.seed, weight_distribution='Beta(2,5)',
                weight_mean=MU, weight_variance=VAR, ordering='realization-major; ascending active node ID',
                units='dimensionless reference weights; structural scores',
                source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*')) if p.is_file()}, pairs=[])
    print(f'{stem}: N={n}, L={L}, {args.draws} independent draws', flush=True)
    pidx = 0
    for a in range(L):
        for b in range(a+1, L):
            fname = f'pair_{a}_{b}.npz'; report_path = dest / f'pair_{a}_{b}.json'
            if args.resume and report_path.exists() and (dest / fname).exists():
                pmeta = json.loads(report_path.read_text())
                if pmeta['draws'] == args.draws and pmeta['seed'] == args.seed and pmeta['source_sha256'] == meta['source_sha256'] and pmeta['sample_sha256'] == hashlib.sha256((dest / fname).read_bytes()).hexdigest():
                    meta['pairs'].append(pmeta); pidx += 1; print(f'  {a},{b}: verified completed archive', flush=True);continue
            ids = np.flatnonzero((np.asarray(h[a].sum(axis=1)).ravel() + np.asarray(h[b].sum(axis=1)).ravel()) > 0)
            ha, hb = h[a][ids], h[b][ids]
            bop, ia, ib = overlap_operator(ha, hb, layers[a], layers[b], ids)
            den = np.asarray(ha.sum(axis=1)).ravel() * (ha @ (sizes[a]-1))
            const = measures(ha, hb, np.full((len(layers[a]),1), MU), np.full((len(layers[b]),1), MU), sizes[a], sizes[b], bop, ia, ib, den)
            reference = compute_pair_measures(layers, inc, a, b, n)
            oldpair = dict(zip(KEYS, map(round_list, reference)))
            for key, arr in zip(KEYS, const):
                np.testing.assert_allclose(arr[:,0], oldpair[key], atol=5.1e-6, rtol=1e-9)
            arrays = {key:np.empty((args.draws, len(ids)), dtype=np.float32) for key in KEYS}
            checks = []
            for lo in range(0, args.draws, args.batch):
                hi = min(args.draws, lo+args.batch)
                batch = measures(ha, hb, weights[a][:,lo:hi], weights[b][:,lo:hi], sizes[a], sizes[b], bop, ia, ib, den)
                if lo == 0:
                    checks = direct_check(model,a,b,ids,{j:w[:,0] for j,w in enumerate(weights)},batch)
                for key, arr in zip(KEYS,batch):arrays[key][lo:hi] = arr.T
            # Preserve every sample in a compact archive; plotting reads one pair at a time.
            np.savez_compressed(dest / fname, node_ids=ids, **arrays)
            pmeta=dict(alpha=a,beta=b,name_a=net['layer_names'][a],name_b=net['layer_names'][b],
                       draws=args.draws,seed=args.seed,n_active=len(ids),n_samples=int(args.draws*len(ids)),
                       file=fname,source_sha256=meta['source_sha256'],constant_weight_matches_reference=True,
                       direct_checked_nodes=checks[0],direct_max_abs_error=checks[1],
                       sample_sha256=hashlib.sha256((dest/fname).read_bytes()).hexdigest())
            report_path.write_text(json.dumps(pmeta,indent=2));meta['pairs'].append(pmeta);pidx+=1
            print(f'  {a},{b}: {len(ids):,} nodes × {args.draws}; direct error {checks[1]:.2g}; {time.monotonic()-begin:.1f}s',flush=True)
    meta['elapsed_seconds']=time.monotonic()-begin
    (dest/'manifest.json').write_text(json.dumps(meta,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('datasets',nargs='*');p.add_argument('--draws',type=int,default=500)
    p.add_argument('--seed',type=int,default=99);p.add_argument('--batch',type=int,default=24)
    p.add_argument('--out',type=Path,default=OUT);p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    allowed = {label.replace(" ", "_") for _,label,_ in NETWORKS}
    if not set(args.datasets) <= allowed or args.draws < 1 or args.batch < 1:
        p.error("Choose a known dataset and positive draw and batch counts: " + ", ".join(sorted(allowed)))
    for folder,label,domain in NETWORKS:
        if args.datasets and label.replace(' ','_') not in args.datasets:continue
        run(folder,label,domain,args)


if __name__=='__main__':main()

"""Lyon ward: full-record routing, group-duration forecasts and partner log loss.

Input: SocioPatterns hospital_lyon_contacts.dat.gz (Vanhems et al., 2013).
Only aggregate statistics are printed. All event-level arrays stay in memory.
"""

import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from itertools import combinations, permutations
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import linear_sum_assignment

SHA256 = "12124ddc438300bcaea0022d4937e0e566679e1fd8f11f16a62214fbebc2b012"
FRAME, WINDOW = 20, 300
TRAIN_END, TEST_START = 48 * 12, 72 * 12
HORIZON = 6


def reconstruct(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected SHA-256 for the compressed SocioPatterns file")
    labels, frames = {}, defaultdict(list)
    for line in gzip.decompress(data).decode("ascii").splitlines():
        t, i, j, a, b = line.split()
        labels[int(i)], labels[int(j)] = a, b
        frames[int(t)].append((int(i), int(j)))
    index = {uid: i for i, uid in enumerate(sorted(labels))}
    roles = np.array([labels[uid] for uid in index])
    n = len(roles)
    # Times are frame right endpoints. The partial last window enters topology only.
    start = min(frames) - FRAME
    windows = (max(frames) - start) // WINDOW
    activity = np.zeros((2, n), dtype=int)  # full and training incident contact seconds
    full = np.zeros((n, n), dtype=int)
    cross = np.zeros((3, n, n), dtype=int)  # directed train, validation and test counts
    durations = defaultdict(lambda: np.zeros(windows))
    for t, edges in frames.items():
        w = (t - FRAME - start) // WINDOW
        split = int(w >= TRAIN_END) + int(w >= TEST_START)
        within = nx.Graph()
        for a, b in edges:
            i, j = index[a], index[b]
            activity[0, [i, j]] += FRAME
            if w < TRAIN_END:
                activity[1, [i, j]] += FRAME
            if roles[i] == roles[j]:
                within.add_edge(i, j)
            else:
                full[i, j] += FRAME
                full[j, i] += FRAME
                if w < windows:
                    cross[split, i, j] += 1
                    cross[split, j, i] += 1
        # Different roles are disconnected in this graph. Cliques may overlap.
        for clique in nx.find_cliques(within):
            series = durations[tuple(sorted(clique))]
            if w < windows:
                series[w] += FRAME
    groups = sorted(durations, key=lambda g: (roles[g[0]], g))
    member = np.zeros((len(groups), n), dtype=bool)
    for k, group in enumerate(groups):
        member[k, list(group)] = True
    seconds = np.column_stack([durations[g] for g in groups])
    return roles, activity, full, cross, member, seconds


def connectors(C, roles, activity):
    """Generate observed, maximum-weight matching and 32 stratified relabelings."""
    yield "observed", C
    matched = np.zeros_like(C)
    by_role = [np.flatnonzero(roles == role) for role in np.unique(roles)]
    for a, b in combinations(by_role, 2):
        block = C[np.ix_(a, b)]
        # Maximize seconds, then the number of observed links among ties.
        objective = block * (min(len(a), len(b)) + 1) + (block > 0)
        i, j = linear_sum_assignment(objective, maximize=True)
        matched[a[i], b[j]] = matched[b[j], a[i]] = block[i, j]
    yield "matched", matched
    strata = []
    for ids in by_role:
        ranked = ids[np.argsort(activity[ids], kind="stable")]
        strata.extend(np.array_split(ranked, min(4, max(1, len(ids) // 2))))
    for seed in range(42001, 42033):
        rng = np.random.default_rng(seed)
        order = np.arange(len(roles))
        for ids in strata:
            order[ids] = rng.permutation(ids)
        yield "relabeled", C[np.ix_(order, order)]


def duration_forecast(seconds, member):
    """Fit a single retention probability by minimizing discrete CRPS."""
    eligible = seconds[:TRAIN_END].any(axis=0)
    x = seconds[:, eligible]
    # For CDF F and lagged atom x, the forecast CDF is F + r*(1{x<=s} - F).
    # Integrating squared CDF error over 20-second intervals is exact here.
    grid = np.arange(0, WINDOW, FRAME)
    F = (x[:TRAIN_END, :, None] <= grid).mean(axis=0)

    def residuals(start, end):
        error = F - (x[start:end, :, None] <= grid)
        delta = (x[start-1:end-1, :, None] <= grid) - F
        return error, delta

    error, delta = residuals(1, TRAIN_END)
    r = float(np.clip(-np.sum(error * delta) / np.sum(delta**2), 0, 1))
    error, delta = residuals(TEST_START, len(x))
    y, previous = x[TEST_START:], x[TEST_START-1:-1]
    mu = x[:TRAIN_END].mean(axis=0)
    sizes = member[eligible].sum(axis=1)
    results = {"retention": r, "test_windows": len(y)}
    for name, mask in [("all", sizes >= 2), ("size3plus", sizes >= 3)]:
        scores = {"groups": int(mask.sum()), "targets": y[:, mask].size}
        for model, rate in [("redraw", 0), ("persistent", r)]:
            crps = FRAME * np.sum((error + rate * delta)**2, axis=2)
            diff = (1 - rate) * mu + rate * previous - y
            scores[model] = dict(crps_s=crps[:, mask].mean(),
                                 rmse_s=np.sqrt(np.mean(diff[:, mask]**2)))
        results[name] = scores
    return results


def routing(graphs, member, seconds, r):
    """Exact variance of cumulative signal received over six complete windows."""
    shares = member / member.sum(axis=1, keepdims=True)
    variance = seconds.var(axis=0)
    factor = HORIZON + 2 * sum((HORIZON - h) * r**h for h in range(1, HORIZON))
    results, relabeled = {}, []
    for name, graph in graphs:
        total = graph.sum(axis=1, keepdims=True)
        P = np.divide(graph, total, out=np.zeros(graph.shape), where=total > 0)
        routes = np.einsum("gi,ij->gj", shares, P)
        single = np.einsum("gj,g->j", routes**2, variance).mean()
        if name == "relabeled":
            relabeled.append(single)
        else:
            results[name] = dict(edges=np.count_nonzero(graph) // 2,
                                 zero_input=int(np.sum(routes.sum(axis=0) == 0)),
                                 redraw_s2=HORIZON * single, persistent_s2=factor * single,
                                 frozen_s2=HORIZON**2 * single)
    results["relabeled_mean"] = dict(redraw_s2=HORIZON * np.mean(relabeled),
                                     persistent_s2=factor * np.mean(relabeled),
                                     frozen_s2=HORIZON**2 * np.mean(relabeled))
    return results


def partner_identity(cross, roles, activity):
    """Condition on a cross-role contact, sender and receiving role."""
    seen = activity > 0
    roles = roles[seen]
    train, validation, test = cross[:, seen][:, :, seen]
    results = {"training_roster": len(roles), "test_pair_frames": int(cross[2].sum() // 2),
               "eligible_pair_frames": int(test.sum() // 2)}
    by_role = [np.flatnonzero(roles == role) for role in np.unique(roles)]
    blocks = [np.ix_(a, b) for a, b in permutations(by_role, 2)]
    uniform = np.zeros(train.shape)
    base = np.zeros(train.shape)
    for block in blocks:
        count = 1 + train[block].sum(axis=0)
        uniform[block] = 1 / len(count)
        base[block] = count / count.sum()

    def loss(counts, law):
        # Every eligible pair-frame contributes once in each direction.
        used = counts > 0
        return float(-np.average(np.log2(law[used]), weights=counts[used]))

    results["uniform_bits"] = loss(test, uniform)
    results["role_activity_bits"] = loss(test, base)
    relabeled = []
    for name, graph in connectors(train * FRAME, roles, activity[seen]):
        law = base.copy()
        for block in blocks:
            weights = graph[block]
            mass = weights.sum(axis=1, keepdims=True)
            law[block] = np.divide(weights, mass, out=base[block].copy(), where=mass > 0)
        # Select the mixture separately on the middle 24 h, then freeze it.
        mix = min(np.arange(100) / 100, key=lambda p: loss(validation, base + p * (law - base)))
        bits = loss(test, base + mix * (law - base))
        if name == "relabeled":
            relabeled.append(bits)
        else:
            results[name] = dict(mix=mix, bits=bits)
    results["relabeled"] = dict(median_bits=np.median(relabeled), min_bits=min(relabeled),
                                max_bits=max(relabeled))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contacts", type=Path, help="Original hospital_lyon_contacts.dat.gz")
    roles, activity, full, cross, member, seconds = reconstruct(parser.parse_args().contacts)
    forecast = duration_forecast(seconds, member)
    routes = routing(connectors(full, roles, activity[0]), member, seconds, forecast["retention"])
    partners = partner_identity(cross, roles, activity[1])
    print(json.dumps(dict(duration=forecast, routing=routes, partner_identity=partners),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

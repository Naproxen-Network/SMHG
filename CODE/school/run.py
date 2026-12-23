"""Forecast group durations, compare coding costs and simulate spreading on school contacts."""

import argparse
from collections import defaultdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import networkx as nx
import numpy as np

from comparison import conditional_codes, point_cost


def checked_file(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}. Check the SocioPatterns release.")
    return raw


def prepare(folder):
    """Infer maximal cliques each 20 s. Keep identities and contacts in memory only."""
    metadata = checked_file(folder / "HighSchool2013_metadata.txt",
                            "b960986186214d2dede8496a6d5c270805d150b88a0b76419815f1b5ccca4dd8")
    contacts = checked_file(folder / "HighSchool2013_proximity_net.csv.gz",
                            "ecf4a90312c8d72057f72e936c366b470e63876da7db846300044795f045e2ea")
    # Use the separate class metadata for all endpoints, including the label discrepancy.
    classes = {int(t[0]): t[1] for line in metadata.decode().splitlines() if (t := line.split())}
    edges = defaultdict(set)
    for line in gzip.decompress(contacts).splitlines():
        end, u, v, *_ = line.split()
        edges[int(end) - 20].add(tuple(sorted((int(u), int(v)))))
    people = sorted({u for pairs in edges.values() for pair in pairs for u in pair})
    index = {u: i for i, u in enumerate(people)}
    layers = sorted({classes[u] for u in people})
    labels = np.array([layers.index(classes[u]) for u in people], dtype=np.int8)
    by_day = defaultdict(list)
    paris = ZoneInfo("Europe/Paris")
    for t in sorted(edges):
        by_day[datetime.fromtimestamp(t, paris).date().isoformat()].append(t)

    # Include empty frames within each day's enclosing five-minute boundaries.
    days = sorted(by_day)
    frames, day_index = [], []
    for day, date in enumerate(days):
        starts = by_day[date]
        times = range(starts[0] // 300 * 300, (starts[-1] + 20 + 299) // 300 * 300, 20)
        frames.extend(times)
        day_index.extend([day] * len(times))
    groups, pairs = defaultdict(list), defaultdict(list)
    for i, t in enumerate(frames):
        graph = nx.Graph()
        for u, v in edges[t]:
            a, b = index[u], index[v]
            graph.add_edge(a, b)
            pairs[a, b].append(i)
        for clique in nx.find_cliques(graph):
            groups[tuple(sorted(clique))].append(i)

    def matrix(events, order):
        fine = np.zeros((len(order), len(frames)), dtype=np.uint8)
        for row, key in enumerate(order):
            fine[row, events[key]] = 1
        coarse = fine.reshape(len(order), -1, 15).mean(axis=2, dtype=np.float32)
        return fine, coarse

    order = sorted(groups, key=lambda g: (len(g), g))
    sizes = np.array(list(map(len, order)), dtype=np.int16)
    members = np.full((len(order), max(sizes)), -1, dtype=np.int32)
    relation = np.empty(len(order), dtype=np.int8)
    for i, group in enumerate(order):
        members[i, :len(group)] = group
        types = set(labels[list(group)])
        relation[i] = next(iter(types)) if len(types) == 1 else len(layers)
    fine, weights = matrix(groups, order)
    pair_weights = matrix(pairs, sorted(pairs))[1]
    day = np.array(day_index[::15], dtype=np.int8)
    return dict(group_members=members, group_sizes=sizes, group_layer=relation,
                pair_members=sorted(pairs), pair_weights=pair_weights, node_classes=labels,
                layer_names=layers + ["mixed-class"], days=days, weights=weights, fine=fine,
                bin_day=day, train_group_mask=weights[:, day < 3].any(axis=1),
                train_pair_mask=pair_weights[:, day < 3].any(axis=1))


def fit(data):
    """Fit group-specific empirical distributions and layer/order retention on days 1–3."""
    weights = data["weights"].astype(float)
    days = data["bin_day"]
    samples = np.rint(weights[:, days < 3] * 15).astype(int)
    pmf = np.array([np.bincount(row, minlength=16) / len(row) for row in samples])
    mean = (pmf * (np.arange(16) / 15)).sum(axis=1)
    strata = 2 * data["group_layer"] + (data["group_sizes"] >= 3)
    retention = np.zeros(len(mean))
    estimates = []
    for s in np.unique(strata):
        select = (strata == s) & data["train_group_mask"]
        numerator = denominator = 0.
        for day in range(3):
            w = weights[select][:, days == day] - mean[select, None]
            numerator += np.sum(w[:, :-1] * w[:, 1:])
            denominator += np.sum(w[:, :-1] ** 2)
        r = float(np.clip(numerator / denominator if denominator else 0., 0, .999))
        retention[select] = r
        estimates.append(dict(layer=data["layer_names"][s // 2], order="3+" if s % 2 else "2",
                              groups=int(select.sum()), retention=r))
    return mean, pmf, retention, estimates


def forecasts(data, mean, pmf, retention):
    """CRPS in seconds. All predictors assign zero to groups absent from training."""
    cdf = pmf.cumsum(axis=1)
    median = np.argmax(cdf >= .5, axis=1) / 15
    seen = data["train_group_mask"]
    higher = data["group_sizes"] >= 3
    subsets = {"all": np.ones(len(seen), bool), "dyads": ~higher, "higher_order": higher,
               "training_higher_order": higher & seen}
    results = []
    for day in (3, 4):
        block = data["weights"][:, data["bin_day"] == day].astype(float)
        for h in (1, 3, 6):
            x = np.where(seen[:, None], block[:, :-h], 0.)
            y = block[:, h:]
            keep = retention[:, None] ** h
            iid, memory = np.zeros_like(y), np.zeros_like(y)
            # Integrate the squared CDF error over fifteen equal intervals.
            for k in range(15):
                cutoff = k / 15 + 1e-7
                target = y <= cutoff
                empirical = cdf[:, k, None]
                predicted = keep * (x <= cutoff) + (1 - keep) * empirical
                iid += (empirical - target) ** 2 / 15
                memory += (predicted - target) ** 2 / 15
            scores = dict(mean_ml=abs(y - mean[:, None]), training_median=abs(y - median[:, None]),
                          iid_smhg=iid, persistent_smhg=memory, copy_last=abs(y - x))
            for name, mask in subsets.items():
                results.append(dict(date=data["days"][day], horizon_minutes=5*h, subset=name,
                                    crps_seconds={k: float(v[mask].mean()*300) for k, v in scores.items()}))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory with both SocioPatterns files")
    parser.add_argument("--out", type=Path, required=True, help="Directory for aggregate outputs")
    parser.add_argument("--runs", type=int, default=512, help="Paired replicates per setting, 0 skips replay")
    args = parser.parse_args()
    if args.runs < 0:
        parser.error("--runs must be nonnegative")
    data = prepare(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    mean, pmf, retention, strata = fit(data)
    scores = forecasts(data, mean, pmf, retention)
    report = dict(training=data["days"][:3], testing=data["days"][3:], retention=strata,
                  forecasts=scores, runs=args.runs)
    rows = [r["crps_seconds"] for r in scores if r["subset"] == "all" and r["horizon_minutes"] == 5]
    report["five_minute_crps_seconds"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    print("Five-minute CRPS (s)", report["five_minute_crps_seconds"], flush=True)
    conditional_codes(data, args.out)
    point_cost(data, args.out)
    if args.runs:
        from replay import simulate
        report.update(simulate(data, mean, retention, args.runs))
    (args.out / "school.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

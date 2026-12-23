"""Chronological two-part predictive codes for discrete group-contact duration.

The decoder knows the training days, candidate memberships, and first bin of
each test day. The complete forecast is a valid conditional product code.
Every later observed group bin is encoded once on its respective day.
"""

from collections import Counter
import csv
from itertools import combinations
from math import ceil, comb, log2

import numpy as np


def write(folder, name, records):
    with (folder / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def bin_counts(values):
    ngroups, bins = values.shape
    offsets = 16 * np.arange(ngroups)[:, None]
    return np.bincount((offsets + values).ravel(), minlength=16 * ngroups).reshape(-1, 16)


def counts_for_transitions(values, days, selected_days):
    """Counts of target values and exact repetitions at within-day transitions."""
    before = np.where(np.isin(days[1:], selected_days) & (days[1:] == days[:-1]))[0]
    y = values[:, before + 1]
    previous = values[:, before]
    all_targets = bin_counts(y)
    group, time = np.where(y == previous)
    repeats = np.bincount(16 * group + y[group, time], minlength=16 * len(values))
    return all_targets, repeats.reshape(-1, 16)


def bits_saved(retention, probabilities, repeats, switches):
    # When the target differs from the previous value, the predictive probability
    # is exactly (1-r) times its marginal probability.
    return float((repeats * np.log2(1 + retention * (1 / probabilities - 1))).sum()
                 + switches * np.log2(1 - retention))


def conditional_codes(d, out):
    seen = d["train_group_mask"] & (d["group_sizes"] >= 3)
    values = np.rint(15 * d["weights"][seen]).astype(int)
    layer = d["group_layer"][seen]
    days = d["bin_day"]
    training = bin_counts(values[:, days < 3])
    ntrain = int((days < 3).sum())
    ngroups = len(values)
    label_cost = len(d["node_classes"]) * 4  # fixed 4-bit labels for nine classes
    shared_histogram_cost = ngroups * ceil(log2(comb(ntrain + 15, 15)))
    transitions = [counts_for_transitions(values, days, sample) for sample in ([0, 1, 2], [3], [4])]
    priors = {
        "Jeffreys": np.full(16, 0.5),
        "uniform_one": np.full(16, 1 / 16),
        "pooled_one": (training.sum(axis=0) + .5) / (training.sum() + 8),
    }
    results = []
    fits = []
    for prior, counts in priors.items():
        probabilities = (training + counts) / (ntrain + counts.sum())
        for precision in (4, 7, 10):
            grid = np.arange(2**precision) / 2**precision
            for family in ("independent", "pooled", "layer"):
                strata = layer if family == "layer" else np.zeros(ngroups, dtype=int)
                parameters = {}
                prediction_bits = np.zeros(2)
                for stratum in np.unique(strata):
                    select = strata == stratum
                    p = probabilities[select]
                    train_targets, train_equal = (table[select] for table in transitions[0])
                    switches = (train_targets - train_equal).sum()
                    chosen = 0.
                    if family != "independent":
                        # Only nonzero counts contribute. Optimize over the exact transmitted grid.
                        active = train_equal > 0
                        scores = [bits_saved(r, p[active], train_equal[active], switches) for r in grid]
                        chosen = grid[int(np.argmax(scores))]
                        parameters[int(stratum)] = chosen
                        fits.append(dict(prior=prior, precision=precision, model=family,
                                         stratum=int(stratum), retention=chosen))
                    for j, (targets, repeats) in enumerate(transitions[1:]):
                        targets = targets[select]
                        repeats = repeats[select]
                        iid_bits = -(targets * np.log2(p)).sum()
                        saving = bits_saved(chosen, p, repeats, (targets - repeats).sum())
                        prediction_bits[j] += iid_bits - saving
                param_bits = precision * len(parameters)
                row = dict(prior=prior, precision=precision, model=family, groups=ngroups,
                           free_marginal_entries=15 * ngroups, shared_histogram_bits=shared_histogram_cost,
                           retention_coefficients=len(parameters), parameter_bits=param_bits,
                           day4_cells=int(transitions[1][0].sum()), day5_cells=int(transitions[2][0].sum()),
                           day4_bits=prediction_bits[0], day5_bits=prediction_bits[1],
                           conditional_total_bits=prediction_bits.sum() + param_bits,
                           extra_if_class_labels_unknown=label_cost if family == "layer" else 0)
                results.append(row)
    write(out, "conditional_codes.csv", results)
    write(out, "fitted_retention.csv", fits)
    assert Counter(row["model"] for row in results) == dict.fromkeys(("independent", "pooled", "layer"), 9)


def centered(d, groups, components, used_pairs, record):
    x = d['weights'][groups].astype(float)
    pair = d['pair_weights']
    layer = d['group_layer'][groups]
    days = d['bin_day']
    train = days < 3
    # A group cannot last longer than its shortest constituent pair.
    z = np.stack([pair[e].min(axis=0) for e in components]).astype(float)
    m = x[:, train].mean(axis=1, keepdims=True)
    zm = z[:, train].mean(axis=1, keepdims=True)
    for h in [1, 6]:
        ok = np.where((days[:-h] == days[h:]) & (days[h:] < 3))[0]
        # Predict joint clique occupancy under conditional independence.
        keep = d['train_pair_mask']
        pair_train = pair[keep].astype(float)
        pair_mean = pair_train[:, train].mean(axis=1, keepdims=True)
        dx_pair = pair_train[:, ok] - pair_mean
        dy_pair = pair_train[:, ok + h] - pair_mean
        slope_pair = np.clip((dx_pair * dy_pair).sum() / (dx_pair * dx_pair).sum(), 0, 1)
        ids = np.full(len(keep), -1, int)
        ids[keep] = np.arange(keep.sum())
        assert all(((ids[e] >= 0).all() for e in components))
        for day in [3, 4]:
            j = np.where((days[:-h] == day) & (days[h:] == day))[0]
            phat = pair_mean + slope_pair * (pair_train[:, j] - pair_mean)
            pred = np.stack([phat[ids[e]].prod(axis=0) for e in components])
            err = 300 * (pred - x[:, j + h])
            record('independent_pairs_pooled', h, day + 1, err.size, np.mean(err ** 2), np.mean(abs(err)),
                   int(keep.sum()) + 1, used_pairs + 1, used_pairs)
        for (feature, lag, base) in [('group', x, m), ('dyadic', z, zm)]:
            dx = lag[:, ok] - base
            dy = x[:, ok + h] - m
            for pooling in ['constant', 'pooled', 'layer']:
                strata = layer if pooling == 'layer' else np.zeros_like(layer)
                slope = np.zeros((len(m), 1))
                if pooling != 'constant':
                    for s in np.unique(strata):
                        ix = strata == s
                        slope[ix] = np.clip(np.sum(dx[ix] * dy[ix]) / max(1e-15, np.sum(dx[ix] ** 2)), 0, 1)
                elif feature == 'dyadic':
                    continue
                for day in [3, 4]:
                    j = np.where((days[:-h] == day) & (days[h:] == day))[0]
                    yhat = np.clip(m + slope * (lag[:, j] - base), 0, 1)
                    err = 300 * (yhat - x[:, j + h])
                    k = len(np.unique(strata)) if pooling != 'constant' else 0
                    signals = 0 if not k else len(m) if feature == 'group' else used_pairs
                    record(feature + '_' + pooling, h, day + 1, err.size, np.mean(err ** 2), np.mean(abs(err)),
                           len(m) * (2 if feature == 'dyadic' else 1) + k, len(m) + k, signals)


def point_cost(data, out):
    select = data["train_group_mask"] & (data["group_sizes"] >= 3)
    layers = data["group_layer"][select]
    x = np.rint(15 * data["weights"][select]).astype(float) * 20
    pair_ids = {tuple(sorted(row)): i for i, row in enumerate(data["pair_members"])}
    components = [[pair_ids[c] for c in combinations(sorted(row[row >= 0]), 2)]
                  for row in data["group_members"][select]]
    used_pairs = len(set(i for subset in components for i in subset))
    pairs = np.rint(15 * data["pair_weights"]).astype(float) * 20
    dyadic = np.stack([pairs[ids].min(axis=0) for ids in components])
    days = data["bin_day"]
    daily = []

    def record(model, horizon, day, cells, mse, mae, estimated, deployed, signals):
        daily.append(dict(model=model, horizon_minutes=horizon*5, day=day, cells=cells,
                          mse_seconds2=mse, mae_seconds=mae, training_summaries=estimated,
                          deployed_coefficients=deployed, previous_bin_signals=signals))

    centered(data, select, components, used_pairs, record)

    for h in [1, 6]:
        valid = days[:-h] == days[h:]
        train = np.flatnonzero(valid & (days[:-h] < 3))
        for feature, lag in [("group", x), ("dyadic", dyadic)]:
            fits = {}
            if feature == "group":
                fits["zero"] = (np.zeros_like(layers), np.zeros_like(layers), 0, 0)
            fits["copy_"+feature] = (np.zeros_like(layers), np.ones_like(layers), 0,
                                     len(x) if feature == "group" else used_pairs)
            for strata_name, strata in [("pooled", np.zeros_like(layers)), ("layer", layers)]:
                strata_count = len(np.unique(strata))
                for intercept in [False, True]:
                    a = np.zeros(len(x))
                    b = np.zeros(len(x))
                    for level in np.unique(strata):
                        use = strata == level
                        z, y = lag[use][:, train], x[use][:, train+h]
                        z0 = z.mean() if intercept else 0
                        y0 = y.mean() if intercept else 0
                        b[use] = np.clip(((z-z0)*(y-y0)).sum()/((z-z0)**2).sum(), 0, 1)
                        a[use] = y0 - b[use] * z0
                    key = "_".join((feature, strata_name, "affine" if intercept else "origin"))
                    fits[key] = (a, b, strata_count * (1 + int(intercept)),
                                 len(x) if feature == "group" else used_pairs)
            for day in (3, 4):
                test = np.flatnonzero(valid & (days[:-h] == day))
                target = x[:, test+h]
                for key, (a, b, k, signals) in fits.items():
                    pred = np.clip(a[:, None] + b[:, None] * lag[:, test], 0, 300)
                    err = pred - target
                    record(key, h, day+1, err.size, (err**2).mean(), abs(err).mean(), k, k, signals)

    write(out, "point_days.csv", daily)
    overall, frontier = [], []
    for horizon in [5, 30]:
        results = []
        for model in sorted({r["model"] for r in daily}):
            subset = [r for r in daily if r["model"] == model and r["horizon_minutes"] == horizon]
            assert len(subset) == 2 and subset[0]["cells"] == subset[1]["cells"]
            first = subset[0]
            results.append(dict(horizon_minutes=horizon, model=model,
                                deployed_coefficients=first["deployed_coefficients"],
                                training_summaries=first["training_summaries"],
                                previous_bin_signals=first["previous_bin_signals"],
                                mse_seconds2=np.mean([r["mse_seconds2"] for r in subset]),
                                mae_seconds=np.mean([r["mae_seconds"] for r in subset])))
        # A model minimizes R + lambda*k if it satisfies each pairwise inequality.
        for row in results:
            k, r = row["deployed_coefficients"], row["mse_seconds2"]
            lo, hi = 0., np.inf
            dominated = False
            for candidate in results:
                dc = candidate["deployed_coefficients"] - k
                dr = r - candidate["mse_seconds2"]
                if dc == 0 and dr > 0:
                    dominated = True
                elif dc > 0:
                    lo = max(lo, dr / dc)
                elif dc < 0:
                    hi = min(hi, dr / dc)
                if dc <= 0 and dr >= 0 and (dc < 0 or dr > 0):
                    dominated = True
            row["pareto_optimal"] = not dominated
            if not dominated and lo <= hi:
                frontier.append(dict(horizon_minutes=horizon, model=row["model"], coefficients=k,
                                     mse_seconds2=r, min_lambda=lo, max_lambda=hi))
        overall.extend(results)
    write(out, "point_summary.csv", overall)
    write(out, "point_frontier.csv", frontier)

"""Paired spreading experiments at five-minute and 20-second resolution."""

import numpy as np
from numba import njit, prange
from scipy.stats import wasserstein_distance

MODELS = ['observed_sequence', 'pairwise', 'single_layer', 'mean_ml',
          'iid_smhg', 'persistent_smhg', 'observed_training_groups']
METRICS = ['final', 'peak', 'mean_active', 'outbreak', 'extinction', 'cross_class', 'arrival_minutes']


@njit(parallel=True)
def spreading_day(observed, training, means, retention, members, sizes, classes, beta, seeds, runs, day):
    (edges, steps) = observed.shape
    nodes = len(classes)
    result = np.zeros((7, runs, 7))
    gamma = 1 - np.exp(-300 / 3600)
    rate = -np.log1p(-beta)
    for rep in prange(runs):
        np.random.seed(87263 + day * 100000 + seeds * 1000 + rep)
        states = np.zeros((7, nodes), np.bool_)
        # Cycle over the nine classes to balance initial conditions.
        seedclass = rep % 9
        candidates = np.where(classes == seedclass)[0]
        selection = np.random.permutation(candidates)[:seeds]
        for mode in range(7):
            states[mode, selection] = True
        weights = observed[:, 0].copy()
        weights[means == 0] = 0
        peak = np.full(7, seeds / nodes)
        accumulated = np.zeros(7)
        arrival = np.full(7, (steps - 1) * 5.0)
        reached = np.zeros(7, np.bool_)
        for t in range(1, steps):
            pressure = np.zeros((7, nodes))
            for e in range(edges):
                size = sizes[e]
                required = int(np.ceil(0.25 * size))
                positive = means[e] > 0
                draw = 0.0
                if positive:
                    draw = training[e, np.random.randint(training.shape[1])]
                    if np.random.random() >= retention[e]:
                        weights[e] = draw
                counts = np.zeros(7, np.int32)
                for k in range(size):
                    node = members[e, k]
                    for mode in (0, 1, 3, 4, 5, 6):
                        counts[mode] += states[mode, node]
                for k in range(size):
                    node = members[e, k]
                    if counts[0] >= required:
                        pressure[0, node] += observed[e, t]
                    if positive:
                        pressure[1, node] += means[e] * (counts[1] - states[1, node]) / (size - 1)
                        if counts[3] >= required:
                            pressure[3, node] += means[e]
                        if counts[4] >= required:
                            pressure[4, node] += draw
                        if counts[5] >= required:
                            pressure[5, node] += weights[e]
                        if counts[6] >= required:
                            pressure[6, node] += observed[e, t]
            recover = np.random.random(nodes) < gamma
            uniforms = np.random.random(nodes)
            for mode in (0, 1, 3, 4, 5, 6):
                for node in range(nodes):
                    states[mode, node] = ((states[mode, node] and not recover[node]) or
                                          uniforms[node] < -np.expm1(-rate * pressure[mode, node]))
                fraction = states[mode].sum() / nodes
                accumulated[mode] += fraction / (steps - 1)
                peak[mode] = max(peak[mode], fraction)
                if not reached[mode]:
                    for node in range(nodes):
                        if classes[node] != seedclass and states[mode, node]:
                            reached[mode] = True
                            arrival[mode] = t * 5.0
                            break
            # Layer labels alone do not change the mean-weight dynamics.
            states[2] = states[3]
        for mode in (0, 1, 3, 4, 5, 6):
            result[mode, rep] = np.array([
                states[mode].sum() / nodes, peak[mode], accumulated[mode],
                1.0 * (peak[mode] >= 0.1), 1.0 * (not states[mode].any()),
                1.0 * reached[mode], arrival[mode]
            ])
        result[2, rep] = result[3, rep]
    return result


@njit(parallel=True)
def fine_replay(observed, members, sizes, classes, runs, day, beta):
    (edges, steps) = observed.shape
    nodes = len(classes)
    result = np.zeros((runs, 7))
    gamma = 1 - np.exp(-20 / 3600)
    rate = -np.log1p(-beta) / 15
    for rep in prange(runs):
        np.random.seed(87263 + day * 100000 + 3 * 1000 + rep)
        # Cycle over the nine classes to balance initial conditions.
        seedclass = rep % 9
        candidates = np.where(classes == seedclass)[0]
        state = np.zeros(nodes, np.bool_)
        state[np.random.permutation(candidates)[:3]] = True
        peak = 3 / nodes
        average = 0.0
        arrival = (steps - 15) / 3
        reached = False
        # Match the first five-minute initialization bin.
        for t in range(15, steps):
            pressure = np.zeros(nodes)
            for e in range(edges):
                if observed[e, t] == 0:
                    continue
                count = 0
                for k in range(sizes[e]):
                    count += state[members[e, k]]
                if count >= np.ceil(0.25 * sizes[e]):
                    for k in range(sizes[e]):
                        pressure[members[e, k]] += 1
            recover = np.random.random(nodes) < gamma
            uniforms = np.random.random(nodes)
            for node in range(nodes):
                state[node] = ((state[node] and not recover[node]) or
                               uniforms[node] < -np.expm1(-rate * pressure[node]))
            fraction = state.sum() / nodes
            peak = max(peak, fraction)
            average += fraction / (steps - 15)
            if not reached:
                for node in range(nodes):
                    if classes[node] != seedclass and state[node]:
                        reached = True
                        arrival = (t - 14) / 3
                        break
        result[rep] = np.array([
            state.sum() / nodes, peak, average, 1.0 * (peak >= 0.1),
            1.0 * (not state.any()), 1.0 * reached, arrival
        ])
    return result


def distances(reference, values):
    return {name: {metric: float(100 * wasserstein_distance(reference[:, i], values[m, :, i]))
                   for i, metric in enumerate(METRICS[:3])}
            for m, name in enumerate(MODELS)}


def simulate(data, mean, retention, runs):
    """Compute Wasserstein distances in percentage points, separately by condition."""
    members, sizes, classes = data["group_members"], data["group_sizes"], data["node_classes"]
    days = data["bin_day"]
    training = np.ascontiguousarray(data["weights"][:, days < 3], dtype=np.float64)
    conditions = []
    for day in (3, 4):
        observed = np.ascontiguousarray(data["weights"][:, days == day], dtype=np.float64)
        fine = np.ascontiguousarray(data["fine"][:, np.repeat(days == day, 15)])
        for beta in (.1, .3, .6):
            for seeds in (1, 3, 10):
                values = spreading_day(observed, training, mean, retention, members, sizes,
                                       classes, beta, seeds, runs, day)
                averages = {name: dict(zip(METRICS, row.mean(axis=0).tolist()))
                            for name, row in zip(MODELS, values)}
                row = dict(date=data["days"][day], beta=beta, seeds=seeds, means=averages,
                           w1_pp=distances(values[0], values))
                if seeds == 3:
                    reference = fine_replay(fine, members, sizes, classes, runs, day, beta)
                    row["w1_vs_20s_pp"] = distances(reference, values)
                    row["means_20s"] = dict(zip(METRICS, reference.mean(axis=0).tolist()))
                conditions.append(row)
            print(data["days"][day], "beta", beta, "complete", flush=True)
    peak = {name: float(np.mean([r["w1_pp"][name]["peak"] for r in conditions])) for name in MODELS}
    print("Mean peak W1 (percentage points)", peak)
    return dict(spreading=conditions, peak_w1_pp=peak)

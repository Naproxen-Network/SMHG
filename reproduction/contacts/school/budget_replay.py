"""Extend the school replay with M1 and matched occurrence-only memory."""
import os
from pathlib import Path

from numba import njit, prange
import numpy as np
import pandas as pd

BETAS = np.array([0.1, 0.3, 0.6])

@njit(inline='always')
def add_edge(states, pressure, members, sizes, required, edge, model, weight):
    n = sizes[edge]
    req = required[edge]
    for b in range(3):
        count = 0
        for j in range(n):
            count += states[b, model, members[edge, j]]
        if count >= req:
            for j in range(n):
                pressure[b, model, members[edge, j]] += weight


@njit(parallel=True)
def process(train, first, edges, ret, members, sizes, classes, seeds, day, runs, positives, npos):
    nodes = len(classes)
    result = np.zeros((3,3,runs))
    gamma = 1 - np.exp(-300/3600)
    rates = -np.log1p(-BETAS)
    required = (sizes+3)//4
    cursors = np.zeros(runs,dtype=np.int64)
    for rep in prange(runs):
        key = 87263+day*100000+seeds*1000+rep
        np.random.seed(10000000+key)
        extra = np.random.random(24576)
        cursor = 0
        np.random.seed(key)
        states = np.zeros((3,3,nodes),dtype=np.bool_)
        candidates = np.where(classes==rep%9)[0]
        selection = np.random.permutation(candidates)[:seeds]
        for b in range(3):
            for m in range(3):
                states[b,m,selection] = True
        weights = np.empty((len(edges),3))
        for idx in range(len(edges)):
            for m in range(3):
                weights[idx,m] = first[edges[idx]]
        pressure = np.zeros((3,3,nodes))
        peak = np.full((3,3),seeds/nodes)
        for t in range(1,108):
            pressure.fill(0.)
            for idx in range(len(edges)):
                draw = train[idx,np.random.randint(train.shape[1])]
                u = np.random.random()
                # The occurrence-only arm shares the M20 retain/refresh draw.
                # Retained positives are sampled from that group's positive training law.
                if u >= ret[idx,1]:
                    weights[idx,2] = draw
                elif weights[idx,2] > 0:
                    weights[idx,2] = positives[idx,int(extra[cursor % 24576]*npos[idx])]
                    cursor += 1
                for m in range(3):
                    if m < 2 and u >= ret[idx,m]:
                        weights[idx,m] = draw
                    if weights[idx,m] > 0:
                        add_edge(states,pressure,members,sizes,required,edges[idx],m,weights[idx,m])
            recover = np.random.random(nodes) < gamma
            uniforms = np.random.random(nodes)
            for b in range(3):
                for m in range(3):
                    active = 0
                    for i in range(nodes):
                        if not (states[b,m,i] and not recover[i]):
                            p = pressure[b,m,i]
                            states[b,m,i] = p > 0 and uniforms[i] < -np.expm1(-rates[b]*p)
                        active += states[b,m,i]
                    f = active/nodes
                    peak[b,m] = max(peak[b,m],f)
                    if t==107:
                        result[b,m,rep] = peak[b,m]
        cursors[rep] = cursor
    return result, cursors



def main():
    work = Path(os.environ["CONTACT_RUN"])
    school = work / "school"
    fit = np.load(school / "results/fitted_model.npz")
    data = np.load(school / "contacts_5min.npz")
    original = np.load(school / "results/spreading_runs.npz")
    params = pd.read_csv(work / "matched/params.csv", float_precision="round_trip")
    coeff = params[params.site == "school"].set_index(["model", "stratum"]).r
    edges = np.flatnonzero(fit["seen"])
    days = data["bin_day"]
    w = data["weights"].astype(float)
    train = np.ascontiguousarray(w[edges][:, days < 3])
    ret = np.column_stack((np.full(len(edges), coeff["M1", 0]),
                           fit["retention"][edges]))
    npos = (train > 0).sum(axis=1)
    positives = np.zeros((len(edges), npos.max()))
    for i, seq in enumerate(train):
        positives[i, :npos[i]] = seq[seq > 0]
    baseline = original["outcomes"]
    runs = baseline.shape[2]
    metric_idx = list(original["metric_names"]).index("peak")
    baseline = baseline[:, :, :, metric_idx]
    models = list(original["models"])
    records = []
    names = ["M0","M1","M20","occ"]
    for day in (3,4):
        first = np.ascontiguousarray(w[:, days == day][:,0])
        for seeds in (1,3,10):
            y, used = process(train, first, edges, ret, data["group_members"], data["group_sizes"],
                              data["node_classes"], seeds, day, runs, positives, npos)
            if used.max() > 24576:
                raise ValueError("Independent draw buffer exhausted")
            selected = (original["setting_day"] == day) & (original["setting_seeds"] == seeds)
            np.testing.assert_array_equal(original["setting_beta"][selected], BETAS)
            np.testing.assert_array_equal(y[:,1], baseline[selected,models.index("persistent_smhg")])
            observed = baseline[selected,models.index("observed_sequence")]
            independent = baseline[selected,models.index("iid_smhg")]
            outcomes = np.concatenate([independent[:,None], y], axis=1)
            # Equal sample counts give W1 as the mean absolute difference of sorted samples.
            diff = 100 * abs(np.sort(outcomes,axis=2) - np.sort(observed,axis=1)[:,None]).mean(axis=2)
            for i, beta in enumerate(BETAS):
                for j, name in enumerate(names):
                    records.append(dict(december=day+2, seeds=seeds, beta=beta, model=name,
                                        runs=runs, peak_w1_pp=diff[i,j]))
            print("Matched replay", day, seeds, flush=True)
    frame = pd.DataFrame(records)
    frame.to_csv(school / "budget_replay.csv", index=False)
    print(frame.groupby("model").peak_w1_pp.mean())


if __name__ == "__main__":
    main()

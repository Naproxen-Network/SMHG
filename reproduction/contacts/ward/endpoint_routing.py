"""Post hoc held-out test of partner identity, conditional on a cross-role contact.

Both orientations of every eligible anonymous pair-frame are scored equally.
All predictors are static during the test. No forecast uses the test contact graph.
"""
from hashlib import sha256
import os
from pathlib import Path
import json

import numpy as np
import pandas as pd

from connectors import PERMUTATION_SEEDS, activity_strata, one_to_one, permute_identities


ROOT = Path(os.environ["CONTACT_RUN"]) / "ward"
DIGEST = "12124ddc438300bcaea0022d4937e0e566679e1fd8f11f16a62214fbebc2b012"
FRAME_SECONDS = 20
WINDOW_SECONDS = 300
BLOCK_WINDOWS = 48
# Every candidate retains at least 1% of the role-activity baseline component.
MIXING_GRID = np.arange(100) / 100


def partner_laws(training, connector, roles):
    """Each row is conditional on source identity and must sum to 1 in each outside role."""
    baseline = np.zeros(training.shape, dtype=float)
    network = np.zeros_like(baseline)
    for sender in np.unique(roles):
        for receiver in np.unique(roles):
            if sender == receiver:
                continue
            block = np.ix_(roles == sender, roles == receiver)
            counts = training[block].sum(axis=0) + 1  # one pair-frame per candidate
            popular = counts / counts.sum()
            baseline[block] = popular
            weights = connector[block]
            mass = weights.sum(axis=1, keepdims=True)
            observed = np.divide(weights, mass, out=np.broadcast_to(popular, weights.shape).copy(),
                                 where=mass > 0)
            np.testing.assert_allclose(observed.sum(axis=1), 1)
            network[block] = observed
    return baseline, network


def loss(counts, law):
    used = counts > 0
    if not used.any():
        return float('nan')
    return float(-np.average(np.log2(law[used]), weights=counts[used]))


def oriented_counts(a, b, n):
    undirected = np.bincount(a * n + b, minlength=n * n).reshape(n, n)
    return undirected + undirected.T


def main():
    raw = Path(os.environ["CONTACT_DATA"]) / "hospital_lyon_contacts.dat.gz"
    assert sha256(raw.read_bytes()).hexdigest() == DIGEST
    events = pd.read_csv(raw, sep=r'\s+', header=None,
                         names=['right', 'a', 'b', 'role_a', 'role_b'])
    with np.load(ROOT / 'arrays.npz') as data:
        train_end, val_end, origin = (int(data[k]) for k in ('train_end','val_end','origin'))
        n_windows = data['seconds'].shape[0]
        seen = data['train_seen'].astype(bool)
        ids, roles = data['ids'][seen], data['roles'][seen]
        activity = data['node_train_seconds'][seen]
        train_archive = data['C_train'][np.ix_(seen, seen)]
    ix = pd.Index(ids)
    frame_end = events.right.to_numpy()
    w = (frame_end - FRAME_SECONDS - origin) // WINDOW_SECONDS
    a, b = ix.get_indexer(events.a), ix.get_indexer(events.b)
    is_cross = (events.role_a != events.role_b).to_numpy()
    known = (a >= 0) & (b >= 0)
    assert set(events.loc[w < train_end,'a']) | set(events.loc[w < train_end,'b']) == set(ids)
    assert (roles[a[known]] == events.role_a.to_numpy()[known]).all()
    assert (roles[b[known]] == events.role_b.to_numpy()[known]).all()
    assert (w >= 0).all()
    n = len(ids)

    def matrix(start, stop):
        take = is_cross & known & (w >= start) & (w < stop)
        return oriented_counts(a[take], b[take], n)

    train = matrix(0,train_end)
    np.testing.assert_array_equal(train * FRAME_SECONDS, train_archive)
    validation = matrix(train_end,val_end)
    test = matrix(val_end,n_windows)
    starts = list(range(val_end, n_windows, BLOCK_WINDOWS))
    blocks = [matrix(start,min(start+BLOCK_WINDOWS,n_windows)) for start in starts]
    np.testing.assert_array_equal(test, np.sum(blocks,axis=0))

    # Uniform, conditional popularity, and three connector choices use identical candidates.
    n_roles = {role:int(np.sum(roles == role)) for role in np.unique(roles)}
    base, _ = partner_laws(train,train,roles)
    uniform = np.array([[0 if left == right else 1/n_roles[right] for right in roles]
                        for left in roles])
    params = {}
    laws = {'role_uniform':uniform, 'role_activity':base}
    controls = {'one_to_one':one_to_one(train_archive,roles),'measured':train_archive}
    strata = activity_strata(roles,activity)
    for seed in PERMUTATION_SEEDS:
        controls['permuted_'+str(seed)] = permute_identities(train_archive,strata,seed)[0]
    for name, connector in controls.items():
        _, component = partner_laws(train,connector,roles)
        val_scores = [loss(validation,base + x*(component-base)) for x in MIXING_GRID]
        chosen = float(MIXING_GRID[np.argmin(val_scores)])
        params[name] = chosen
        laws[name] = base + chosen * (component-base)
    scores, by_block = [], []
    for name, law in laws.items():
        assert (law[roles[:,None] != roles] > 0).all()
        summary_row = dict(model=name, validation_mix=params.get(name),
                           validation_logloss_bits=loss(validation,law),
                           test_logloss_bits=loss(test,law))
        if name in controls:
            # Count the empirical connector itself before mixing in the common fallback.
            supported = np.triu(controls[name] > 0, 1)
            summary_row['connector_pairs'] = int(supported.sum())
            summary_row['test_pair_frames_on_connector'] = int(test[supported].sum())
        scores.append(summary_row)
        for start, block in zip(starts,blocks):
            by_block.append(dict(model=name, start_window=start, end_window_exclusive=min(start+BLOCK_WINDOWS,n_windows),
                                 pair_frames=int(block.sum()//2), logloss_bits=loss(block,law)))

    score = pd.DataFrame(scores).set_index('model')
    score.to_csv(ROOT/'tables/endpoint_routing_scores.csv')
    pd.DataFrame(by_block).to_csv(ROOT/'tables/endpoint_routing_blocks.csv',index=False)
    coverage = []
    for name,start,end in [('train',0,train_end),('validation',train_end,val_end),('test',val_end,n_windows)]:
        rows = is_cross & (w >= start) & (w < end)
        m = matrix(start,end)
        coverage.append(dict(split=name, complete_windows=end-start,
                             total_cross_role_pair_frames=int(rows.sum()),
                             both_training_seen_pair_frames=int(m.sum()//2),
                             both_training_seen_directed_observations=int(m.sum()),
                             covered_fraction=float(m.sum()/2/rows.sum()),
                             eligible_distinct_dyads=int(np.count_nonzero(np.triu(m,1))),
                             eligible_pair_frames_on_previously_unobserved_dyads=int(np.triu(m*(train==0),1).sum())))
    pd.DataFrame(coverage).to_csv(ROOT/'tables/endpoint_routing_coverage.csv',index=False)
    observed = score.at['measured','test_logloss_bits']
    shuffled = score.loc[score.index.str.startswith('permuted_'),'test_logloss_bits']
    summary = dict(raw_sha256=DIGEST, training_roster=n, roles=n_roles,
                   score='bits per directed cross-role 20-second contact-frame; both endpoints on training roster',
                   conditioning='a cross-role contact occurs, source identity and receiving role given',
                   evaluation='post hoc secondary endpoint; static forecasts; single chronological ward holdout',
                   test_windows=n_windows-val_end, permutation_seeds=len(shuffled),
                   permutations_strictly_better=int((shuffled<observed).sum()),
                   permutations_tied=int((shuffled==observed).sum()),
                   permutation_min=float(shuffled.min()), permutation_median=float(shuffled.median()),
                   permutation_max=float(shuffled.max()))
    (ROOT/'endpoint_routing_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(score.iloc[:4].to_string())
    print(summary)
    print(coverage[-1])


if __name__ == '__main__':
    main()

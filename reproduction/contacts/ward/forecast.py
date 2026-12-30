"""Fit on the first 48 h and forecast recorded group contact seconds, one window ahead."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from connectors import PERMUTATION_SEEDS, activity_strata, one_to_one, permute_identities


HERE = Path(os.environ["CONTACT_RUN"]) / "ward"
SUPPORT = np.arange(16) * 20
BLOCK_WINDOWS = 48  # consecutive four-hour blocks, including the remaining test windows


def empirical_law(train):
    mass = np.stack([(train == s).mean(axis=0) for s in SUPPORT])
    assert np.allclose(mass.sum(axis=0), 1)
    abs_cost = np.einsum("ij,jg->ig", abs(SUPPORT[:, None] - SUPPORT), mass)
    # half_gini = E|X-X'|/2 for independent copies of the training law.
    half_gini = (mass * abs_cost).sum(axis=0) / 2
    mean = np.einsum("s,sg->g", SUPPORT, mass)
    median = np.median(train, axis=0)
    return mass, abs_cost, half_gini, mean, median


@dataclass
class ScoreTerms:
    # CRPS((1-r)F + r delta_x, y) = base + r*linear + r**2*quadratic.
    base: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray


def score_terms(y, previous, abs_cost, half_gini):
    g = np.arange(y.shape[1])[None, :]
    ay = abs_cost[y.astype(int) // 20, g]
    ax = abs_cost[previous.astype(int) // 20, g]
    return ScoreTerms(ay - half_gini, abs(y - previous) - ay + 2 * half_gini - ax,
                      ax - half_gini)


def optimal_constant(terms):
    denom = 2 * terms.quadratic.sum()
    return float(np.clip(-terms.linear.sum() / denom, 0, 1)) if denom else 0.


def endpoint_fit(terms, z, shared):
    """Globally minimize the training quadratic over r(0) and r(1) in [0,1]."""
    u, v = 1 - z, z
    q, linear = terms.quadratic, terms.linear
    h00, h01, h11 = (q * u * u).sum(), (q * u * v).sum(), (q * v * v).sum()
    quadratic = np.array([[h00, h01], [h01, h11]])
    b = np.array([(linear * u).sum(), (linear * v).sum()])
    interior = np.linalg.lstsq(2 * quadratic, -b, rcond=None)[0]
    candidates = [np.array([shared, shared])]
    if np.all((interior >= 0) & (interior <= 1)):
        candidates.append(interior)
    for fixed in (0, 1):
        free = 1 - fixed
        for value in (0., 1.):
            edge = np.zeros(2)
            edge[fixed] = value
            denominator = 2 * quadratic[free, free]
            edge[free] = np.clip(-(b[free] + 2 * quadratic[free, fixed] * value) / denominator,
                                 0, 1) if denominator else (b[free] < 0)
            candidates.append(edge)
    best = min(candidates, key=lambda w: b @ w + w @ quadratic @ w)
    return float(best[0]), float(best[1])


def role_only(C, roles, seen):
    """Give each partner role's observed total to all its training-known members equally."""
    result = np.zeros(C.shape, dtype=float)
    for role in np.unique(roles[seen]):
        cols = np.flatnonzero(seen & (roles == role))
        result[:, cols] = C[:, cols].sum(axis=1, keepdims=True) / len(cols)
    np.testing.assert_allclose(result.sum(axis=1), C.sum(axis=1))
    return result


def partner_weights(C, members, seen):
    weights = np.einsum("gi,ij->gj", members, C)
    if np.any(weights[:, ~seen]):
        raise ValueError('Forecast refers to a cross-role endpoint unseen in training')
    totals = weights.sum(axis=1, keepdims=True)
    # Zero observed partner mass gives z=0. This rule is fixed for all connectors.
    weights = np.divide(weights, totals, out=np.zeros_like(weights, dtype=float), where=totals > 0)
    return weights, int((totals == 0).sum())


@dataclass
class Model:
    name: str
    history: str
    r0: float = 0.
    r1: float = 0.
    weights: object = None
    point: bool = False
    k: int = 0
    seed: object = None
    no_partners: object = None


def scores(crps, error, targets):
    positive = targets > 0
    return dict(n_targets=targets.size, n_positive=int(positive.sum()), crps_s=crps.mean(),
                mae_s=np.abs(error).mean(), rmse_s=np.sqrt(np.mean(error**2)),
                crps_positive_s=crps[positive].mean() if positive.any() else None,
                mae_positive_s=np.abs(error[positive]).mean() if positive.any() else None,
                rmse_positive_s=np.sqrt(np.mean(error[positive]**2)) if positive.any() else None)


def coverage(period, label, all_seconds, seen_groups, sizes):
    rows = []
    for subset, use in [('all', np.ones(len(sizes), dtype=bool)), ('size3plus', sizes >= 3)]:
        full = all_seconds[period][:, use]
        seen = all_seconds[period][:, use & seen_groups]
        row = dict(split=label, subset=subset, windows=len(period), train_groups=int((use & seen_groups).sum()))
        for key, fun in [('active_groups', lambda a: a.any(axis=0).sum()),
                         ('positive_targets', np.count_nonzero), ('seconds', np.sum)]:
            row[key + '_all'], row[key + '_seen'] = int(fun(full)), int(fun(seen))
            row[key + '_coverage'] = fun(seen) / fun(full) if fun(full) else None
        rows.append(row)
    return rows


def run(root):
    with np.load(root/'arrays.npz') as f:
        src = {key: f[key] for key in ('seconds','pair_min','node_activity_train_dyads','node_train_seconds',
               'member','ids','roles','C_train','train_seen','train_end','val_end','origin')}
    all_seconds = src['seconds']
    train_end, val_end = int(src['train_end']), int(src['val_end'])
    if not 1 < train_end < val_end < len(all_seconds):
        raise ValueError('Invalid temporal split')
    support = all_seconds[:train_end].any(axis=0)
    members = src['member'][support].astype(float)
    all_sizes = src['member'].sum(axis=1)
    n_groups = int(support.sum())
    group_ids = np.flatnonzero(support)
    known = src['train_seen'].astype(bool)
    C = src['C_train'].astype(float)
    if members[:, ~known].any() or C[~known,:].any() or C[:,~known].any():
        raise ValueError('Held-out person appears in the training topology')
    s = all_seconds[:, support].astype(float)
    pairs = src['pair_min'][:, support].astype(float)
    for series in (s, pairs):
        if np.any((series % 20 != 0) | (series < 0) | (series > 300)):
            raise ValueError('Contact seconds outside the discrete support')
    # Read activity only on same-role dyads recorded by the training cutoff.
    node_activity = src['node_activity_train_dyads'].astype(float)
    if node_activity.min() < 0 or node_activity.max() > 1:
        raise ValueError('Activity must be a fraction of the 15 frames')
    mass, abs_cost, half_gini, mu, median = empirical_law(s[:train_end])
    training = score_terms(s[1:train_end], s[:train_end-1], abs_cost, half_gini)
    shared = optimal_constant(training)
    (root/'forecast_shared.json').write_text(json.dumps({'shared_r':shared, 'training_windows':train_end,
         'training_transitions':train_end-1,'training_groups':n_groups}, indent=2)+'\n')
    pair_train = score_terms(s[1:train_end], pairs[:train_end-1], abs_cost, half_gini)
    pair_r = optimal_constant(pair_train)
    models = [Model('mean_point','mean',point=True), Model('median_point','median',point=True),
              Model('iid_empirical','exact'), Model('last_point','exact',1,1,point=True),
              Model('shared_memory','exact',shared,shared,k=1),
              Model('shared_mean_point','exact',shared,shared,point=True,k=1),
              Model('pair_min_memory','pair',pair_r,pair_r,k=1)]
    roles = src['roles'].astype(str)
    strata = activity_strata(roles, src['node_train_seconds'], eligible=known)
    matched = np.zeros_like(C)
    matched[np.ix_(known,known)] = one_to_one(C[np.ix_(known,known)],roles[known])
    connector_inputs = [('endpoint_true',C,None), ('endpoint_role',role_only(C,roles,known),None),
                        ('endpoint_match',matched,None)]
    maps = []
    for j, seed in enumerate(PERMUTATION_SEEDS):
        permuted, order = permute_identities(C, strata, seed)
        connector_inputs.append((f'endpoint_perm_{j:02d}',permuted,seed))
        maps.extend(dict(permutation=j, seed=seed, destination_id=int(src['ids'][i]),
                         source_id=int(src['ids'][order[i]])) for i in np.flatnonzero(known))
    for name, connector, seed in connector_inputs:
        weights, absent = partner_weights(connector, members, known)
        # Lagged z for a training target uses activities from the immediately previous window.
        z_train = np.einsum("tn,gn->tg", node_activity[:train_end-1], weights)
        r0, r1 = endpoint_fit(training, z_train, shared)
        models.append(Model(name,'exact',r0,r1,weights,k=2,seed=seed,no_partners=absent))
        if name == 'endpoint_true':
            models.append(Model('endpoint_mean_point','exact',r0,r1,weights,point=True,k=2,no_partners=absent))

    table = root/'tables';table.mkdir(exist_ok=True)
    pd.DataFrame(maps).to_csv(table/'forecast_identity_maps.csv',index=False)
    pd.DataFrame([dict(model=m.name, fitted_memory_parameters=m.k, intercept=m.r0,
                       slope=m.r1-m.r0, retention_z1=m.r1, permutation_seed=m.seed,
                       zero_partner_groups=m.no_partners, predictive_type='point' if m.point else 'distribution')
                  for m in models]).to_csv(root/'forecast_parameters.csv',index=False)
    # One-way evaluation. Parameters and supports above are final before accessing validation targets.
    # The test block is then traversed once, with all models scored in parallel on the same targets.
    splits = {'train':np.arange(1,train_end), 'validation':np.arange(train_end,val_end),
              'test':np.arange(val_end,len(s))}
    views = {'all':np.ones(n_groups,dtype=bool),'size3plus':all_sizes[support]>=3}
    all_scores, blocks, covers, predictions = [], [], [], {}
    for split, times in splits.items():
        y, prev, prev_pair = s[times], s[times-1], pairs[times-1]
        terms = score_terms(y, prev, abs_cost, half_gini)
        pair_terms = score_terms(y, prev_pair, abs_cost, half_gini)
        covers += coverage(times if split!='train' else np.arange(train_end),split,all_seconds,support,all_sizes)
        for model in models:
            z = np.einsum("tn,gn->tg", node_activity[times-1], model.weights) if model.weights is not None else 0.
            r = model.r0 + (model.r1 - model.r0) * z
            if model.history == 'median':
                mean = np.broadcast_to(median,y.shape)
            else:
                x = prev_pair if model.history=='pair' else prev
                mean = (1-r)*mu + r*x
            error = mean-y
            term = pair_terms if model.history=='pair' else terms
            crps = abs(error) if model.point else term.base + r*term.linear + r**2*term.quadratic
            if crps.min() < -1e-9:
                raise ValueError('Negative CRPS')
            for name, groups in views.items():
                a, b, c = crps[:,groups], error[:,groups], y[:,groups]
                row = dict(model=model.name,split=split,subset=name)
                all_scores.append(dict(**row,**scores(a,b,c)))
                if split in ('validation','test'):
                    for j,i in enumerate(range(0,len(times),BLOCK_WINDOWS)):
                        end=min(i+BLOCK_WINDOWS,len(times)); start_window=int(times[i]); stop_window=int(times[end-1]+1)
                        blocks.append(dict(**row, block_id=j, start_window=start_window,stop_window=stop_window,
                            start_hour=(start_window*300/3600),stop_hour=(stop_window*300/3600),
                            **scores(a[i:end],b[i:end],c[i:end])))
            if split=='test':
                # Atomic deterministic forecasts share their means with the corresponding mixture.
                # For a distribution, (training_mass, lagged atom, retention) reconstructs its full law.
                predictions['mean__'+model.name] = mean.astype('float32')
                predictions['retention__'+model.name] = np.asarray(r,dtype='float32')
    data = pd.DataFrame(all_scores)
    data.to_csv(root/'forecast_scores.csv',index=False)
    pd.DataFrame(blocks).to_csv(root/'forecast_blocks.csv',index=False)
    block_coverage = []
    for i in range(val_end, len(s), BLOCK_WINDOWS):
        times = np.arange(i, min(i + BLOCK_WINDOWS, len(s)))
        for record in coverage(times, 'test', all_seconds, support, all_sizes):
            record.update(start_hour=i/12, stop_hour=(times[-1]+1)/12)
            block_coverage.append(record)
    pd.DataFrame(block_coverage).to_csv(root/'block_coverage.csv', index=False)
    pd.DataFrame(covers).to_csv(root/'forecast_coverage.csv',index=False)
    test=splits['test']
    np.savez_compressed(root/'forecast_test_predictions.npz', group_ids=group_ids,
        target_window=test, observed_seconds=all_seconds[test][:,support],
        exact_lag=s[test-1].astype('int16'),pair_min_lag=pairs[test-1].astype('int16'),
        atom_seconds=SUPPORT, training_mass=mass, **predictions)
    summary={'window_seconds':300,'support_seconds':SUPPORT.tolist(),'origin':int(src['origin']),
             'train_end_window':train_end,'validation_end_window':val_end,'test_end_window':len(s),
             'train_groups':n_groups,'train_groups_size3plus':int(views['size3plus'].sum()),
             'train_people':int(known.sum()),'shared_r':shared,'pair_min_r':pair_r,
             'activity_basis':'preceding-window same-role activity on training-seen dyads only',
             'estimated_positive_mass_cells':int(np.count_nonzero(mass)),
             'empirical_law_degrees_given_occupied_support':int(np.count_nonzero(mass)-n_groups),
             'permutations':len(PERMUTATION_SEEDS),'block_windows':BLOCK_WINDOWS,'endpoint_tests':{}}
    for subset in views:
        part=data[(data.split=='test') & (data.subset==subset)].set_index('model')
        v=float(part.loc['endpoint_true','crps_s']); perms=part.loc[part.index.str.startswith('endpoint_perm_'),'crps_s']
        summary['endpoint_tests'][subset]={'true_crps_s':v,'role_only_crps_s':float(part.loc['endpoint_role','crps_s']),
            'match_crps_s':float(part.loc['endpoint_match','crps_s']),
            'perm_mean_crps_s':float(perms.mean()),'perm_min_crps_s':float(perms.min()),
            'perm_max_crps_s':float(perms.max()),'n_perms_scoring_below_true':int((perms<v).sum()),
            'n_perms_tied_true':int((perms==v).sum())}
    (root/'forecast_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    cmd=argparse.ArgumentParser(description=__doc__);cmd.add_argument('--root',type=Path,default=HERE)
    run(cmd.parse_args().root)

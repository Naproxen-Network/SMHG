"""Cross-check every held-out forecast by integrating its CDF on 20-second bins."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ["CONTACT_RUN"]) / "ward"


def main():
    truth = np.load(ROOT / 'arrays.npz')
    saved = np.load(ROOT / 'forecast_test_predictions.npz')
    scores = pd.read_csv(ROOT / 'forecast_scores.csv').query("split == 'test'").set_index(['model', 'subset'])
    params = pd.read_csv(ROOT / 'forecast_parameters.csv').set_index('model')
    blocks = pd.read_csv(ROOT / 'forecast_blocks.csv').query("split == 'test'")
    group_ids = saved['group_ids']
    train = int(truth['train_end'])
    test = saved['target_window']
    np.testing.assert_array_equal(test, np.arange(int(truth['val_end']), len(truth['seconds'])))
    np.testing.assert_array_equal(group_ids, np.flatnonzero(truth['seconds'][:train].any(axis=0)))
    actual = truth['seconds'][np.ix_(test, group_ids)]
    np.testing.assert_array_equal(saved['observed_seconds'], actual)
    np.testing.assert_array_equal(saved['exact_lag'], truth['seconds'][np.ix_(test - 1, group_ids)])
    np.testing.assert_array_equal(saved['pair_min_lag'], truth['pair_min'][np.ix_(test - 1, group_ids)])
    atoms = saved['atom_seconds']
    mass = np.stack([(truth['seconds'][:train, group_ids] == a).mean(axis=0) for a in atoms])
    np.testing.assert_allclose(mass, saved['training_mass'])
    population = {'all': np.ones(len(group_ids), dtype=bool),
                  'size3plus': truth['member'][group_ids].sum(axis=1) >= 3}
    train_cdf = mass.cumsum(axis=0)
    training_mean = (atoms[:, None] * mass).sum(axis=0)
    max_delta = 0.
    max_block_delta = 0.
    for model, setting in params.iterrows():
        mean = saved['mean__' + model].astype(float)
        r = saved['retention__' + model].astype(float)
        latest = saved['pair_min_lag' if model == 'pair_min_memory' else 'exact_lag']
        if model != 'median_point':
            np.testing.assert_allclose(mean, (1-r) * training_mean + r * latest, rtol=2e-6, atol=1e-5)
        else:
            np.testing.assert_allclose(mean,np.broadcast_to(np.median(truth['seconds'][:train, group_ids],axis=0),actual.shape))
        error = mean - actual
        if setting['predictive_type'] == 'point':
            crps = np.abs(error)
        else:
            crps = np.zeros(actual.shape)
            for i, width in enumerate(np.diff(atoms)):
                cdf = (1-r)*train_cdf[i] + r*(latest <= atoms[i])
                crps += width * (cdf - (actual <= atoms[i]))**2
        for name, subset in population.items():
            v, e = crps[:, subset], error[:, subset]
            ref = scores.loc[(model,name)]
            difference = max(abs(v.mean()-ref.crps_s),abs(abs(e).mean()-ref.mae_s),
                             abs(np.sqrt((e**2).mean()) - ref.rmse_s))
            max_delta = max(max_delta, difference)
            for block in blocks[(blocks.model == model) & (blocks.subset == name)].itertuples():
                active = (test >= block.start_window) & (test < block.stop_window)
                max_block_delta = max(max_block_delta, abs(v[active].mean() - block.crps_s))
    # Predictions are archived as float32. The scoring code computes in float64.
    assert max(max_delta, max_block_delta) < 2e-5
    out = dict(held_out_models=len(params), tested_group_windows=actual.size,
               max_absolute_score_discrepancy_seconds=max_delta,
               max_absolute_block_CRPS_discrepancy_seconds=max_block_delta,
               method='Exact discrete CDF integral; independent check against archived forecasts')
    (ROOT/'forecast_checks.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':
    main()

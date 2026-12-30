#!/usr/bin/env python3
"""Train on Dec 2--4 and evaluate observed contacts and replayed spreading Dec 5--6."""
from pathlib import Path
import argparse
import json
import numpy as np
import os
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'CODE' / 'school'))
from run import prepare
from comparison import conditional_codes, point_cost
from replay import MODELS, METRICS, spreading_day, fine_replay
from scipy.stats import wasserstein_distance

ROOT = Path(os.environ["CONTACT_RUN"]) / 'school'
OUT = ROOT / 'results'


def fit(data):
    weights = data['weights'].astype(np.float64)
    training = data['bin_day'] < 3
    samples = np.rint(weights[:, training] * 15).astype(int)
    pmf = np.array([np.bincount(row, minlength=16) / len(row) for row in samples])
    support = np.arange(16)/15
    mean = np.sum(pmf * support, axis=1)
    seen = mean > 0
    variance = np.sum(pmf * support**2, axis=1) - mean**2
    strata = 2 * data['group_layer'] + (data['group_sizes'] >= 3)
    retention = np.zeros(len(mean))
    strata_report = []
    for stratum in sorted(np.unique(strata)):
        select = (strata == stratum) & seen
        numerator = denominator = 0.
        for day in range(3):
            w = weights[select][:, data['bin_day'] == day] - mean[select, None]
            numerator += np.sum(w[:, :-1] * w[:, 1:])
            denominator += np.sum(w[:, :-1]**2)
        raw = numerator / denominator if denominator else 0.
        r = float(np.clip(raw, 0, .999))
        retention[select] = r
        strata_report.append(dict(stratum=int(stratum), layer=str(data['layer_names'][stratum//2]),
                                  order='higher_order' if stratum%2 else 'dyad',groups=int(select.sum()),
                                  retention=r, raw_retention=float(raw),
                                  correlation_minutes=float(-5/np.log(r)) if r>0 else 0.))
    acf=[]
    for lag in range(7):
        numerator=denominator=0.
        for day in range(3):
            w=weights[seen][:, data['bin_day']==day]-mean[seen,None]
            x=w[:,:w.shape[1]-lag]; y=w[:,lag:]
            numerator+=np.sum(x*y);denominator+=np.sum(x*x)
        acf.append(numerator/denominator)
    fitted_acf=[float(np.sum(variance*retention**lag)/variance.sum()) for lag in range(7)]
    np.savez_compressed(OUT/'fitted_model.npz',mean=mean,pmf=pmf,retention=retention,
                        seen=seen,stratum=strata,acf=acf,fitted_acf=fitted_acf)
    return dict(mean=mean,pmf=pmf,retention=retention,seen=seen,strata_report=strata_report,
                acf=acf,fitted_acf=fitted_acf)


def score_contacts(data, model):
    w=data['weights'].astype(np.float64);mu=model['mean'];r=model['retention'];seen=model['seen']
    grid=np.arange(15)/15
    cdf=np.cumsum(model['pmf'],axis=1)[:,:15]
    median=np.argmax(np.cumsum(model['pmf'],axis=1)>=.5,axis=1)/15
    scores=[]
    for day in (3,4):
        block=w[:,data['bin_day']==day]
        for horizon in (1,3,6):
            x=block[:,:-horizon];y=block[:,horizon:]
            # Forecast all held-out group identities. New groups are assigned zero by every model.
            forecast_x=np.where(seen[:,None],x,0.)
            empirical_mean=np.broadcast_to(mu[:,None],y.shape)
            means={'mean_ml':empirical_mean,'training_median':np.broadcast_to(median[:,None],y.shape),'iid_smhg':empirical_mean,
                   'persistent_smhg':r[:,None]**horizon*forecast_x+(1-r[:,None]**horizon)*mu[:,None],
                   'copy_last':forecast_x}
            positive={'mean_ml':(empirical_mean>0).astype(float),
                      'training_median':np.broadcast_to((median[:,None]>0).astype(float),y.shape),
                      'iid_smhg':np.broadcast_to(1-model['pmf'][:,0,None],y.shape),
                      'persistent_smhg':r[:,None]**horizon*(forecast_x>0)+(1-r[:,None]**horizon)*(1-model['pmf'][:,0,None]),
                      'copy_last':(forecast_x>0).astype(float)}
            sums={name:np.zeros(y.shape) for name in means}
            for k,cutoff in enumerate(grid):
                target=(y<=cutoff+1e-7)
                empirical=cdf[:,k,None]
                memory=r[:,None]**horizon*(forecast_x<=cutoff+1e-7)+(1-r[:,None]**horizon)*empirical
                sums['iid_smhg']+=(empirical-target)**2/15
                sums['persistent_smhg']+=(memory-target)**2/15
            sums['mean_ml']=np.abs(y-empirical_mean)
            sums['training_median']=np.abs(y-median[:,None])
            sums['copy_last']=np.abs(y-forecast_x)
            for name, predictions in means.items():
                subsets = [('all', np.ones(len(seen), bool)), ('training_groups', seen), ('new_groups', ~seen)]
                for order, eligible in [('dyads', data['group_sizes'] == 2), ('higher_order', data['group_sizes'] >= 3)]:
                    subsets.extend([(order + '_all', eligible), (order + '_training_groups', eligible & seen),
                                    (order + '_new_groups', eligible & ~seen)])
                for subset, select in subsets:
                    scores.append(dict(day=int(day), date=str(data['days'][day]),model=name,horizon_bins=horizon,
                                       subset=subset,count=int(select.sum()*y.shape[1]),
                                       crps=float(sums[name][select].mean()),
                                       mse=float(np.mean((predictions[select]-y[select])**2)),
                                       brier=float(np.mean((positive[name][select]-(y[select]>0))**2))))
    return scores


def run_resolution(report):
    fine = np.load(ROOT / 'contacts_20s.npz')
    coarse = np.load(OUT / 'spreading_runs.npz')
    report['resolution'] = []
    outcomes = []
    settings = []
    for day in (3, 4):
        observed = np.ascontiguousarray(fine['weights'][:, fine['bin_day'] == day])
        for beta in (.1, .3, .6):
            values = fine_replay(observed, fine['group_members'], fine['group_sizes'],
                                 fine['node_classes'], report['protocol']['runs'], day, beta)
            index = np.flatnonzero((coarse['setting_day'] == day) &
                                   (coarse['setting_beta'] == beta) &
                                   (coarse['setting_seeds'] == 3))[0]
            prediction = coarse['outcomes'][index]
            distances = {
                name: {metric: float(wasserstein_distance(values[:, i], prediction[mode, :, i]))
                       for i, metric in enumerate(METRICS[:3])}
                for mode, name in enumerate(MODELS)
            }
            report['resolution'].append(dict(
                day=day, beta=beta, seeds=3,
                mean_20s=dict(zip(METRICS, values.mean(axis=0).tolist())),
                mean_5min=dict(zip(METRICS, prediction[0].mean(axis=0).tolist())),
                wasserstein=distances['observed_sequence'],
                by_model_wasserstein=distances))
            outcomes.append(values)
            settings.append((day, beta))
            print(day, beta, '20s sensitivity completed', flush=True)
    np.savez_compressed(OUT / 'resolution_runs.npz', outcomes=np.array(outcomes),
                        setting_day=[s[0] for s in settings], setting_beta=[s[1] for s in settings],
                        setting_seeds=np.full(6, 3), metric_names=METRICS)
    (OUT / 'empirical_results.json').write_text(json.dumps(report, indent=2) + '\n')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--runs',type=int,default=512)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = prepare(Path(os.environ["CONTACT_DATA"]))
    conditional_codes(data, ROOT)
    point_cost(data, ROOT)
    # Individual-level matrices are confined to the temporary run directory.
    fine = data.pop('fine')
    np.savez_compressed(ROOT / 'contacts_5min.npz', **data)
    if args.runs:
        np.savez_compressed(ROOT / 'contacts_20s.npz', weights=fine,
                            bin_day=np.repeat(data['bin_day'], 15),
                            group_members=data['group_members'],
                            group_sizes=data['group_sizes'],
                            node_classes=data['node_classes'])
    data['days'] = np.array(data['days'])
    model=fit(data);scores=score_contacts(data,model)
    training=np.ascontiguousarray(data['weights'][:,data['bin_day']<3],dtype=np.float64)
    report=dict(training_dates=data['days'][:3].tolist(),test_dates=data['days'][3:].tolist(),
                protocol=dict(bin_seconds=300,recovery_mean_seconds=3600,theta=.25,runs=args.runs,
                beta=[.1,.3,.6],seeds=[1,3,10],initialization='First observed test bin, seeds in a balanced class. New groups assigned zero.',
                endpoint='mean_active averages prevalence over the remaining test day'),
                strata=model['strata_report'],acf=model['acf'],fitted_acf=model['fitted_acf'],
                contact_forecast=scores,spreading=[],resolution=[])
    (OUT/'empirical_results.json').write_text(json.dumps(report,indent=2)+'\n')
    if not args.runs:
        return
    runs=[];settings=[]
    for day in (3,4):
        observed=np.ascontiguousarray(data['weights'][:,data['bin_day']==day],dtype=np.float64)
        for beta in (.1,.3,.6):
            for seeds in (1,3,10):
                values=spreading_day(observed,training,model['mean'],model['retention'],
                             data['group_members'],data['group_sizes'],data['node_classes'],beta,seeds,args.runs,day)
                runs.append(values);settings.append((day,beta,seeds));
                for mode,name in enumerate(MODELS):
                    metrics=dict(zip(METRICS,np.mean(values[mode],axis=0).tolist()))
                    distance={metric:float(wasserstein_distance(values[0,:,i],values[mode,:,i])) for i,metric in enumerate(METRICS[:3])}
                    report['spreading'].append(dict(day=day,date=str(data['days'][day]),beta=beta,seeds=seeds,
                                                    model=name,metrics=metrics,wasserstein=distance))
                (OUT/'empirical_results.json').write_text(json.dumps(report,indent=2)+'\n')
                print(day,beta,seeds,'completed',flush=True)
    np.savez_compressed(OUT/'spreading_runs.npz',outcomes=np.array(runs),
                        setting_day=[s[0] for s in settings],setting_beta=[s[1] for s in settings],
                        setting_seeds=[s[2] for s in settings],models=MODELS,metric_names=METRICS)
    run_resolution(report)



if __name__=='__main__':main()

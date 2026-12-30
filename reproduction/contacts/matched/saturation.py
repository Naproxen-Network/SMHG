"""Separate contact duration classes at forecast origin, unchanged forecasts."""
import numpy as np
import pandas as pd
from forecast import load,fit,OUT
from paired import resamples,estimate

def collect(site):
    w,seen,hi,l,t=load(site)
    f,z,models=fit(site,w,seen,hi,l,t,[])
    r=models[z][0]
    ids=np.where((t[1:]>=3)&(t[1:]==t[:-1]))[0]+1 if t is not None else np.arange(864,len(w))
    lengths=(107,107) if site=='school' else (294,)
    x,y=w[ids-1],w[ids]
    occ=f.score(x,y,r,True)
    full=f.score(x,y,r,False)
    delta=occ[0]-full[0]
    out=[]
    for label,match in [('20-280',(x>0)&(x<15)),('300',x==15)]:
        ix=match&seen
        if not ix.any():continue
        counts=ix.sum(1)
        val=(delta*ix).sum(1)
        ci,k=estimate(val,counts,resamples(lengths,12))
        out.append(dict(site=site,prev_sec=label,n=ix.sum(),n_pos=(y[ix]>0).sum(),observed_proportion=(y[ix]>0).mean(),
                        forecast_proportion=full[3][ix].mean(),crps_occ=occ[0][ix].mean(),crps_full=full[0][ix].mean(),
                        delta_s=delta[ix].mean(),lo=ci[0],hi=ci[1],valid=k,fraction_of_total_gain=delta[ix].sum()/delta.sum()))
    return out
if __name__=='__main__':
    df=pd.DataFrame(collect('school'))
    print(df.to_string(index=False))
    df.to_csv(OUT/'saturation.csv',index=False)


def continued_contact(site):
    """Condition on positive duration in both windows for the 5-minute comparison."""
    w, seen, hi, layer, t = load(site)
    f, base, models = fit(site, w, seen, hi, layer, t, [])
    r = models[base][0]
    school = site == 'school'
    ids = np.where((t[1:] >= 3) & (t[1:] == t[:-1]))[0] + 1 if school else np.arange(864, len(w))
    lengths = (107, 107) if school else (294,)
    x, y = w[ids-1], w[ids]
    i, j = np.nonzero((x > 0) & (y > 0) & seen)
    survival = f.surv[j] / f.p[j, None]
    atom = r[j] / (r[j] + (1 - r[j]) * f.p[j])
    copied = x[i, j, None] > np.arange(15)
    target = y[i, j, None] > np.arange(15)
    full = survival + atom[:, None] * (copied - survival)
    gain = 20 * (((target - survival)**2).sum(1) - ((target - full)**2).sum(1))
    counts = np.bincount(i, minlength=len(ids))
    sums = np.bincount(i, weights=gain, minlength=len(ids))
    interval, valid = estimate(sums, counts, resamples(lengths, 12))
    # Compare to the positive training mean using exact frame counts.
    train = w[t < 3] if school else w[:576]
    difference = x[i, j] * (train > 0).sum(0)[j] - train.sum(0)[j]
    change = 20.0 * (y[i, j].astype(float) - x[i, j])
    return dict(site=site, n=len(i), gain_s=gain.mean(), lo_s=interval[0], hi_s=interval[1],
                valid=valid, below_mean_change_s=change[difference < 0].mean(),
                above_mean_change_s=change[difference > 0].mean())


if __name__ == '__main__':
    pd.DataFrame([continued_contact(site) for site in ('school', 'ward')]).to_csv(
        OUT / 'continued_contact.csv', index=False)

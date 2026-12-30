"""Re-estimate fixed-topology onset contrasts directly from saved paired trajectories."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
SOURCE = HERE
NETWORKS = ["Senate", "House", "Synthetic", "BA", "WS", "ER"]
DATASETS = {
    "primary": ("r12b_six_networks.json", "r12b_six_network_runs.csv.gz"),
    **{s: (f"r12b_six_network_{s}.json", f"r12b_six_network_{s}_runs.csv.gz")
       for s in ["cloud", "sensitivity", "fixed_budget"]},
}
DATASETS["new_iid"] = (HERE/"new_iid.json", HERE/"new_iid_runs.csv.gz")
DATASETS["new_fixed"] = (HERE/"new_fixed.json", HERE/"new_fixed_runs.csv.gz")
B = 12000
CUTOFFS = [.01, .02, .03, .05]
RNG_SEED = 20261202
CONTRASTS = [("iid","constant"), ("persistent","constant"), ("frozen","constant"),
             ("persistent","iid"), ("frozen","iid"), ("frozen","persistent"),
             ("frozen","frozen_layer_mean")]


def crossing(curves, grid, cutoff):
    above = curves >= cutoff
    j = above.argmax(axis=-1)
    valid = (j > 0) & above.any(axis=-1)
    l = np.maximum(j-1, 0)
    a = np.take_along_axis(curves, l[...,None], -1)[...,0]
    b = np.take_along_axis(curves, j[...,None], -1)[...,0]
    r = np.full(a.shape, np.nan)
    r[valid] = grid[l[valid]] + (cutoff-a[valid])/(b[valid]-a[valid])*(grid[j[valid]]-grid[l[valid]])
    return r


def trajectory_arrays():
    cohorts, metadata = {}, {}
    for key,(meta,raw) in DATASETS.items():
        d = json.loads((SOURCE/meta).read_text())
        df = pd.read_csv(SOURCE/raw)
        settings = d["settings"]
        ms = settings["modes"]
        pernet = {}
        for n, group in df.groupby("network",sort=False):
            net = d["networks"][n]
            beta = np.array(net["grid"])
            nr = settings["runs"]
            arr = np.full((nr,len(ms),len(beta)), -1, dtype=np.int32)
            assert not group.duplicated(["run","mode","grid_index"]).any()
            arr[group.run,group["mode"].map(dict(zip(ms,range(len(ms))))),group.grid_index] = group.last_50_active_node_steps
            assert arr.min()>=0 and arr.max()<=settings['final_window']*net['nodes']
            dat = arr / (settings["final_window"]*net["nodes"])
            assert np.all(np.diff(dat,axis=-1)>=0)
            assert np.allclose(dat.mean(0),net["mean_prevalence"])
            pernet[n] = (beta,ms,dat)
        cohorts[key] = pernet
        metadata[key] = {"file":Path(raw).name, "sha256":hashlib.sha256((SOURCE/raw).read_bytes()).hexdigest(),
                         "runs":settings["runs"],"steps":settings["steps"],"late_window":settings["final_window"],
                         "law":settings["weight_law"]}
    return cohorts,metadata


def intervals(samples):
    valid = np.isfinite(samples)
    if valid.any():
        lo, hi, flo, fhi = np.quantile(samples[valid], [.025,.975,.025/6,1-.025/6])
    else:
        lo,hi,flo,fhi = [np.nan]*4
    return dict(bootstrap_variance=np.var(samples[valid], ddof=1) if valid.sum() > 1 else np.nan,
                lo=lo,hi=hi,lo_six=flo,hi_six=fhi,valid_draws=int(valid.sum()))


def summarize(cohorts, selected=None):
    rows = []
    for iset,setting in enumerate(["primary","cloud","sensitivity","fixed_budget","pooled_iid","new_iid","pooled_all_iid","new_fixed","pooled_fixed"]):
        if selected is not None and setting not in selected:
            continue
        for inet,n in enumerate(NETWORKS):
            rng = np.random.default_rng(np.random.SeedSequence([RNG_SEED,iset,inet]))
            if setting=="pooled_fixed":
                grid,modes,first=cohorts["fixed_budget"][n]
                other_grid,other_modes,second=cohorts["new_fixed"][n]
                assert np.array_equal(grid,other_grid) and modes==other_modes
                strata=[first,second]
            elif setting in ("pooled_iid","pooled_all_iid"):
                # The two refined independent-edge cohorts use independent seeds,
                # identical topologies and grids, and a common Beta law.
                grid,_,first = cohorts["cloud"][n]
                other_grid,_,second = cohorts["sensitivity"][n]
                assert np.array_equal(grid,other_grid)
                modes = ["constant","iid"]
                strata = [first[:,:2], second[:,:2]]
                if setting=="pooled_all_iid":
                    new_grid,_,fresh=cohorts["new_iid"][n]
                    assert np.array_equal(grid,new_grid)
                    strata.append(fresh)
            else:
                grid,modes,x = cohorts[setting][n]
                strata = [x]
            nr = sum(len(x) for x in strata)
            mean = sum(x.sum(0) for x in strata)/nr
            # Preserve each complete trajectory across modes and across the grid.
            # Stratified resampling preserves the available size of each cohort.
            flat = [x.reshape(len(x),-1) for x in strata]
            draws = np.empty((B,*mean.shape))
            for j in range(0,B,200):
                k = min(200, B-j)
                sums = sum(np.einsum("br,rf->bf", rng.multinomial(len(v),np.full(len(v),1/len(v)),size=k), v, optimize=False) for v in flat)
                assert np.isfinite(sums).all()
                draws[j:j+k] = sums.reshape((k,*mean.shape))/nr
            for cutoff in CUTOFFS:
                estimates = crossing(mean,grid,cutoff)
                boots = crossing(draws,grid,cutoff)
                def record(endpoint, arm, baseline, delta, interval):
                    rows.append(dict(dataset=setting,network=n,cutoff=cutoff,replicates=nr,endpoint=endpoint,
                                     arm=arm,baseline=baseline,estimate=delta,**intervals(interval)))
                for i,m in enumerate(modes):
                    record("onset",m,"",estimates[i],boots[:,i])
                for arm,ref in CONTRASTS:
                    if arm not in modes or ref not in modes: continue
                    i,j=modes.index(arm),modes.index(ref)
                    record("difference",arm,ref,estimates[i]-estimates[j],boots[:,i]-boots[:,j])
    return pd.DataFrame(rows)


def plot(df):
    fig,axes=plt.subplots(1,3,figsize=(8.0,3.15),sharey=True)
    for ax,(arm,dataset,title,color) in zip(axes,[
        ("iid","pooled_all_iid","Independent redraws","#31769b"),
        ("persistent","pooled_fixed","Persistent weights","#26938b"),
        ("frozen","pooled_fixed","Frozen weights","#c26d49")]):
        data=df.query("dataset == @dataset and arm == @arm and baseline == 'constant' and cutoff == 0.02").set_index("network").loc[NETWORKS]
        y = np.arange(len(NETWORKS))
        ax.axvline(0,color="#656d75",lw=.85,ls="--")
        ax.hlines(y,1e3*data.lo_six,1e3*data.hi_six,color="#c3cbd2",linewidth=1.2)
        ax.hlines(y,1e3*data.lo,1e3*data.hi,color=color,linewidth=2.3)
        ax.scatter(1e3*data.estimate,y,s=18,c=color,edgecolors="white",lw=.45,zorder=3)
        repeat="new_iid" if arm=="iid" else "new_fixed"
        extra=df.query("dataset==@repeat and arm==@arm and baseline=='constant' and cutoff==0.02").set_index("network").loc[NETWORKS]
        ax.scatter(1e3*extra.estimate,y-.20,s=14,marker="s",facecolors="white",edgecolors=color,linewidth=.75,zorder=4)
        ax.set_title(title,fontsize=10.5,fontweight="medium")
        ax.set_yticks(y,NETWORKS)
        ax.tick_params(labelsize=8.5,length=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis='y',color="#e9edf0",lw=.45);ax.set_axisbelow(True)
        ax.spines[['top','right']].set_visible(False)
    axes[0].invert_yaxis()
    fig.supxlabel(r"Change in 2% prevalence crossing relative to constant weights ($\times 10^{-3}$)",fontsize=10,y=.10)
    fig.text(.51,.025,"Bars: paired 95% intervals in color, six-substrate adjustment in gray. Open squares: new independent repeats.",ha="center",fontsize=7.7)
    fig.tight_layout(rect=(0,.13,1,1),w_pad=1.8)
    fig.savefig(HERE/'six_substrates.pdf',bbox_inches='tight');fig.savefig(HERE/'six_substrates.png',dpi=230,bbox_inches='tight')
    plt.close(fig)

def plot_memory(df):
    fig, axes = plt.subplots(1, 2, figsize=(7.1,3.05), sharey=True)
    for ax,arm,color in zip(axes,["persistent","frozen"],["#26938b","#c26d49"]):
        q = df.query("dataset=='pooled_fixed' and arm==@arm and baseline=='iid' and cutoff==0.02").set_index("network").loc[NETWORKS]
        rpt = df.query("dataset=='new_fixed' and arm==@arm and baseline=='iid' and cutoff==0.02").set_index("network").loc[NETWORKS]
        y=np.arange(len(NETWORKS))
        ax.axvline(0,color="#656d75",lw=.85,ls="--")
        ax.hlines(y,1e3*q.lo_six,1e3*q.hi_six,color="#c3cbd2",linewidth=1.2)
        ax.hlines(y,1e3*q.lo,1e3*q.hi,color=color,linewidth=2.3)
        ax.scatter(1e3*q.estimate,y,s=22,c=color,edgecolors="white",lw=.45,zorder=3)
        ax.scatter(1e3*rpt.estimate,y-.19,s=14,marker="s",facecolors="white",edgecolors=color,linewidth=.75,zorder=4)
        ax.set_title("Finite memory (retention 0.9)" if arm=="persistent" else "Frozen group strengths",fontsize=10.5)
        ax.set_yticks(y,NETWORKS)
        ax.tick_params(labelsize=8.5,length=2)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y",color="#e9edf0",lw=.45);ax.set_axisbelow(True)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.supxlabel(r"Change in 2% crossing relative to independent permutations ($\times 10^{-3}$)",fontsize=10,y=.11)
    fig.text(.50,.025,"Circles: 1,152 pairs. Open squares: new 768 pairs. Bars: 95% paired intervals (gray: six-substrate adjustment).",ha="center",fontsize=7.1)
    fig.tight_layout(rect=(0,.15,1,1),w_pad=1.8)
    fig.savefig(HERE/"memory_only.pdf",bbox_inches="tight");fig.savefig(HERE/"memory_only.png",dpi=230,bbox_inches="tight")
    plt.close(fig)



if __name__=="__main__":
    cohorts,meta=trajectory_arrays()
    report=summarize(cohorts)
    report.to_csv(HERE/"thresholds_and_contrasts.csv",index=False,float_format="%.9g")
    primary = report.query("cutoff==.02 and dataset in ['pooled_all_iid','pooled_fixed'] and endpoint=='difference' and baseline in ['iid','constant']")
    primary[["dataset","network","arm","baseline","replicates","estimate","lo","hi","lo_six","hi_six","valid_draws"]].to_csv(HERE/"primary_comparisons.csv", index=False, float_format="%.9g")
    plot(report)
    plot_memory(report)
    (HERE/"inputs.json").write_text(json.dumps({"resamples":B,"bootstrap_seed":RNG_SEED,"cutoffs":CUTOFFS,"inputs":meta},indent=2)+"\n")

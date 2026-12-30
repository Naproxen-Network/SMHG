"""Plot weight-family and memory panels directly from numerical outputs."""
from pathlib import Path
import csv
import json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import AsinhNorm, LinearSegmentedColormap
import numpy as np
from scipy.special import hyp1f1

HERE = Path(__file__).resolve().parent
TEAL, BLUE, RUST, INK, LIGHT = '#167d79', '#386ca2', '#ab562e', '#24333b', '#dce4e4'
DEEP = '#05507a'
PHASE_BLUES = ['#f5f5f5', '#d9f0f9', '#b4deef', '#a1cde2', '#7bb1d6',
               '#629fc4', '#4689b7', '#277aad', '#106091', '#074466']
mpl.rcParams.update({'font.size':7.4, 'font.family':'sans-serif', 'font.sans-serif':['Arial', 'DejaVu Sans'],
                     'axes.labelsize':7.5, 'axes.titlesize':8.7, 'axes.linewidth':.65, 'axes.labelcolor':INK,
                     'xtick.color':INK, 'ytick.color':INK, 'text.color':INK, 'axes.edgecolor':INK, 'pdf.fonttype':42,
                     'xtick.major.size':2.8, 'ytick.major.size':2.8, 'legend.fontsize':6.6, 'lines.linewidth':1.4})


def load(path):
    return json.loads(path.read_text())


def style(ax, title, letter, grid_axis):
    ax.set_title(title, loc='left', x=0, pad=8, fontweight='semibold')
    ax.text(-.18, 1.04, letter, transform=ax.transAxes, ha='left', va='bottom', fontsize=10, weight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis=grid_axis, color=LIGHT, lw=.5)
    ax.set_axisbelow(True)


def family_comparison(ax, original, calibrated):
    labels = ['Const.', 'Beta', 'Gamma', 'Logn.', 'Normal']
    calibrated_blue = '#2ea7db'
    original_blue = '#277aad'
    for index, (family, result) in enumerate(calibrated['outcomes'].items()):
        color, marker = (DEEP, 's') if family == 'Constant' else (calibrated_blue, 'o')
        ax.plot(result['ci'], [index, index], color=color, lw=1.1)
        ax.plot(result['threshold'], index, marker, color=color, ms=3.2, mec='white', mew=.35)
        if family != 'Constant':
            original_name = 'TruncNormal' if family == 'Normal' else family
            point = original['per_distribution'][original_name]['thr']['SM']
            ax.plot(point, index, 'D', mfc='white', mec=original_blue, ms=3.0, mew=.65)
    ax.set(xlim=(.127,.155), ylim=(4.5,-.5), xticks=[.13,.14,.15], yticks=range(5),
           yticklabels=labels, xlabel=r'Operational threshold $\hat\beta_c$')
    handles = [Line2D([], [], marker='D', ls='none', ms=2.7, mfc='white', mec=original_blue,
                      label='Nominal mean'),
               Line2D([], [], marker='o', ms=2.7, lw=.9, color=calibrated_blue, label='Matched mean')]
    ax.legend(handles=handles, frameon=False, loc='center', bbox_to_anchor=(.50,-.36),
              ncols=2, columnspacing=.7, handlelength=1.0, handletextpad=.35, fontsize=5.6)


def single_group_map(fig, ax, mean):
    # kappa is uniquely determined by the Beta mean and variance.
    variance = np.linspace(0, mean*(1-mean)/2.4, 110)
    beta = np.linspace(0, .25, 180)
    concentration = (mean * (1 - mean) / variance[1:] - 1)[:, None]
    s = -np.log1p(-beta)
    deficit = np.zeros((len(variance), len(beta)))
    deficit[1:] = 1000 * (hyp1f1(mean * concentration, concentration, -s)
                          - np.exp(-mean*s))
    cmap = LinearSegmentedColormap.from_list('deficit', PHASE_BLUES)
    levels = [0,.1,.25,.5,.75,1,1.5,2,2.5,3,3.25]
    shading = ax.contourf(beta, variance, deficit, levels=levels, cmap=cmap)
    ax.contour(beta, variance, deficit, levels=[.5,1.,2.], colors='white', linewidths=.4)
    ax.set(xlabel=r'Transmission rate $\beta$', xlim=(0,.25),
           xticks=[0,.10,.20], yticks=[0,.04,.08])
    ax.set_yticklabels(['0','.04','.08'])
    # The local color scale is separate from the archived prevalence bar.
    box = ax.get_position()
    key = fig.add_axes([box.x0 + .08*box.width, .075, .84*box.width, .038])
    cbar = fig.colorbar(shading, cax=key, orientation='horizontal', ticks=[0,1,2,3],
                        spacing='proportional')
    cbar.ax.tick_params(labelsize=5.4, length=1.6, width=.4, pad=.5)
    cbar.outline.set_linewidth(.4)
    ax.text(.035,.96,r'$\sigma^2$',transform=ax.transAxes,fontsize=6.5,va='top',ha='left')


def memory_map(fig, ax, phase):
    rows = [r for r in phase['phase'] if r['kappa'] is not None]
    variances = sorted({r['variance'] for r in rows})
    retentions = sorted({r['retention'] for r in rows})
    values = np.full((len(variances), len(retentions)), np.nan)
    for row in rows:
        y = variances.index(row['variance'])
        x = retentions.index(row['retention'])
        values[y, x] = 1000 * row['delta']
    if not np.isfinite(values).all():
        raise ValueError('Every variance--memory cell must have a simulated estimate')

    # Many of the paired shifts fall between -2 and +2 in the displayed units.
    # Keep this region readable while retaining the large negative shifts.
    norm = AsinhNorm(linear_width=3, vmin=-20, vmax=4)
    if values.min() < norm.vmin or values.max() > norm.vmax:
        raise ValueError('The color scale does not span the measured threshold shifts')
    shade = LinearSegmentedColormap.from_list(
        'signed_threshold', ['#062842', '#094468', '#115e89', '#227dad',
                             '#4599c3', '#75b7d9', '#a9d7ec', '#e5f5fc'])
    grid = ax.pcolormesh(np.arange(len(retentions)+1)-.5, np.arange(len(variances)+1)-.5,
                         values, shading='flat', cmap=shade, norm=norm,
                         linewidth=0, rasterized=False)
    ax.set_xticks(np.arange(len(retentions)), ['IID','1/6','1/3','2/3','1','2','3','6','∞'])
    ax.set_yticks(np.arange(len(variances)), [f'{v:.3f}' for v in variances])
    ax.tick_params(axis='y', labelsize=4.8)
    ax.set_xlabel(r'Weight memory $\gamma\tau_w$')
    # Keep the local scale with this panel, above the original three rows.
    box = ax.get_position()
    key = fig.add_axes([box.x0+.06*box.width, .075, .88*box.width, .038])
    ticks = [-20, -8, -3, 0, 2, 4]
    cbar = fig.colorbar(grid, cax=key, orientation='horizontal')
    cbar.set_ticks(ticks, labels=[str(t).replace('-', '−') for t in ticks])
    cbar.minorticks_off()
    cbar.solids.set_rasterized(False)
    cbar.solids.set_edgecolor('face')
    key.axvline(0, color=DEEP, lw=.7)
    cbar.ax.tick_params(labelsize=5.4, length=1.6, width=.4, pad=.5)
    cbar.outline.set_linewidth(.4)


def draw_family_diagnostic(original, calibrated):
    fig,(left,right)=plt.subplots(1,2,figsize=(6.55,2.52))
    fig.subplots_adjust(left=.105,right=.98,bottom=.22,top=.88,wspace=.36)
    style(left, 'Exact-mean repeat', 'a)', 'y')
    colors=[INK,TEAL,RUST,BLUE,'#a37d24']
    styles=['--','-','-.',':','-']
    markers=['','o','^','D','s']
    for (name,row),col,ls,marker in zip(calibrated['outcomes'].items(),colors,styles,markers):
        left.plot(calibrated['grid'],row['mean'],color=col,ls=ls,marker=marker,markevery=2,ms=2.9,lw=1,label=name)
    left.axhline(.02,ls=':',lw=.8,color=INK)
    left.set(xlabel=r'Transmission parameter $\beta$',ylabel='Mean late prevalence',xlim=(.10,.22))
    left.legend(loc='upper left',ncols=2,frameon=False,columnspacing=.55,handlelength=1.4)
    style(right, 'Original nominal-mean scan', 'b)', 'y')
    for (name,pd), col, marker in zip(original['phase_diagrams'].items(),colors[1:],markers[1:]):
        levels=[]
        for curve in pd['rho']:
            inds=np.flatnonzero(np.asarray(curve)>.05)
            if not len(inds) or inds[0]==0:
                levels.append(np.nan)
                continue
            j=inds[0]
            levels.append(np.interp(.05,curve[j-1:j+1],pd['beta_grid'][j-1:j+1]))
        right.plot(pd['mu_grid'],levels,color=col,marker=marker,ms=3,lw=1)
    right.set(xlabel=r'Nominal weight mean $\mu_w$',ylabel=r'$\beta$ at 5% late prevalence')
    fig.savefig(HERE/'S11.pdf')
    plt.close(fig)


def table(path):
    with (HERE / path).open() as stream:
        return list(csv.DictReader(stream))


def interval(ax, x, estimate, lo, hi, color, marker, filled=True):
    ax.vlines(x, lo, hi, lw=.72, colors=color, zorder=2)
    ax.plot([x, x], [lo, hi], ls='none', marker='_', color=color,
            ms=3.3, mew=.65, zorder=2)
    ax.plot(x, estimate, marker, ms=3.5, mec=color, mew=.75,
            mfc=color if filled else 'white', zorder=3)


def susceptibility_cloud(ax):
    directory = HERE / 'transition/fig7_fixed/fine'
    curves = []
    for path in sorted(directory.glob('run_*.csv')):
        data = np.genfromtxt(path, names=True, delimiter=',')
        beta = np.unique(data['beta'])
        counts = data['mean_count'].reshape(4, len(beta), 2).mean(axis=2)
        seconds = data['mean_squared_count'].reshape(4, len(beta), 2).mean(axis=2)
        curves.append((seconds - counts**2) / counts)
    count = len(curves)
    draws = np.random.default_rng(786130).integers(count, size=(5000, count))
    multiplicities = np.array([np.bincount(d, minlength=count) for d in draws])
    peaks = beta[np.einsum('br,rmg->bmg', multiplicities, curves, optimize=False).argmax(axis=-1)]
    observed_peaks = beta[np.mean(curves, axis=0).argmax(axis=-1)]
    summary = json.loads((directory/'summary.json').read_text())['full_window']
    for i, mode in enumerate(('iid', 'persistent', 'frozen'), start=1):
        result = summary['contrasts'][mode+'-constant']
        samples = np.round(1000*(peaks[:, i]-peaks[:, 0]), 7)
        levels, frequency = np.unique(samples, return_counts=True)
        # Discrete histogram on the original rate grid, no density smoothing.
        half_width = .32*frequency/frequency.max()
        ax.hlines(levels, i-half_width, i+half_width, lw=1.0, color='#a8d7e9')
        shift = 1000*(observed_peaks[i]-observed_peaks[0])
        ci = 1000*np.asarray(result['ci95'])
        np.testing.assert_allclose([shift, *np.quantile(samples,[.025,.975])],
                                   [1000*result['shift'], *ci], atol=1e-5)
        interval(ax, i, shift, *ci, DEEP, 'D')
    ax.set(xlim=(.45,3.55), ylim=(-30,10), yticks=[-30,-20,-10,0,10],
           xticks=[1,2,3],xticklabels=['IID','Memory','Frozen'])


def population_check(ax):
    summary = json.loads((HERE/'transition/fig7_multisize/summary.json').read_text())
    for x,n in enumerate(('200','400')):
        results = summary[n]['full_window']['contrasts']
        for key,dx,color,marker,filled in [('persistent-iid',-.12,TEAL,'o',False),
                                           ('frozen-iid',.12,DEEP,'D',True)]:
            entry = results[key]
            interval(ax, x+dx, 1000*entry['shift'], *(1000*np.array(entry['ci95'])),
                     color, marker, filled)
    ax.set(xlim=(-.48,1.48), ylim=(-27,5), yticks=[-25,-15,-5,0],
           xticks=[0,1],xticklabels=['200','400'], xlabel='System size $N$')


def theory_check(ax):
    rows = [r for r in table('checks/grid_repeat.csv') if float(r['kappa'])==1.4]
    # Equal spacing denotes the ordered grid cells, including the frozen endpoint.
    xs = np.arange(len(rows))
    ax.plot(xs, [1e3*float(r['single_group_shift']) for r in rows], '--',
            color=RUST, lw=.95)
    ids = [j for j,r in enumerate(rows) if r['one_source_shift_original_anchor']]
    ax.plot(ids, [1e3*float(rows[j]['one_source_shift_original_anchor']) for j in ids],
            '-.', color=TEAL, lw=.95)
    ax.plot(xs, [1e3*float(r['repeat_shift']) for r in rows], '-o',
            color=BLUE, mfc=DEEP, ms=2.35, lw=.8, mew=0)
    ax.set(xlim=(-.35,8.35), ylim=(-58,21), yticks=[-50,-25,0],
           xticks=[0,2,4,6,8],xticklabels=['IID','1/3','1','3','∞'],
           xlabel=r'Weight memory $\gamma\tau_w$')


dist_names = ['Beta', 'Gamma', 'Lognormal', 'TruncNormal']
dist_labels = {
    'Beta':       r'Beta ($\alpha+\beta=7$)',
    'Gamma':      r'Gamma ($k=2$)',
    'Lognormal':  r'Lognormal ($s=0.6$)',
    'TruncNormal': r'Trunc. Normal ($\sigma=0.15$)',
}

# Colour palette consistent with main paper
C_PW = '#b1532a'   # rust
C_SL = '#d6a050'   # amber
C_ML = '#3870b8'   # blue
C_SM = '#075483'   # teal


# ------------------------------------------------------------------
# Helper: draw analytic PDFs at mu_w = 2/7 for visualisation
# ------------------------------------------------------------------
def pdfs(name, mu_w, x):
    if name == 'Beta':
        kappa = 7.0
        a = mu_w * kappa
        b = (1.0 - mu_w) * kappa
        from scipy.stats import beta as Beta
        return Beta.pdf(x, a, b)
    if name == 'Gamma':
        from scipy.stats import gamma as Gamma
        k = 2.0; theta = mu_w / k
        return Gamma.pdf(x, k, scale=theta)
    if name == 'Lognormal':
        from scipy.stats import lognorm
        s = 0.6
        mu_LN = np.log(max(mu_w, 1e-6)) - 0.5 * s * s
        return lognorm.pdf(x, s, scale=np.exp(mu_LN))
    if name == 'TruncNormal':
        from scipy.stats import truncnorm
        sigma = 0.15
        a = (0 - mu_w) / sigma
        b = (1 - mu_w) / sigma
        return truncnorm.pdf(x, a, b, loc=mu_w, scale=sigma)
    raise ValueError(name)


# ------------------------------------------------------------------

def family_profiles(data):
    mu_ref = data['mu_ref']
    fig, axlist = plt.subplots(1,4,figsize=(9.8,2.4),layout="constrained")
    for i,(name,ax) in enumerate(zip(dist_names,axlist)):
        x=np.linspace(0,1,500)
        y=pdfs(name,mu_ref,x)
        ax.fill_between(x,y,color=C_SM,alpha=.2)
        ax.plot(x,y,color=C_SM,lw=1.25)
        ax.axvline(mu_ref,ls="--",color=C_PW,lw=.95)
        ax.set(xlabel="Weight",xlim=(0,1),ylim=(0,None))
        ax.set_title(f"{'abcd'[i]})  {dist_labels[name]}",loc="left")
    axlist[0].set_ylabel("Reference density")
    fig.savefig(HERE/"S10.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(10,5),layout="constrained")
    for i,name in enumerate(dist_names):
        ax=axes[0,i]
        dist=data['per_distribution'][name]
        x=dist['betas']
        for key,color,label in [('pw',C_PW,'Pairwise'),('sl',C_SL,'Single layer'),('ml',C_ML,'Multilayer'),('sm',C_SM,'SMHG')]:
            ax.plot(x,dist['prev_'+key],'.-',color=color,lw=1,markersize=3,label=label)
        ax.fill_between(x,dist['prev_sm_lo'],dist['prev_sm_hi'],color=C_SM,alpha=.18)
        for key,color in [('SM',C_SM),('ML',C_ML)]:
            ax.axvline(dist['thr'][key],ls=':',color=color,lw=.9)
        ax.set_title(f"{'ijkl'[i]})  {dist_labels[name]}",loc="left")
        ax.set(ylim=(-.02,1),xlim=(0,.5),xlabel=r'Transmission rate $\beta$')
        ax=axes[1,i]
        d=data['phase_diagrams'][name]
        x,y=d['beta_grid'],d['mu_grid']
        image=ax.contourf(x,y,d['rho'],np.linspace(0,1,11),cmap='Blues')
        ax.contour(x,y,d['rho'],levels=[.05],linestyles='--',colors=[C_PW],linewidths=1.4)
        ax.axhline(mu_ref,color='black',ls=':',lw=.85)
        ax.set_title(f"{'mnop'[i]})  {dist_labels[name]}",loc='left')
        ax.set_xlabel(r'Transmission rate $\beta$')
    axes[0,0].set_ylabel('Mean late prevalence')
    axes[0,0].legend(loc='lower right',fontsize=6.4)
    axes[1,0].set_ylabel('Nominal weight mean')
    fig.colorbar(image,ax=axes[1,:],location='bottom',shrink=.7,aspect=46,label='Mean late prevalence')
    fig.savefig(HERE/'Fig7_i-p.pdf')
    plt.close(fig)


def main():
    nominal=load(HERE/'si_distribution_data.json')
    calibrated=load(HERE/'calibrated_families.json')
    family_profiles(nominal)
    draw_family_diagnostic(nominal,calibrated)
    fig,axes=plt.subplots(1,3,figsize=(8.6,2.5))
    fig.subplots_adjust(left=.076,right=.99,top=.845,bottom=.315,wspace=.41)
    family_comparison(axes[0],nominal,calibrated)
    single_group_map(fig,axes[1],calibrated['mean'])
    memory_map(fig,axes[2],load(HERE/'dense_phase.json'))
    axes[2].set_ylabel('Weight variance')
    for ax,label in zip(axes,['a)  Weight families','b)  Activation deficit','c)  Onset shift']):
        ax.set_title(label,loc='left',weight='bold')
    fig.savefig(HERE/'Fig7_a-c.pdf',bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(8.6,2.45),layout='constrained')
    susceptibility_cloud(axes[0])
    population_check(axes[1])
    theory_check(axes[2])
    axes[1].plot([],[],'o',mfc='white',mec=TEAL,ms=4,label='Persistent')
    axes[1].plot([],[],'D',color=DEEP,ms=4,label='Frozen')
    axes[1].legend(frameon=False,loc='upper center',ncols=2,columnspacing=.65,handletextpad=.2)
    axes[2].legend(['Isolated group','One-source growth','Simulation'],frameon=False,loc='lower left')
    for ax,label in zip(axes,['e)  Fixed graph','f)  Graph ensembles','g)  High variance']):
        ax.axhline(0,ls=':',color='gray',lw=.7,zorder=0)
        ax.set_title(label,loc='left',weight='bold')
    axes[0].set_ylabel(r'Peak shift vs. constant ($10^{-3}$)')
    axes[1].set_ylabel(r'Peak shift vs. IID ($10^{-3}$)')
    axes[2].set_ylabel(r'Onset shift vs. constant ($10^{-3}$)')
    fig.savefig(HERE/'Fig7_e-g.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()

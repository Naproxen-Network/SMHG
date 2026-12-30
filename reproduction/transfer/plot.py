"""Recompute paired topology intervals, machine-readable tables, and SI figure."""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.patches import Rectangle
from scipy.stats import gaussian_kde
import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "results"
FIG.mkdir(exist_ok=True)
TARGET = .02
B = 6000
MODES = ['One partner', 'Two partners']
# Main Fig. 7 phase scale and main Figs. 7–8 categorical inks.
PHASE_BLUES = ('#f5f5f5', '#d9f0f9', '#b4deef', '#a1cde2', '#7bb1d6',
               '#629fc4', '#4689b7', '#277aad', '#106091', '#074466')
COLORS = ('#05507a', '#036855', '#ba4c25')
MARKERS = ('s', 'o')
INK = '#24333b'
GRAY = '#89999e'
GROUP_COLORS = tuple(zip(COLORS[:2], MARKERS))
LINE_STYLES = ('-', (0, (3.4, 1.7)))
REFERENCE_STYLE = (0, (4, 2, 1, 2))


def resample_weights(n):
    selections = np.random.default_rng(425710).integers(n, size=(B, n))
    counts = np.array([np.bincount(row, minlength=n) for row in selections])
    return np.vstack((np.ones(n), counts)) / n


def crossings(beta, curves):
    # All curves use the same grid. Restrict to its simulated, finite entries.
    finite = np.isfinite(curves[0])
    values = curves[:, finite]
    assert np.isfinite(values).all()
    assert np.all(values[:, 0] < TARGET) and np.all(values[:, -1] >= TARGET)
    assert np.all(np.diff(values, axis=1) >= -1e-7)
    x = beta[finite]
    hi = (values >= TARGET).argmax(axis=1)
    rows = np.arange(len(values))
    low_y = values[rows, hi - 1]
    high_y = values[rows, hi]
    return x[hi-1] + (TARGET-low_y) / (high_y-low_y) * (x[hi]-x[hi-1])


def summarize(data):
    raw = data['late_activity']
    graphs = raw.mean(axis=1, dtype=np.float64)
    shape = graphs.shape
    samples = np.einsum('bg,gi->bi', resample_weights(len(graphs)),
                        graphs.reshape(len(graphs), -1), optimize=False)
    curves = samples.reshape(-1, *shape[1:])
    cuts = np.empty(curves.shape[:-1])
    for idx in np.ndindex(curves.shape[1:-1]):
        key = (slice(None),) + idx
        cuts[key] = crossings(data['beta'], curves[key])
    return curves, cuts


def estimate(samples):
    return (samples[0], *np.quantile(samples[1:], [.025, .975], axis=0))


def write_rows(path, rows):
    with path.open('w', newline='') as handle:
        w = csv.writer(handle)
        w.writerow(['transfer', 'quantity', 'beta_estimate', 'pointwise_lo', 'pointwise_hi'])
        for q, name, samples in rows:
            w.writerow([q, name, *estimate(samples)])


def plot_scan(ax, beta, transfer, curves, cuts):
    # Each strip covers one sampled q and only its simulated beta bracket.
    # Gaps between strips deliberately leave unmeasured combinations blank.
    cmap = LinearSegmentedColormap.from_list('group activity', PHASE_BLUES)
    norm = PowerNorm(.6, 0, 55)
    half_width = min(np.diff(transfer)) * .43
    half_step = min(np.diff(beta)) / 2
    two_partner = curves[0, 2::2]
    for q, column in zip(transfer, two_partner):
        valid = np.flatnonzero(np.isfinite(column))
        for index in valid:
            ax.add_patch(Rectangle((q - half_width, beta[index] - half_step),
                                   2 * half_width, 2 * half_step,
                                   color=cmap(norm(100 * column[index])), linewidth=0))
        edges = beta[valid[[0,-1]]] + [-half_step, half_step]
        ax.add_patch(Rectangle((q-half_width,edges[0]),2*half_width,edges[1]-edges[0],
                               fill=False, edgecolor=GRAY, linewidth=.33))
    for k, (color, marker) in enumerate(GROUP_COLORS):
        point, lo, hi = estimate(cuts[:, 1+k::2])
        ax.plot(transfer, point, color='white', lw=2.75, zorder=2)
        ax.errorbar(transfer, point, yerr=[point-lo, hi-point], marker=marker,
                    color=color, ls=LINE_STYLES[k], lw=1.25, ms=4.1, capsize=2.2, elinewidth=.8,
                    markerfacecolor='white' if k == 0 else color, markeredgewidth=.65, zorder=3)
    shared, lo, hi = estimate(cuts[:, 0])
    ax.axhspan(lo, hi, color=COLORS[2], alpha=.13, lw=0, zorder=1)
    reference = ax.axhline(shared, color=COLORS[2], ls=REFERENCE_STYLE, lw=1.05, zorder=2)
    reference.set_path_effects([path_effects.withStroke(linewidth=2.0, foreground='white')])
    ax.set(xlim=(-.023, .385), ylim=(0, .202), xticks=[0,.09,.18,.27,.36],
           yticks=[0,.05,.10,.15,.20], xlabel=r'Transfer probability $q$',
           ylabel=r'Group transmission $\beta$')
    key = ax.inset_axes([.555,.83,.4,.055])
    bar = ax.figure.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap), cax=key,
                             orientation='horizontal', ticks=[0,5,20,50])
    bar.solids.set_rasterized(False)
    bar.outline.set_linewidth(.35)
    key.tick_params(length=1.5, width=.4, pad=1, labelsize=6.0)
    ax.text(.755,.934,'Two-partner activity (%)',ha='center',transform=ax.transAxes,fontsize=7.05)


def plot_slice(ax, scan, curves, cuts):
    at = np.flatnonzero(np.isclose(scan['transfer'], .18)).item()
    beta = scan['beta']
    graph_means = scan['late_activity'].mean(axis=1, dtype=np.float64)
    zoom = ax.inset_axes([.085,.592,.447,.385])
    zoom.set(xlim=(.073,.095), ylim=(-.12,4.7), xticks=[.075,.090], yticks=[2,4])
    zoom.tick_params(labelsize=6.5, length=2.0, width=.55, pad=1.5)
    for spine in zoom.spines.values():
        spine.set_color(GRAY)
        spine.set_linewidth(.5)
    for k, (color, marker) in enumerate(GROUP_COLORS):
        mode = 1 + 2*at + k
        # Each pale line averages paired trajectories on one topology. The
        # magnified inset isolates the ensemble crossing on its original scale.
        ax.plot(beta, 100 * graph_means[:,mode].T, lw=.42, alpha=.24, color=color)
        point, lo, hi = estimate(100 * curves[:,mode])
        for target in (ax, zoom):
            target.fill_between(beta, lo, hi, color=color, alpha=.16, lw=0)
            target.plot(beta, point, ls=LINE_STYLES[k], color=color, lw=1.45)
            target.scatter(cuts[0,mode], 100*TARGET, marker=marker, s=22,
                           facecolors='white' if k == 0 else color, edgecolors=color,
                           linewidths=.7,zorder=4)
    for target in (ax,zoom):
        target.axhline(100*TARGET, ls=(0, (1.5,2)), lw=.58, color=INK,zorder=1)
    ax.indicate_inset_zoom(zoom,edgecolor=GRAY,lw=.48,alpha=.62,zorder=1.2)
    ax.set(xlim=(.049,.126),ylim=(-1.1,43),xticks=[.05,.075,.10,.125],
           yticks=[0,10,20,30,40],xlabel=r'Group transmission $\beta$',ylabel='Late activity (%)')


def plot_memory(ax, data, memory_cuts):
    # Individual crossings use 128 trajectories on each topology. The ensemble
    # crossing and each bootstrap estimate instead interpolate the pooled curve.
    per_graph = data['late_activity'].mean(axis=1, dtype=np.float64)
    graph_cuts = np.empty(per_graph.shape[:-1])
    for k, (color, marker) in enumerate(GROUP_COLORS):
        for policy in range(2):
            graph_cuts[:,k,policy] = crossings(data['beta'], per_graph[:,k,policy])
        pos = np.array([0.,1.]) + 2.55*k
        jitter = np.linspace(-.115,.115,len(per_graph))
        for index, off in enumerate(jitter):
            ax.plot(pos+off, graph_cuts[index,k], color=color, marker=marker, ms=2.65,
                    lw=.55, alpha=.34, markeredgewidth=0)
        point, lo, hi = estimate(memory_cuts[:,k])
        ax.errorbar(pos, point, yerr=[point-lo,hi-point], color=color, ls=LINE_STYLES[k], lw=1.5, marker=marker,
                    ms=5.0, elinewidth=1.05, capsize=3, markeredgewidth=.8,
                    markerfacecolor='white' if k==0 else color, markeredgecolor=color, zorder=4)
        ax.text(pos.mean(),-.212,MODES[k],transform=ax.get_xaxis_transform(),ha='center',
                va='center',color=color,fontsize=7.4)
    ax.set(xlim=(-.3,3.85), ylim=(.068,.103), xticks=[0,1,2.55,3.55],
           xticklabels=['Redrawn','Persistent','Redrawn','Persistent'],
           yticks=[.07,.08,.09,.10], ylabel=r'Onset $\hat\beta_{2\%}$')
    return graph_cuts


def plot_contrasts(ax, memory_cuts, graph_cuts):
    bootstrap = 1000 * (memory_cuts[:,:,1] - memory_cuts[:,:,0])
    topology = 1000 * (graph_cuts[:,:,1] - graph_cuts[:,:,0])
    bootstrap = np.column_stack((bootstrap,bootstrap[:,1]-bootstrap[:,0]))
    topology = np.column_stack((topology,topology[:,1]-topology[:,0]))
    ax.axvline(0, color=INK, lw=.7, ls=(0,(2,2)))
    # Kernel outlines summarize paired resampling uncertainty. The separate
    # dots below them are the individual observed topology contrasts.
    rng = np.random.default_rng(44198)
    for j, (color, marker) in enumerate((*GROUP_COLORS, (INK,'D'))):
        y = 2 - j
        sample = bootstrap[1:,j]
        x = np.linspace(sample.min(),sample.max(),220)
        dens = gaussian_kde(sample)(x)
        y_top = y + .045 + .31*dens/dens.max()
        ax.fill_between(x, y+.045, y_top, color=color, alpha=.34, linewidth=0)
        ax.plot(x,y_top,color=color,lw=.6)
        offsets = rng.permutation(np.linspace(-.24,-.085,len(topology)))
        ax.scatter(topology[:,j],y+offsets,s=10,marker=marker,color=color,alpha=.55,
                   edgecolors='white',linewidths=.25,zorder=2)
        point, lo, hi = estimate(bootstrap[:,j])
        ax.plot([lo,hi],[y,y],marker='|',markersize=4.3,lw=1.45,color=INK)
        ax.plot(point,y,marker=marker,color=color,ms=4.8,markeredgewidth=.8,
                markerfacecolor='white' if j==0 else color,markeredgecolor=color)
        label = f'{point:+.2f}'
        if j == 2:
            label += f' [{lo:+.2f}, {hi:+.2f}]'
        ax.text(.99,y+.27,label.replace('-', '−'),ha='right',va='bottom',
                transform=ax.get_yaxis_transform(),fontsize=6.55,color=INK)
    ax.set(yticks=[2,1,0],yticklabels=['One partner','Two partners','Interaction'],
           ylim=(-.43,2.67), xlim=(-9,4.7), xticks=[-8,-6,-4,-2,0,2,4],
           xlabel=r'Onset shift $\Delta\hat\beta_{2\%}$ ($10^{-3}$)')
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y',length=0,pad=2)


def figure(scan, curves, cuts, memory, memory_cuts, output):

    plt.rcParams.update({'font.size':7.2,'axes.labelsize':7.7,'axes.linewidth':.57,
                         'mathtext.fontset':'dejavusans','pdf.fonttype':42,
                         'axes.labelcolor':INK,'text.color':INK,'xtick.color':INK,'ytick.color':INK})
    fig = plt.figure(figsize=(7.05,4.38))
    a = fig.add_axes([.078,.605,.398,.339]); b = fig.add_axes([.589,.605,.394,.339])
    c = fig.add_axes([.078,.143,.398,.313]); d = fig.add_axes([.589,.143,.394,.313])
    for ax in (a,b,c,d):
        ax.spines[['top','right']].set_visible(False)
        for spine in ('bottom','left'):
            ax.spines[spine].set_color(GRAY)
        ax.tick_params(labelsize=7,pad=2.6,length=2.7,width=.55)
    plot_scan(a,scan['beta'],scan['transfer'],curves,cuts)
    plot_slice(b,scan,curves,cuts)
    graph_cuts = plot_memory(c,memory,memory_cuts)
    plot_contrasts(d,memory_cuts,graph_cuts)
    handles = [Line2D([],[],color=color,marker=marker,ms=4.1,lw=1.2,ls=LINE_STYLES[k],
                      markerfacecolor='white' if k==0 else color,label=MODES[k])
               for k,(color,marker) in enumerate(GROUP_COLORS)]
    handles.append(Line2D([],[],color=COLORS[2],ls=REFERENCE_STYLE,lw=1,label='Shared state'))
    fig.legend(handles=handles,ncol=3,loc='lower center',bbox_to_anchor=(.53,.001),
               fontsize=7.4,frameon=False,handlelength=1.8,columnspacing=1.5)
    for ax,letter in zip((a,b,c,d),"abcd"):
        ax.text(-.12,1.06,letter+")",transform=ax.transAxes,weight="bold")
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=FIG / 'r123_connector_onset.pdf')
    parser.add_argument('--figure-only', action='store_true', help='Keep the archived CSV summaries.')
    args = parser.parse_args()
    main = np.load(HERE / 'onset_runs.npz')
    curves, cuts = summarize(main)
    assert np.array_equal(curves[:,1], curves[:,2], equal_nan=True)
    rows = [('', 'shared', cuts[:,0])]
    for a, q in enumerate(main['transfer']):
        one = cuts[:, 1+a*2]
        two = cuts[:, 2+a*2]
        rows.extend([(q, 'one_partner', one), (q, 'two_partners', two),
                     (q, 'two_minus_one', two-one)])
    if not args.figure_only:
        write_rows(HERE / 'onsets.csv', rows)
    data = np.load(HERE / 'connector_memory_runs.npz')
    _, memory_cuts = summarize(data)
    q = data['transfer'].item()
    rows = []
    for k, label in enumerate(('one','two')):
        for i, policy in enumerate(('redrawn','persistent')):
            rows.append((q, label+'_'+policy, memory_cuts[:,k,i]))
        rows.append((q, label+'_persistent_minus_redrawn', np.diff(memory_cuts[:,k], axis=1)[:,0]))
    for i, policy in enumerate(('redrawn','persistent')):
        rows.append((q, policy+'_two_minus_one', memory_cuts[:,1,i]-memory_cuts[:,0,i]))
    interaction = (memory_cuts[:,1,1]-memory_cuts[:,1,0]) - (memory_cuts[:,0,1]-memory_cuts[:,0,0])
    rows.append((q, 'difference_of_memory_effects_two_minus_one', interaction))
    if not args.figure_only:
        write_rows(HERE / 'memory_contrasts.csv', rows)
    figure(main, curves, cuts, data, memory_cuts, args.output)
    fig, ax = plt.subplots(figsize=(3.6,2.2))
    plot_scan(ax, main['beta'], main['transfer'], curves, cuts)
    fig.savefig(args.output.with_name('fig7h.pdf'),bbox_inches="tight")
    plt.close(fig)

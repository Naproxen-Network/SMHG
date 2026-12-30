"""Show measured ward routes, fluctuations in routed activity, and held-out CRPS."""
import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

from connectors import PERMUTATION_SEEDS, activity_strata, one_to_one, permute_identities
from mechanism import HORIZON, normalization, variance_factor

HERE = Path(os.environ["CONTACT_RUN"]) / "ward"
# A muted blue from Fig. 7B separates the relabelings from the observed graph.
OBSERVED, MATCHED, PERMUTED, ROLE = '#05507a', '#ba4c25', '#629fc4', '#036855'
INK, RULE = '#24333b', '#d5dde0'
ROLE_ORDER = ('NUR', 'MED', 'PAT', 'ADM')
OBS_CMAP = LinearSegmentedColormap.from_list('observed_seconds', [
    '#b4deef', '#a1cde2', '#7bb1d6', '#629fc4', '#4689b7', '#277aad', '#106091', '#074466'])
MATCH_CMAP = LinearSegmentedColormap.from_list('matched_seconds', ['#f0d0a4', MATCHED, '#944025'])
# Matplotlib maps zero to swatch 128 of its 256-color lookup table.
SCORE_CMAP = LinearSegmentedColormap.from_list('score_difference', [
    (0,'#074466'), (.2,'#106091'), (.35,'#277aad'), (.45,'#4689b7'),
    (128/255,'#629fc4'), (.6,'#7bb1d6'), (.8,'#b4deef'), (1,'#d9f0f9')])


def plot_matrix(ax, C, matched, roles, ids):
    degrees = np.count_nonzero(C, axis=1)
    order = np.concatenate([sorted(np.flatnonzero(roles == role), key=lambda n: (-degrees[n], ids[n]))
                            for role in ROLE_ORDER])
    ends = np.r_[0, np.cumsum([(roles == role).sum() for role in ROLE_ORDER])]
    for lo, hi in zip(ends, ends[1:]):
        ax.add_patch(Rectangle((lo, lo), hi-lo, hi-lo, facecolor='#ebefee', lw=0))
    positive = C[C > 0]
    norm = LogNorm(positive.min(), positive.max())
    for matrix, triangle, cmap in ((C, np.triu, OBS_CMAP), (matched, np.tril, MATCH_CMAP)):
        half = triangle(matrix[np.ix_(order, order)])
        row, col = np.nonzero(half)
        cells = [Rectangle((j+.035, i+.035), .93, .93) for i,j in zip(row,col)]
        ax.add_collection(PatchCollection(cells, facecolor=cmap(norm(half[row, col])), linewidth=0))
    for cut in ends[1:-1]:
        ax.axhline(cut, color=RULE, lw=.44)
        ax.axvline(cut, color=RULE, lw=.44)
    center = (ends[:-1] + ends[1:]) / 2
    ax.set(xlim=(0,len(order)), ylim=(len(order),0), aspect='equal')
    ax.set_xticks(center, ROLE_ORDER)
    ax.set_yticks(center, ROLE_ORDER)
    ax.tick_params(length=0, labelsize=6.8, pad=2.3)
    for spine in ax.spines.values():
        spine.set_color('#acbaba')
        spine.set_linewidth(.5)
    return norm


def contact_scale(ax, norm):
    edges = np.geomspace(norm.vmin, norm.vmax, 80)
    for y,cmap in ((1,OBS_CMAP), (0,MATCH_CMAP)):
        ax.pcolormesh(edges, [y,y+1], np.sqrt(edges[1:]*edges[:-1])[None,:], norm=norm, cmap=cmap,
                      edgecolors='face', linewidth=.4, antialiased=False)
    ax.set(xscale='log', xlim=(edges[0],edges[-1]), ylim=(0,2))
    ax.set_yticks([.5,1.5], ['1:1','Obs.'])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([20,200,2000], ['20','200','2,000 s'])
    ax.tick_params(length=1.3, pad=1.4, labelsize=6.1)
    ax.tick_params(axis='y', length=0, pad=2.5, labelsize=5.8)
    for spine in ax.spines.values():
        spine.set_visible(False)


def plot_degrees(ax, C, matched, roles):
    observed = np.count_nonzero(C, axis=1)
    retained = np.count_nonzero(matched, axis=1)
    for i, role in enumerate(ROLE_ORDER):
        mask = roles == role
        # Horizontal displacement is fixed by anonymous ID order, with identical
        # offsets at both ends of each individual's observed-to-matched segment.
        offsets = np.linspace(-.115,.115,mask.sum())
        before = np.column_stack([i-.20+offsets, observed[mask]])
        after = np.column_stack([i+.20+offsets, retained[mask]])
        ax.add_collection(LineCollection(np.stack((before,after),axis=1), colors='#829593', lw=.46, alpha=.55))
        for points,color,mark in ((before,OBSERVED,'o'), (after,MATCHED,'^')):
            ax.scatter(*points.T, s=7.4, marker=mark, c=color, ec='white', lw=.25, zorder=3)
    ax.set(xlim=(-.48,3.48), ylim=(-2.5,58), yticks=[0,15,30,45], ylabel='Cross-role partners')
    ax.set_xticks(range(4), [f'{role}\n({np.sum(roles==role)})' for role in ROLE_ORDER])
    ax.tick_params(axis='x', length=0)


def plot_memory(ax, mechanism, mc):
    iid = mechanism.query("regime == 'iid'")
    fitted_r = mechanism.query("regime == 'persistent'").r.unique().item()
    r = np.linspace(0,1,201)
    scale = variance_factor(r) / HORIZON / 1000
    permutations = iid[iid.connector == 'permuted'].mean_node_variance_s2.to_numpy()
    assert len(permutations) == 32
    ensemble = permutations[:,None]*scale
    ax.fill_between(r, ensemble.min(axis=0), ensemble.max(axis=0), color=PERMUTED, alpha=.16, lw=0)
    ax.plot(r, ensemble.mean(axis=0), '--', lw=.95, color=PERMUTED, zorder=3)
    ax.axvline(fitted_r, dashes=(1.7,2.1), color='#889999', lw=.7, zorder=1)
    for name,color,mark in [('observed',OBSERVED,'o'), ('matched',MATCHED,'^')]:
        base = iid.loc[iid.connector == name, 'mean_node_variance_s2'].item()
        ax.plot(r, base*scale, color=color, lw=1.4)
        for regime, retention in [('iid',0.), ('persistent',fitted_r), ('frozen',1.)]:
            row = mc[(mc.connector==name) & (mc.regime==regime)].iloc[0]
            np.testing.assert_allclose(base*variance_factor(retention)/HORIZON, row.exact_mean_node_variance_s2)
            # A point and its Monte Carlo standard error are much closer than the
            # line width on this log axis. Plot the uncertainty without magnifying it.
            ax.errorbar(retention, row.simulated_mean_node_variance_s2/1000,
                        yerr=row.monte_carlo_se_s2/1000, fmt=mark, ms=3.8, capsize=1.7, lw=.75,
                        color=color, markerfacecolor='white', mew=.72, zorder=4)
    ax.set_yscale('log')
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks([.2,.5,1,2,5], ['0.2','0.5','1','2','5'])
    ax.set_xticks([0,fitted_r,1], ['0',f'{fitted_r:.2f}','1'])
    ax.set(xlim=(-.045,1.045), ylim=(.15,7.4), xlabel='Retention probability',
           ylabel=r'Mean node variance ($10^3$ s$^2$)')
    return fitted_r


def plot_receivers(ax, data, matched, mechanism, retention):
    # Independent group processes. Keep the complete catalogue and route the
    # whole 30-minute sum before computing its variance for each receiver.
    C = data['C_full']
    member = data['member']
    split = (member/member.sum(axis=1,keepdims=True)).T
    sigma2 = data['seconds'].var(axis=0)
    strata = activity_strata(data['roles'],data['node_full_seconds'])
    persistent = mechanism.query("regime == 'persistent'")
    ax.axhline(50, color=RULE, lw=.55, dashes=(2,2))
    graphs = [('permuted',seed,permute_identities(C,strata,seed)[0]) for seed in PERMUTATION_SEEDS]
    graphs.extend([('observed',None,C),('matched',None,matched)])
    for name,seed,graph in graphs:
        route = np.einsum('ij,ig->jg',normalization(graph),split)
        values = np.sort(variance_factor(retention)*np.einsum('jg,g->j',route**2,sigma2))
        row = persistent[persistent.connector == name]
        if seed is not None:
            row = row[row.seed == seed]
        np.testing.assert_allclose(values.mean(), row.mean_node_variance_s2.item())
        assert np.count_nonzero(values==0) == row.zero_input_nodes.item()
        color = {'observed':OBSERVED,'matched':MATCHED,'permuted':PERMUTED}[name]
        weight = 1.25 if seed is None else .4
        alpha = 1. if seed is None else .18
        x = np.log10(1+np.r_[0,values])
        y = 100*np.arange(len(x))/len(values)
        ax.step(x,y,where='post',lw=weight,color=color,alpha=alpha)
        if seed is None:
            median = values[len(values)//2]
            ax.plot(np.log10(1+median), 100*(len(values)//2+1)/len(values),
                    'o' if name=='observed' else '^',color=color,ms=3.9,mec='white',mew=.45)
        if name == 'matched':
            zeros = np.count_nonzero(values==0)
            ax.annotate(f'{zeros}/{len(values)} at zero', (0,100*zeros/len(values)), (.22,32),
                        color=MATCHED, fontsize=6.3, arrowprops=dict(arrowstyle='-',color=MATCHED,lw=.55))
    ticks = np.array([0, 10, 100, 1000, 10000])
    ax.set_xticks(np.log10(1 + ticks), ['0', '10', '100', '1,000', '10,000'])
    ax.set_yticks([0,25,50,75,100])
    ax.set(xlim=(-.035,4.35),ylim=(-3,103),
        xlabel=r'Receiver variance (s$^2$)', ylabel='Cumulative receivers (%)')
    ax.tick_params(axis='x',labelsize=6.45)


def plot_scores(ax, scores):
    test = scores[scores.split=='test'].pivot(index='model',columns='subset',values='crps_s')
    difference = 1000*(test-test.loc['endpoint_true'])
    ax.axvspan(-.30,0, color='#f1f5f5', lw=0, zorder=0)
    ax.axvline(0, color=OBSERVED, lw=.75, dashes=(2,2))
    for y, group in [(1,'all'),(0,'size3plus')]:
        series = difference[group]
        perm = np.sort(series[series.index.str.startswith('endpoint_perm_')].to_numpy())
        assert len(perm) == 32
        ax.text(.984,y+.31, f'{np.count_nonzero(perm < 0)}/{len(perm)} lower',
                transform=ax.get_yaxis_transform(),ha='right',fontsize=6.3,color=INK)
        # Draw each relabeling at its exact score. Staggering perpendicular to the
        # score axis separates near ties and carries no quantitative information.
        jitter = np.random.default_rng(1700+y).permutation(np.linspace(-.134,.134,len(perm)))
        ax.scatter(perm,y+jitter,s=7.6,marker='D',color=PERMUTED,ec='white',lw=.29,zorder=3)
        quartiles = np.percentile(perm,[25,50,75])
        base = y - .235
        ax.plot(quartiles[[0,2]],[base,base],color=PERMUTED,lw=1.9,solid_capstyle='butt')
        ax.plot(quartiles[1],base,'|',ms=4.4,color=INK,mew=.85)
        for model, off,color,mark in [('endpoint_true',.23,OBSERVED,'o'),('endpoint_match',.28,MATCHED,'^'),
                                      ('endpoint_role',.20,ROLE,'s')]:
            ax.plot(series[model],y+off,marker=mark,ms=4.9,mec='white',mew=.47,mfc=color,ls='none',zorder=4)
    ax.set(ylim=(-.43,1.48),xlim=(-.30,1.),xlabel=r'$\Delta$CRPS vs. observed ($10^{-3}$ s)')
    ax.set_xticks([-.25,0,.25,.5,.75,1],['−0.25','0','0.25','0.50','0.75','1'])
    ax.set_yticks([1,0],['All','≥3'])
    ax.tick_params(axis='y',length=0)
    ax.spines['left'].set_visible(False)


def plot_blocks(ax, blocks, scores):
    test = blocks[blocks.split=='test']
    table = test.pivot(index='model',columns=['subset','block_id'],values='crps_s')
    difference = 1000*(table-table.loc['endpoint_true'])
    starts = test.groupby('block_id').start_hour.first().to_numpy()
    ends = test.groupby('block_id').stop_hour.first().to_numpy()
    np.testing.assert_array_equal(ends-starts,[4]*6+[.5])
    pairs = [('all','endpoint_role'),('all','endpoint_match'),('size3plus','endpoint_role'),('size3plus','endpoint_match')]
    cells = np.stack([difference.loc[model, subset].to_numpy() for subset,model in pairs])
    positive = test[test.model == 'endpoint_true'].pivot(index='subset', columns='block_id', values='n_positive')
    # The overall and time-block contrasts use the same targets. Weight the
    # shorter final block by its duration when checking the pooled estimates.
    overall = scores[scores.split=='test'].pivot(index='model',columns='subset',values='crps_s')
    for values,(subset, model) in zip(cells,pairs):
        np.testing.assert_allclose(np.average(values,weights=ends-starts),1000*(overall.loc[model,subset]-overall.loc['endpoint_true',subset]),atol=2e-10)
    scale = Normalize(-.65,.65)
    image = ax.pcolormesh(np.arange(8),np.arange(5),cells,cmap=SCORE_CMAP,norm=scale,edgecolors='white',linewidth=.6)
    for (row, col), value in np.ndenumerate(cells):
        if positive.loc[pairs[row][0]].iloc[col] == 0:
            ax.add_patch(Rectangle((col,row),1,1,fc='none',ec=INK,lw=0,hatch='//',alpha=.58))
        label = '≈0' if abs(value) < .005 else f'{value:.2f}'.replace('-', '−')
        rgb = np.array(SCORE_CMAP(scale(value))[:3])
        luminance = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055)**2.4) @ [.2126,.7152,.0722]
        ax.text(col+.5, row+.5, label, ha='center', va='center', fontsize=5.8,
                color='white' if luminance < .179 else ('#000000' if luminance < .32 else INK))
    ax.set(xlim=(0,7),ylim=(4,0),xlabel='Block start (h)')
    ax.set_xticks(np.arange(7)+.5,[str(int(x)) for x in starts])
    ax.tick_params(length=0,pad=2)
    ax.set_yticks(np.arange(4)+.5,['All · role','All · 1:1','≥3 · role','≥3 · 1:1'])
    ax.axhline(2,lw=2.3,color='white')
    ax.axvline(6,lw=1,color=INK,ls=':')
    for sp in ax.spines.values():
        sp.set_visible(False)
    return image


def plot(root, output):
    data = np.load(root/'arrays.npz')
    C,roles,ids = data['C_full'],data['roles'],data['ids']
    matched = one_to_one(C,roles)
    table = root/'tables'
    mechanism = pd.read_csv(table/'mechanism.csv')
    mc = pd.read_csv(table/'mechanism_mc_check.csv')
    scores = pd.read_csv(root/'forecast_scores.csv')
    blocks = pd.read_csv(root/'forecast_blocks.csv')
    summary=json.loads((root/'forecast_summary.json').read_text())
    assert 'training-seen dyads only' in summary['activity_basis']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'axes.labelsize':7.4,'mathtext.fontset':'dejavusans',
                         'pdf.fonttype':42,'axes.linewidth':.55,'text.color':INK,'axes.labelcolor':INK,
                         'xtick.color':INK,'ytick.color':INK,'savefig.facecolor':'white','hatch.linewidth':.35})
    # Draw the two ward panels independently of the six-panel supplement.
    fig = plt.figure(figsize=(5.28, 2.52))
    variance = fig.add_axes([.125, .277, .330, .640])
    matrix = fig.add_axes([.583, .277, .342, .640])
    for ax in (variance, matrix):
        ax.spines[['top', 'right']].set_visible(False)
        ax.tick_params(length=2.3, width=.55, pad=2.4)
    plot_memory(variance, mechanism, mc)
    norm = plot_matrix(matrix, C, matched, roles, ids)
    contact_scale(fig.add_axes([.625, .134, .266, .052]), norm)
    for x, label in ((.015, 'f)'), (.510, 'g)')):
        fig.text(x, .95, label, size=8.5, weight='bold')
    fig.savefig(output.with_name('F8f-g.pdf'), bbox_inches='tight', pad_inches=.04)
    plt.close(fig)

    fig=plt.figure(figsize=(7.05,4.35))
    a = fig.add_axes([.060, .575, .244, .355])
    b = fig.add_axes([.401, .575, .239, .355])
    c = fig.add_axes([.731, .575, .253, .355])
    d = fig.add_axes([.066, .160, .240, .270])
    e = fig.add_axes([.401, .160, .239, .270])
    f = fig.add_axes([.755, .192, .229, .226])
    axes=[a,b,c,d,e,f]
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        for side in ('bottom', 'left'):
            ax.spines[side].set_color('#819296')
        ax.tick_params(labelsize=6.8,length=2.3,width=.55,pad=2.4)
    norm = plot_matrix(a,C,matched,roles,ids)
    contact_scale(fig.add_axes([.111,.498,.159,.032]), norm)
    retention=plot_memory(b,mechanism,mc)
    plot_scores(c,scores)
    plot_degrees(d,C,matched,roles)
    plot_receivers(e,data,matched,mechanism,retention)
    im=plot_blocks(f,blocks,scores)
    bar=fig.colorbar(im,cax=fig.add_axes([.789,.080,.155,.015]),orientation='horizontal',ticks=[-.6,0,.6])
    bar.solids.set_rasterized(False)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=1.4, pad=1.1, labelsize=6.2)
    bar.ax.set_xlabel(r'$\Delta$CRPS ($10^{-3}$ s)', labelpad=1.2, fontsize=6.8)
    handles=[Line2D([],[],ls='none',marker=m,markersize=4.4,color=col,mec='white',mew=.35) for col,m in (
        (OBSERVED,'o'),(MATCHED,'^'),(ROLE,'s'),(PERMUTED,'D'))]
    fig.legend(handles,['Observed','One-to-one','Role only','Relabeled'],loc='lower center',bbox_to_anchor=(.35,.026),
               ncol=4,frameon=False,fontsize=7.2,columnspacing=1.0,handlelength=.9,handletextpad=.40)
    title='Measured cross-role contacts, signal variance and forecast scores in the Lyon ward'
    positions=[(.023,.958),(.354,.958),(.690,.958),(.023,.450),(.354,.450),(.690,.450)]
    for letter,(x,y) in zip('abcdef',positions):
        fig.text(x,y,letter+')',size=6.4,weight='bold',va='baseline')
    fig.savefig(output,metadata={'Title':title})
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE)
    parser.add_argument('--output',type=Path,default=HERE/'ward_endpoints.pdf')
    args=parser.parse_args()
    plot(args.root,args.output)

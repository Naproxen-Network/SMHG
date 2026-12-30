"""Render school contact risk, paired window differences, and predictive coding cost."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

import os
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'CODE' / 'school'))
from comparison import bin_counts

OUT = Path(os.environ['CONTACT_RUN']) / 'school'
DATA = OUT / 'contacts_5min.npz'

# Match main Fig. 8's observed, pairwise, memory and deterministic encodings.
INK = '#24333b'
BLUE, DEEP, TEAL = '#2ea7db', '#05507a', '#036855'
GOLD, RUST, GRAY = '#d6a050', '#ba4c25', '#89999e'
PALE = '#e3e8e9'
PRIOR = [('Jeffreys', 'Jeffreys', DEEP), ('uniform_one', 'Uniform', RUST),
         ('pooled_one', 'Pooled', TEAL)]


def records(name):
    with (OUT / name).open() as handle:
        return list(csv.DictReader(handle))


def window_data(archive):
    selected = archive['train_group_mask'] & (archive['group_sizes'] >= 3)
    categories = np.rint(15 * archive['weights'][selected]).astype(int)
    groups = categories.astype(float) * 20
    pair_lookup = {tuple(sorted(members)): i for i, members in enumerate(archive['pair_members'])}
    pair_seconds = np.rint(15 * archive['pair_weights']).astype(float) * 20
    lag_min = []
    for members in archive['group_members'][selected]:
        member_pairs = combinations(sorted(members[members >= 0]), 2)
        lag_min.append(pair_seconds[[pair_lookup[pair] for pair in member_pairs]].min(axis=0))
    return groups, np.stack(lag_min), categories, archive['group_layer'][selected], archive['bin_day']


def matched_window_differences(groups, dyads, layers, days):
    # Reproduce the two zero-intercept models in comparison.py for each budget.
    # Each displayed point averages over the *same* 1,608 groups at a single origin.
    origins = np.flatnonzero(days[:-1] == days[1:])
    train = origins[days[origins] < 3]
    saved = {(r['model'], int(r['day'])): float(r['mse_seconds2'])
             for r in records('point_days.csv') if int(r['horizon_minutes']) == 5}
    differences = {}
    for setting, partition in [('pooled', np.zeros_like(layers)), ('layer', layers)]:
        by_signal = []
        for name, history in [('group', groups), ('dyadic', dyads)]:
            slope = np.zeros(len(groups))
            for level in np.unique(partition):
                selected = partition == level
                lag = history[selected][:, train]
                outcome = groups[selected][:, train + 1]
                slope[selected] = np.clip(np.sum(lag * outcome) / np.sum(lag ** 2), 0, 1)
            by_day = {}
            for day in (3, 4):
                test = origins[days[origins] == day]
                pred = np.clip(slope[:, None] * history[:, test], 0, 300)
                error = ((groups[:, test + 1] - pred) ** 2).mean(axis=0)
                np.testing.assert_allclose(error.mean(), saved[(f'{name}_{setting}_origin', day + 1)],
                                           rtol=1e-10)
                by_day[day] = error
            by_signal.append(by_day)
        for day in (3, 4):
            differences[setting, day] = by_signal[1][day] - by_signal[0][day]
    return differences


def progressive_lengths(categories, layers, days, scores):
    precision = 7
    fits = {(r['prior'], r['model'], int(r['stratum'])): float(r['retention'])
            for r in records('fitted_retention.csv') if int(r['precision']) == precision}
    counts = bin_counts(categories[:, days < 3]); ntrain = np.count_nonzero(days < 3)
    smoothing = {'Jeffreys': np.full(16, .5), 'uniform_one': np.full(16, 1 / 16),
                 'pooled_one': (counts.sum(axis=0) + .5) / (counts.sum() + 8)}
    curves = {}
    for key, _, _ in PRIOR:
        prior = smoothing[key]
        prob = (counts + prior) / (ntrain + prior.sum())
        pooled = fits[key, 'pooled', 0]
        local = np.array([fits[key, 'layer', k] for k in layers])[:, None]
        cost = int(scores[key, precision, 'layer']['parameter_bits']) - int(scores[key, precision, 'pooled']['parameter_bits'])
        increments = []
        for day in (3, 4):
            times = np.flatnonzero((days[1:] == day) & (days[:-1] == day))
            before, after = categories[:, times], categories[:, times + 1]
            base = prob[np.arange(len(layers))[:, None], after]
            repeat = (before == after)
            per_bin = np.log2(((1-local)*base + local*repeat) /
                              ((1-pooled)*base + pooled*repeat)).sum(axis=0)
            col = f'day{day + 1}_bits'
            expected = float(scores[key, precision, 'pooled'][col]) - float(scores[key, precision, 'layer'][col])
            np.testing.assert_allclose(per_bin.sum(), expected, atol=1e-8)
            increments.extend(per_bin)
        curves[key] = np.cumsum(np.r_[-cost, increments])
        expected = (float(scores[key, precision, 'pooled']['conditional_total_bits']) -
                    float(scores[key, precision, 'layer']['conditional_total_bits']))
        np.testing.assert_allclose(curves[key][-1], expected, atol=1e-8)
    return curves


def setup_axis(ax):
    ax.spines[['right', 'top']].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(GRAY)
    ax.tick_params(length=2.4, width=.55, pad=2.5)
    ax.set_axisbelow(True)


def frontier_panel(ax):
    rows = records('point_summary.csv')
    horizons = {h: {r['model']: r for r in rows if int(r['horizon_minutes']) == h}
                for h in (5, 30)}
    styles = {'group': ('o', BLUE), 'dyadic': ('D', GOLD), 'none': ('s', GRAY)}
    pools = {}
    for model, row in horizons[5].items():
        family = ('none' if row['previous_bin_signals'] == '0' else
                  'group' if 'group' in model else 'dyadic')
        pools.setdefault(int(row['deployed_coefficients']), []).append((family, model))
    # High-cost fits differ by only one or ten coefficients. Give each actual
    # model a slot under its exact discrete budget and keep its risk to scale.
    xpos, tick_positions = {}, []
    offset = {5: -.19, 30: .19}
    left = 0.
    for budget, members in sorted(pools.items()):
        tick_positions.append(left + (len(members)-1)*.5)
        for j, (family, model) in enumerate(sorted(members)):
            x = left + j
            xpos[model] = x
            y5, y30 = (float(horizons[h][model]['mse_seconds2']) for h in (5, 30))
            mark, color = styles[family]
            ax.plot([x+offset[5],x+offset[30]], [y5,y30], color=color, alpha=.48, lw=.7, zorder=1)
            ax.plot(x+offset[5],y5, marker=mark, color=color, mec='white', mew=.42, ms=3.6, zorder=3)
            ax.plot(x+offset[30],y30, marker=mark, mfc='white', mec=color, mew=.8, ms=3.5, zorder=3)
        left += len(members) + .7
    for h, style in [(5,'-'),(30,(0,(2,1.8)))]:
        efficient = sorted((r for r in horizons[h].values() if r['pareto_optimal']=='True'),
                           key=lambda r:int(r['deployed_coefficients']))
        ax.plot([xpos[r['model']]+offset[h] for r in efficient], [float(r['mse_seconds2']) for r in efficient],
                color=INK, lw=.8, ls=style, zorder=2)
    ax.set_xticks(tick_positions, [str(k) for k in sorted(pools)], fontsize=6.5)
    ax.set(xlim=(-.8,left-.7), ylim=(4.45,16.5), xlabel='Stored coefficients',
           ylabel='Mean squared error (s²)', yticks=[5,8,11,14])
    ax.grid(axis='y', color=PALE, lw=.42)
    markers = [Line2D([],[],marker=m,ms=3.5,mfc=c,mec=c,ls='none') for m,c in styles.values()]
    times = [Line2D([],[],color=INK,lw=.8,ls=ls,marker='o',ms=3,mfc=fill,mec=INK,mew=.6)
             for ls,fill in [('-',INK),('--','white')]]
    ax.legend(markers+times, ['Group','Dyadic','No history','5 min','30 min'], loc='upper right',
              ncol=2,frameon=False,fontsize=6.7,handletextpad=.28,handlelength=1.35,
              columnspacing=.85,labelspacing=.18)


def window_panel(ax, diffs):
    def scale(x):
        return np.arcsinh(np.asarray(x) / .35)
    rows = [('pooled', 3), ('pooled', 4), ('layer', 3), ('layer', 4)]
    labels = ['1 slope  ·  Dec 5', '1 slope  ·  Dec 6', '10 slopes  ·  Dec 5', '10 slopes  ·  Dec 6']
    for i, key in enumerate(rows):
        vals = np.sort(diffs[key]); x = scale(vals)
        center = 3-i
        color = DEEP if key[1] == 3 else BLUE
        # Keep timing differences at their actual values; packing is purely vertical.
        slot = np.floor(x / .09).astype(int)
        height = np.zeros_like(x)
        for group in np.unique(slot):
            use = np.flatnonzero(slot == group)
            offsets = np.arange(len(use)) - (len(use)-1)/2
            # Place nearby points symmetrically above and below each origin.
            # A fixed permutation interleaves the sides instead of creating a slope.
            order = np.argsort(abs(offsets), kind='stable')
            height[use] = offsets[order]*min(.052,.43/max(len(use)-1,1))
        ax.scatter(x, center+.05+height, s=3.0, color=color, lw=0, alpha=.75, zorder=2)
        q1, q3 = np.quantile(vals, [.25, .75]); y = center - .25
        ax.plot(scale([q1, q3]), [y,y], color=INK, lw=1.6, solid_capstyle='butt')
        ax.plot(scale(vals.mean()), y, marker='D', ms=3.7, mfc=color, mec='white', mew=.42)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0, pad=2)
    ax.axvline(0, color=GRAY, lw=.65, ls=(0,(2,2)), zorder=0)
    ax.axhline(1.5, color=PALE, lw=.55, zorder=0)
    ticks = [-3, -1, -.2, 0, .2, 1, 3, 10]
    ax.set_xticks(scale(ticks), ['−3','−1','−0.2','0','0.2','1','3','10'])
    ax.set_yticks([3,2,1,0], labels, fontsize=6.6)
    ax.set(xlim=(scale(-5.8),scale(13.0)), ylim=(-.5, 3.43), xlabel='Dyadic − group squared error (s²)')


def trajectory_panel(ax, curves):
    ax.axvspan(107,214,color=PALE,alpha=.55,lw=0, zorder=0)
    ax.axhline(0, color=GRAY, lw=.6, ls=(0,(2,2)))
    ax.axvline(107, color=GRAY, lw=.6)
    for (key, label, color),ls in zip(PRIOR, ['-',(0,(3.5,1.5)),(0,(1.3,1.2))]):
        values=curves[key]
        ax.plot(np.arange(len(values)),values, lw=1.0, ls=ls, color=color, label=label)
        ax.scatter([214], [values[-1]], color=color, s=10, linewidths=.4, edgecolors='white', zorder=3)
    ax.set_xticks([0,54,107,161,214])
    ax.spines['bottom'].set_bounds(0,214)
    ax.set(xlabel='Scored five-minute window', ylabel='Cumulative bits saved (10 vs. 1)')
    for key, label, color in PRIOR:
        ax.text(219, curves[key][-1], label, color=color, va='center', ha='left', fontsize=7.1)
    ax.set_xlim(-2, 258)
    ax.margins(y=.12)


def code_panel(ax, scores):
    ax.spines[:].set_visible(False)
    # The signed scale uses main Fig. 7c's swatches and an asinh scale in bits.
    knots = np.arcsinh(np.array([-100, -60, -30, -10, 0, 100, 1000, 11000])/20)
    blues = np.array([to_rgb(c) for c in ('#074466', '#106091', '#277aad', '#4689b7',
                                           '#629fc4', '#7bb1d6', '#b4deef', '#d9f0f9')])
    for row,(key,_,_) in enumerate(PRIOR):
        for block,(baseline,model) in enumerate([('independent','pooled'),('pooled','layer')]):
            for col,bits in enumerate((4,7,10)):
                gain=(float(scores[key,bits,baseline]['conditional_total_bits']) -
                      float(scores[key,bits,model]['conditional_total_bits']))
                x = col + block*3.26; y = 2-row
                fill=np.array([np.interp(np.arcsinh(gain/20), knots, channel) for channel in blues.T])
                # Select legible numerals using the relative luminance of the cell.
                linear=np.where(fill<=.04045,fill/12.92,((fill+.055)/1.055)**2.4)
                luminance=linear @ np.array([.2126,.7152,.0722])
                text_color=INK if luminance>.32 else ('white' if luminance<.18 else 'black')
                ax.add_patch(Rectangle((x-.485,y-.475),.97,.95,facecolor=fill,edgecolor='none'))
                label=(f'{gain:,.0f}'.replace('-','−'))
                ax.text(x,y,label,ha='center',va='center',fontsize=6.8,
                        color=text_color)
    ax.set_xticks([0,1,2,3.26,4.26,5.26],['4-bit','7-bit','10-bit']*2)
    ax.set_yticks([2,1,0],[p[1] for p in PRIOR]); ax.tick_params(length=0)
    ax.set(xlim=(-.52,5.78),ylim=(-.5,2.5))
    for left,right,label in [(-.41,2.41,'0 to 1 coefficient'),(2.85,5.67,'1 to 10 coefficients')]:
        ax.plot([left,right],[-.22,-.22],transform=ax.get_xaxis_transform(),clip_on=False,color=GRAY,lw=.5)
        ax.text((left+right)/2,-.26,label,transform=ax.get_xaxis_transform(),ha='center',va='top',fontsize=7.2)


def make_figure(output=None):
    output = Path(output) if output else OUT/'S65.pdf'
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':7.2,'axes.labelsize':7.5,
        'axes.linewidth':.6,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
        'xtick.labelsize':6.8,'ytick.labelsize':6.8,'text.color':INK,'mathtext.fontset':'dejavusans',
        'pdf.fonttype':42,'savefig.facecolor':'white'})
    with np.load(DATA) as archive:
        group,dyad,values,layers,days=window_data(archive)
    scores={(r['prior'],int(r['precision']),r['model']):r for r in records('conditional_codes.csv')}
    fig=plt.figure(figsize=(7.05, 3.93))
    axes=[fig.add_axes(rect) for rect in ((.085,.625,.384,.315),(.626,.625,.346,.315),
                                         (.085,.152,.384,.315),(.626,.168,.346,.286))]
    for ax in axes: setup_axis(ax)
    frontier_panel(axes[0]);window_panel(axes[1], matched_window_differences(group,dyad,layers,days))
    trajectory_panel(axes[2],progressive_lengths(values,layers,days,scores));code_panel(axes[3],scores)
    positions = [(.050,.973),(.519,.973),(.050,.502),(.519,.502)]
    title = 'Complexity and held-out school group-contact forecasts'
    for letter, (x, y) in zip('abcd', positions):
        fig.text(x, y, letter + ')', fontsize=7, fontweight='bold')
    fig.savefig(output, metadata={'Title': title})
    plt.close(fig)


def gains():
    rows=list(csv.DictReader((OUT/'conditional_codes.csv').open()));D={(x['prior'],int(x['precision']),x['model']):x for x in rows}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':5,'axes.linewidth':.4,'pdf.fonttype':42})
    f=plt.figure(figsize=(125/72,125/72));axes=[f.add_axes([.19,.17,.34,.68]),f.add_axes([.64,.17,.34,.68])]
    for k,(ax,base,model,title) in enumerate(zip(axes,['independent','pooled'],['pooled','layer'],['0 → 1','1 → 10'])):
     for j,(prior,bits) in enumerate((p,b) for p in ['Jeffreys','uniform_one','pooled_one'] for b in [4,7,10]):
      x,y=D[prior,bits,base],D[prior,bits,model];net=float(x['conditional_total_bits'])-float(y['conditional_total_bits']);cost=float(y['parameter_bits'])-float(x['parameter_bits']);gross=net+cost;yy=8-j
      color=['#05507a','#277aad','#629fc4'][j//3]
      ax.plot([gross,net],[yy,yy],color=color,lw=1.2);ax.plot(gross,yy,'o',ms=3,mfc='white',mec=color,mew=.6);ax.plot(net,yy,'D',ms=2.8,color=color)
     ax.axvline(0,color='#89999e',lw=.5,ls=':');ax.set_ylim(-.6,8.7);ax.set_title(title,fontsize=6,pad=3)
     ax.spines[['right','top','left']].set_visible(False);ax.tick_params(length=2,pad=1,labelsize=4.5)
     ax.set_yticks(range(8,-1,-1),['J4','J7','J10','U4','U7','U10','P4','P7','P10'] if k==0 else ['']*9)
     if k==0:ax.set_xscale('log');ax.set_xlim(300,16000);ax.set_xticks([500,2000,10000],['500','2k','10k'])
     else:ax.set_xlim(-110,135);ax.set_xticks([-100,0,100],['−100','0','100'])
     for z in [2.5,5.5]:ax.axhline(z,color='#e3e8e9',lw=.4)
    f.text(.55,.055,'Coding gain (bits)',ha='center',fontsize=5.5);f.text(.64,.94,'○ gross   ◆ net',ha='center',fontsize=5,fontfamily='DejaVu Sans')
    f.savefig(OUT/'F8e.pdf');plt.close(f)


if __name__ == '__main__':
    gains()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path)
    make_figure(parser.parse_args().output)

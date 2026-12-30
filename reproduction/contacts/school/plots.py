#!/usr/bin/env python3
"""Draw the held-out SocioPatterns validation from saved observations and runs."""

from pathlib import Path
import json

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np


import os
HERE = Path(os.environ['CONTACT_RUN']) / 'school'
MAIN = SI = HERE
INK = '#24333b'
BLUE = '#2ea7db'
DEEP = '#05507a'
GREEN = '#036855'
RUST = '#ba4c25'
GOLD = '#d6a050'
GRAY = '#89999e'
COLORS = {'observed_sequence': INK, 'pairwise': GOLD, 'single_layer': '#90b99e',
          'mean_ml': GREEN, 'iid_smhg': BLUE, 'persistent_smhg': DEEP, 'copy_last': RUST, 'observed_training_groups': GRAY, 'training_median': GOLD}
LABELS = {'observed_sequence': 'Contact replay', 'pairwise': 'Pairwise',
          'single_layer': 'Single layer', 'mean_ml': 'Mean ML',
          'iid_smhg': 'SMHG, redraws', 'persistent_smhg': 'SMHG, memory', 'copy_last': 'Last observation', 'observed_training_groups': 'Training-group replay', 'training_median': 'Training median'}
MODELS = ['pairwise', 'single_layer', 'mean_ml', 'iid_smhg', 'persistent_smhg']
MARKERS = {'pairwise': 'D', 'single_layer': 's', 'mean_ml': 's',
           'iid_smhg': 'o', 'persistent_smhg': 'o', 'copy_last': '^', 'training_median': 'D'}
mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
                     'font.size': 7.2, 'axes.labelsize': 7.2, 'axes.titlesize': 8,
                     'xtick.labelsize': 6.4, 'ytick.labelsize': 6.4,
                     'axes.linewidth': .55, 'xtick.major.width': .55, 'ytick.major.width': .55,
                     'xtick.major.size': 2.3, 'ytick.major.size': 2.3, 'xtick.major.pad': 2.4,
                     'ytick.major.pad': 2.4, 'text.color': INK, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.edgecolor': INK,
                     'pdf.fonttype': 42, 'ps.fonttype': 42, 'legend.fontsize': 6.1,
                     'lines.linewidth': 1.15, 'savefig.pad_inches': .04})


def style(ax, letter=None):
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    if letter:
        ax.text(-.16, 1.075, letter + ')', transform=ax.transAxes,
                fontsize=10, fontweight='bold', va='bottom')


def save(fig, path):
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    fig.savefig(HERE / 'results' / (path.stem + '.png'), dpi=200,
                bbox_inches='tight', facecolor='white')
    plt.close(fig)


def law(ax, weights, days):
    for mask, color, label, ls in [(days < 3, BLUE, 'Training', '-'),
                                   (days >= 3, RUST, 'Held out', '--')]:
        positive = np.rint(weights[:, mask][weights[:, mask] > 0] * 15).astype(int)
        counts = np.bincount(positive, minlength=16)[1:]
        survival = np.cumsum(counts[::-1])[::-1] / counts.sum()
        ax.step(np.arange(1, 16)/15, survival, where='post', color=color, ls=ls,
                label=label, linewidth=1.3)
    ax.set(xlabel='Group duration / 5 min', ylabel='Fraction at or above duration',
           xlim=(0, 1.01), ylim=(0, 1.02))
    ax.set_xticks([0, .5, 1])
    ax.legend(frameon=False, loc='upper right', handlelength=1.8)


def timeline(ax, data):
    weights, days, sizes = data['weights'], data['bin_day'], data['group_sizes']
    x = np.arange(len(days))
    # Mean simultaneous groups within a five-minute bin preserves the observed units.
    dyads = weights[sizes == 2].sum(axis=0)
    larger = weights[sizes >= 3].sum(axis=0)
    ax.fill_between(x, 0, dyads, color=BLUE, alpha=.65, linewidth=0)
    ax.plot(x, larger, color=GREEN, lw=.9)
    split = np.flatnonzero(days >= 3)[0] - .5
    ax.axvline(split, color=RUST, ls='--', lw=.8)
    centers = [np.flatnonzero(days == day).mean() for day in range(5)]
    ax.set_xticks(centers, ['2', '3', '4', '5', '6'])
    ax.set(xlim=(0, len(days)-1), ylim=(0, None), xlabel='December 2013',
           ylabel='Mean active groups')
    ymax = ax.get_ylim()[1]
    ax.text(split*.5, ymax*.96, 'Training', ha='center', va='top', fontsize=6.1)
    ax.text((split + len(days))*.5, ymax*.96, 'Held out', ha='center', va='top', fontsize=6.1)
    for day in range(1, 5):
        boundary = np.flatnonzero(days == day)[0] - .5
        if day != 3:
            ax.axvline(boundary, color='#d5dde0', lw=.45)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=3, alpha=.65, label='Dyads'),
                       Line2D([], [], color=GREEN, lw=1, label='Size ≥ 3')],
              frameon=False, loc='upper left', bbox_to_anchor=(0, .83), handlelength=1.5)


def memory(ax, fit):
    lags = np.arange(len(fit['acf']))
    ax.plot(lags*5, fit['acf'], color=BLUE, marker='o', ms=3, label='Observed')
    ax.plot(lags*5, fit['fitted_acf'], color=DEEP, ls='--', label='Estimated memory')
    ax.axhline(0, color='#d2dadd', lw=.55)
    ax.set(xlabel='Lag (min)', ylabel='Training autocorrelation', xlim=(-.5, 31), ylim=(-.04, 1.03))
    ax.set_xticks([0, 10, 20, 30])
    ax.legend(frameon=False, loc='upper right', handlelength=1.8)


def outcome_cdf(ax, runs):
    setting = np.isclose(runs['setting_beta'], .3) & (runs['setting_seeds'] == 3)
    if setting.sum() != 2:
        raise ValueError('The preselected example must contain both held-out days')
    metric = list(runs['metric_names']).index('peak')
    modes = list(runs['models'])
    for model in ['observed_sequence', 'pairwise', 'mean_ml', 'iid_smhg', 'persistent_smhg']:
        values = np.sort(100*runs['outcomes'][setting, modes.index(model), :, metric].ravel())
        ordinate = np.arange(1, len(values)+1) / len(values)
        label = LABELS[model]
        if model == 'mean_ml':
            label = 'Mean ML / single layer'
        ax.step(values, ordinate, where='post', color=COLORS[model],
                ls='--' if model=='observed_sequence' else '-',
                linewidth=1.5 if model=='observed_sequence' else 1.1, label=label)
    ax.set(xlabel='Peak active nodes (%)', ylabel='Cumulative probability', ylim=(0, 1.025))
    ax.legend(frameon=False, loc='lower right', handlelength=1.4, labelspacing=.22, fontsize=5.5)


def error_comparison(ax, report, metric='peak'):
    for index, model in enumerate(MODELS):
        values = np.asarray([r['wasserstein'][metric] for r in report['spreading'] if r['model']==model]) * 100
        order = np.argsort(values)
        offsets = np.linspace(-.20, .20, len(values))
        ax.scatter(values[order], index+offsets, s=7, color=COLORS[model], alpha=.46,
                   edgecolors='none')
        ax.plot(values.mean(), index, marker='D', ms=4, color=COLORS[model], mec='white', mew=.5)
    ax.set_yticks(range(len(MODELS)), [LABELS[m] for m in MODELS])
    ax.set_ylim(len(MODELS)-.5, -.5)
    ax.set_xlabel('Distance from replay (pp)')
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#e3e8e9', lw=.4)
    ax.text(.98, .03, 'Peak prevalence', transform=ax.transAxes, ha='right', fontsize=6.1)


def main_figure(data, fit, report, runs):
    fig=plt.figure(figsize=(7.1,2.13))
    lefts=[.055,.292,.529,.812]
    widths=[.18,.18,.18,.17]
    axes=[fig.add_axes([left,.24,width,.65]) for left,width in zip(lefts,widths)]
    for ax,letter in zip(axes,'abcd'):
        style(ax,letter)
        ax.tick_params(labelsize=5.8,pad=2)
    timeline(axes[0],data)
    memory(axes[1],fit)
    outcome_cdf(axes[2],runs)
    error_comparison(axes[3],report)
    axes[0].yaxis.set_major_locator(MaxNLocator(4))
    axes[1].set_yticks([0,.5,1])
    axes[1].set_ylabel('Weight autocorrelation')
    axes[2].set_yticks([0,.5,1])
    axes[2].set_xticks([0,2,4,6])
    axes[3].set_xticks([0,10,20])
    for ax in axes:
        ax.xaxis.label.set_size(6.3)
        ax.yaxis.label.set_size(6.3)
    handles,_=axes[2].get_legend_handles_labels()
    axes[2].legend(handles,['Replay','Pairwise','Mean ML','SMHG, redraws','SMHG, memory'],
                   frameon=False,loc='lower right',handlelength=1.3,handletextpad=.4,
                   fontsize=5.2,labelspacing=.24,borderaxespad=.15)
    handles,labels=axes[1].get_legend_handles_labels()
    axes[1].legend(handles,labels,frameon=False,loc='upper right',handlelength=1.35,
                   handletextpad=.4,fontsize=5.4,labelspacing=.28,borderaxespad=.2)
    axes[0].legend(handles=[Line2D([],[],color=BLUE,lw=3,alpha=.65,label='Dyads'),
                            Line2D([],[],color=GREEN,lw=1,label='Size ≥ 3')],
                   frameon=False,loc='upper left',bbox_to_anchor=(0,.84),
                   handlelength=1.3,handletextpad=.4,fontsize=5.4,borderaxespad=.15)
    axes[3].tick_params(axis='y',labelsize=5.7)
    save(fig,MAIN/'F8a-d.pdf')


def data_figure(data):
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.9))
    fig.subplots_adjust(left=.08, right=.98, bottom=.11, top=.94, hspace=.50, wspace=.32)
    for ax, letter in zip(axes.flat, 'abcd'):
        style(ax, letter)
    groups = data['group_sizes']
    for row, sizes in enumerate([groups == 2, groups >= 3]):
        law(axes[0, row], data['weights'][sizes], data['bin_day'])
        axes[0, row].text(.04, .05, 'Dyads' if row == 0 else 'Groups of size ≥ 3',
                          transform=axes[0, row].transAxes, fontsize=7)
    names = [str(name) for name in data['layer_names']]
    x = np.arange(len(names))
    train = data['bin_day'] < 3
    for phase, mask, offset, color in [('Training', train, -.16, BLUE), ('Held out', ~train, .16, RUST)]:
        weights = data['weights'][:, mask]
        values = [weights[data['group_layer']==layer].sum()/weights.shape[1] for layer in range(len(names))]
        axes[1, 0].bar(x+offset, values, width=.3, color=color, label=phase, linewidth=0)
    axes[1, 0].set_xticks(x, names, rotation=60, ha='right')
    axes[1, 0].set_ylabel('Mean active groups by layer')
    axes[1, 0].legend(frameon=False)
    for sizes, offset, color, label in [(groups==2, -.16, BLUE, 'Dyads'),
                                         (groups>=3, .16, GREEN, 'Size ≥ 3')]:
        coverage = []
        for day in range(5):
            weights = data['weights'][:, data['bin_day']==day]
            coverage.append(100*weights[sizes & data['train_group_mask']].sum()/weights[sizes].sum())
        axes[1, 1].bar(np.arange(5)+offset, coverage, color=color, width=.3, label=label)
    axes[1, 1].set(xticks=range(5), xticklabels=['2', '3', '4', '5', '6'],
                   xlabel='December 2013', ylabel='Duration on trained support (%)', ylim=(0, 115), yticks=[0,25,50,75,100])
    axes[1, 1].axvline(2.5,color=RUST,ls='--',lw=.8)
    axes[1, 1].legend(frameon=False,ncols=2,loc='upper left')
    save(fig, SI / 'S59.pdf')


def spreading_figure(report):
    metrics = ['final', 'peak', 'mean_active']
    names = ['Final prevalence', 'Peak prevalence', 'Time-averaged prevalence']
    rates = sorted({r['beta'] for r in report['spreading']})
    fig, axes = plt.subplots(len(rates), 3, figsize=(7.1, 6.5))
    fig.subplots_adjust(left=.075, right=.985, bottom=.13, top=.96, wspace=.28, hspace=.42)
    letters = iter('abcdefghi')
    shown_models = MODELS + ['observed_training_groups']
    for row, beta in enumerate(rates):
        for col, (metric, name) in enumerate(zip(metrics, names)):
            ax = axes[row, col]
            style(ax, next(letters))
            for index, model in enumerate(shown_models):
                selected = [r for r in report['spreading'] if r['model']==model and r['beta']==beta]
                values = np.asarray([r['wasserstein'][metric] for r in selected])*100
                ax.scatter(index+np.linspace(-.17,.17,len(values)), values,
                           s=9, color=COLORS[model], alpha=.50, edgecolors='none')
                ax.plot(index, values.mean(), marker='D', color=COLORS[model], ms=4,
                        mec='white', mew=.45)
            ax.set_xticks(range(6), ['Pair', 'Single', 'ML', 'IID', 'Memory', 'Support'], rotation=40, ha='right')
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_locator(MaxNLocator(4))
            ax.grid(axis='y', color='#e3e8e9', lw=.4)
            ax.text(.98, .96, rf'$\beta={beta:g}$', transform=ax.transAxes, ha='right', va='top', fontsize=7)
            if row == 0:
                ax.set_title(name, fontsize=8, pad=8)
            if col == 0:
                ax.set_ylabel('Distance from replay (pp)')
    save(fig, SI / 'S60.pdf')


def trajectory_figure(runs):
    metrics = ['peak', 'extinction', 'cross_class']
    titles = ['Mean peak prevalence (%)', 'Extinction probability (%)', 'Cross-class arrival (%)']
    rates = sorted(set(runs['setting_beta']))
    modes = list(runs['models'])
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.7))
    fig.subplots_adjust(left=.075, right=.985, bottom=.19, top=.93, hspace=.44, wspace=.35)
    for day, row_axes in zip(sorted(set(runs['setting_day'])), axes):
        for col, (metric, title) in enumerate(zip(metrics, titles)):
            ax = row_axes[col]
            style(ax, 'abcdef'[list(axes.flat).index(ax)])
            for mode in ['observed_sequence', 'pairwise', 'mean_ml', 'iid_smhg', 'persistent_smhg']:
                means = []
                for beta in rates:
                    setting=(runs['setting_day']==day)&np.isclose(runs['setting_beta'], beta)
                    values=runs['outcomes'][setting, modes.index(mode), :, list(runs['metric_names']).index(metric)]
                    means.append(100*values.mean())
                ax.plot(rates, means, color=COLORS[mode], ls='--' if mode=='observed_sequence' else '-',
                        marker='o', ms=2.7, lw=1.1)
            ax.set_xlabel(r'Transmission rate $\beta$')
            ax.set_xticks(rates)
            if col==0:
                ax.set_ylabel(f'December {int(day)+2}')
            if day==min(runs['setting_day']):
                ax.set_title(title, pad=8)
            ax.yaxis.set_major_locator(MaxNLocator(4))
    handles=[Line2D([],[],color=COLORS[m],ls='--' if m=='observed_sequence' else '-',label=LABELS[m])
             for m in ['observed_sequence','pairwise','mean_ml','iid_smhg','persistent_smhg']]
    fig.legend(handles=handles,loc='lower center',ncols=3,frameon=False,bbox_to_anchor=(.52,.005))
    save(fig, SI / 'S61.pdf')


def resolution_figure(runs, fine):
    rates=[.1,.3,.6]
    modes=list(runs['models'])
    order=['observed_sequence','pairwise','mean_ml','iid_smhg','persistent_smhg']
    fig,axes=plt.subplots(2,3,figsize=(7.1,4.6))
    fig.subplots_adjust(left=.075,right=.985,bottom=.20,top=.93,hspace=.45,wspace=.33)
    for row,day in enumerate((3,4)):
        for col,beta in enumerate(rates):
            coarse_setting=(runs['setting_day']==day)&np.isclose(runs['setting_beta'],beta)&(runs['setting_seeds']==3)
            fine_setting=(fine['setting_day']==day)&np.isclose(fine['setting_beta'],beta)&(fine['setting_seeds']==3)
            if coarse_setting.sum()!=1 or fine_setting.sum()!=1:
                raise ValueError('Expected one coarse and fine condition for each day and rate')
            ax=axes[row,col]
            style(ax,'abcdef'[3*row+col])
            index=list(runs['metric_names']).index('peak')
            for mode in order:
                values=np.sort(100*runs['outcomes'][coarse_setting,modes.index(mode),:,index].ravel())
                ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',
                        color=GRAY if mode=='observed_sequence' else COLORS[mode],
                        ls='--' if mode=='observed_sequence' else '-',lw=.95)
            values=np.sort(100*fine['outcomes'][fine_setting,:,index].ravel())
            ax.step(values,np.arange(1,len(values)+1)/len(values),where='post',color=INK,lw=1.4)
            ax.set(ylim=(0,1.02),xlabel='Peak active nodes (%)')
            if col==0:
                ax.set_ylabel('Cumulative probability')
            if row==0:
                ax.set_title(rf'$\beta={beta:g}$',pad=8)
            ax.text(.98,.06,'December '+str(day+2),transform=ax.transAxes,ha='right',fontsize=6.4)
            ax.xaxis.set_major_locator(MaxNLocator(4))
    handles=[Line2D([],[],color=INK,label='20-s replay'),
             Line2D([],[],color=GRAY,ls='--',label='5-min replay')]
    handles.extend(Line2D([],[],color=COLORS[m],label=LABELS[m]) for m in order[1:])
    fig.legend(handles=handles,loc='lower center',ncols=3,frameon=False,bbox_to_anchor=(.52,.005))
    save(fig,SI/'S62.pdf')


def main():
    data=np.load(HERE/'contacts_5min.npz')
    fit=np.load(HERE/'results/fitted_model.npz')
    report=json.loads((HERE/'results/empirical_results.json').read_text())
    data_figure(data)
    if not report['protocol']['runs']:
        return
    runs=np.load(HERE/'results/spreading_runs.npz')
    if runs['outcomes'].shape != (18, 7, report['protocol']['runs'], 7):
        raise ValueError('Saved trajectories and summary must belong to the same complete experiment')
    if len(report['spreading']) != 126 or len(report['resolution']) != 6:
        raise ValueError('Wait for all 18 comparisons and all six resolution checks to finish')
    main_figure(data, fit, report, runs)
    spreading_figure(report)
    trajectory_figure(runs)
    resolution_figure(runs, np.load(HERE/'results/resolution_runs.npz'))


if __name__=='__main__':
    main()

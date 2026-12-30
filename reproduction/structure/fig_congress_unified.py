"""Congressional distributions and rank profiles for Fig. 2."""
import os, json, gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.ticker import FuncFormatter
from matplotlib.colors import Normalize
from scipy.stats import gaussian_kde, pearsonr

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(SCRIPT_DIR, '..', 'results')
os.makedirs(OUTDIR, exist_ok=True)
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')

TEAL   = '#0A9396'
AMBER  = '#EE9B00'
PURPLE = '#7B2D8E'
RUST   = '#BB3E03'
SLATE  = '#37474F'

_teal_purp = mcolors.LinearSegmentedColormap.from_list(
    'tp', [TEAL, 'white', PURPLE], N=256)

SHORT = {
    'Degree': 'Deg.', 'Betweenness': 'Betw.',
    'L1 Hyperdeg': 'L1 Hyperdeg.', 'L2 Hyperdeg': 'L2 Hyperdeg.',
    'SMHG Hyperdeg': 'Hyperdeg.', 'SMHG Strength': 'Strength',
    'SMHG Overlap': 'Overlap', 'SMHG Clustering': 'Cluster.',
}


# ====================================================================
# Data loading
# ====================================================================
print('[fig_congress] Loading data ...')
with gzip.open(os.path.join(DATA_DIR, 'fig6_data.json.gz'), 'rt', encoding='utf-8') as f:
    sen_raw = json.load(f)
with gzip.open(os.path.join(DATA_DIR, 'fig7_data.json.gz'), 'rt', encoding='utf-8') as f:
    hou_raw = json.load(f)
def _load(d):
    return (np.array(d['hd_0']), np.array(d['hd_1']),
            np.array(d['str_0']), np.array(d['str_1']),
            np.array(d['ov_01']), np.array(d['cl_01']))


sen_data = _load(sen_raw)
hou_data = _load(hou_raw)
chambers = [('U.S. Senate', sen_data), ('U.S. House', hou_data)]


def _hide_zero_tick(x, pos):
    if abs(x) < 1e-12:
        return ''
    return f'{x:g}'


# ####################################################################
#  FIGURE 2 — Semantic heterogeneity (2 rows x 4 cols = 8 square panels)
# ####################################################################
RC2 = {
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
    'font.size': 12.6, 'mathtext.fontset': 'stixsans',
    'axes.labelsize': 13.5, 'axes.titlesize': 12.6,
    'xtick.labelsize': 14.4, 'ytick.labelsize': 14.4,
    'legend.frameon': False, 'legend.handlelength': 1.3,
    'axes.linewidth': 1.1,
    'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
    'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6,
    'xtick.major.size': 4.5, 'ytick.major.size': 4.5,
    'xtick.minor.size': 2.6, 'ytick.minor.size': 2.6,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'lines.linewidth': 1.6, 'lines.markersize': 6,
    'axes.grid': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
}
plt.rcParams.update(RC2)

# Publication Figure 2: higher canvas + dpi so rasterised scatter/hexbin stay sharp
# in PDF (~8× embedded raster footprint vs. dpi=150).
FIG2_W, FIG2_H = 22.0, 13.42
FIG2_SAVE_DPI = 420

fig2 = plt.figure(figsize=(FIG2_W, FIG2_H))
gs2 = gridspec.GridSpec(2, 4, figure=fig2,
                        hspace=0.18, wspace=0.42,
                        left=0.06, right=0.96,
                        top=0.93, bottom=0.12)

axes2 = []

# ---- Row 1: layer-cross scatter ----
sc_ov_ref = sc_cl_ref = None
for ci, (net_name, (hd0, hd1, s0, s1, ov, cl)) in enumerate(chambers):
    col_off = ci * 2

    ax = fig2.add_subplot(gs2[0, col_off])
    axes2.append(ax)
    ax.minorticks_on()
    mask = (hd0 > 0) | (hd1 > 0)
    x, y = hd0[mask], hd1[mask]
    c_vals = ov[mask]
    sc_ov = ax.scatter(
        x, y, c=c_vals, cmap='RdYlBu_r', s=20, alpha=0.75,
        edgecolors='white', linewidths=0.3, zorder=3, rasterized=True,
        norm=Normalize(vmin=0,
                       vmax=max(0.01, np.percentile(c_vals[c_vals > 0], 95)
                                if np.any(c_vals > 0) else 1)))
    sc_ov_ref = sc_ov
    lim = max(x.max(), y.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', lw=1.0, alpha=0.4, zorder=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel('Hyperdeg. (committees)', fontsize=20)
    ax.set_ylabel('Hyperdeg. (bills)', fontsize=20)
    ax.set_aspect('equal', adjustable='box')
    r, _ = pearsonr(x, y)
    ax.text(0.97, 0.05, f'$r = {r:.2f}$', transform=ax.transAxes,
            fontsize=10, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='0.8',
                      alpha=0.9))
    ax.text(0.03, 0.95, net_name, transform=ax.transAxes,
            fontsize=11, fontweight='bold', va='top', ha='left',
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='0.85',
                      alpha=0.9))

    ax = fig2.add_subplot(gs2[0, col_off + 1])
    axes2.append(ax)
    ax.minorticks_on()
    mask = (s0 > 0) | (s1 > 0)
    x, y = s0[mask], s1[mask]
    c_vals = cl[mask]
    sc_cl = ax.scatter(
        x, y, c=c_vals, cmap='viridis', s=20, alpha=0.75,
        edgecolors='white', linewidths=0.3, zorder=3, rasterized=True,
        norm=Normalize(vmin=0,
                       vmax=max(0.01, np.percentile(c_vals[c_vals > 0], 95)
                                if np.any(c_vals > 0) else 1)))
    sc_cl_ref = sc_cl
    lim = max(x.max(), y.max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', lw=1.0, alpha=0.4, zorder=1)
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_xlabel('Strength (committees)', fontsize=20)
    ax.set_ylabel('Strength (bills)', fontsize=20)
    ax.ticklabel_format(style='plain', axis='both')
    ax.set_aspect('equal', adjustable='box')
    r, _ = pearsonr(x, y)
    ax.text(0.97, 0.05, f'$r = {r:.2f}$', transform=ax.transAxes,
            fontsize=10, ha='right', va='bottom',
            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='0.8',
                      alpha=0.9))

# Top colorbars
cax1 = fig2.add_axes([0.18, 0.994, 0.26, 0.012])
cb1 = fig2.colorbar(sc_ov_ref, cax=cax1, orientation='horizontal')
cb1.set_label('Cross-layer overlap', fontsize=17, labelpad=4)
cb1.ax.tick_params(labelsize=14.5)
cb1.ax.xaxis.set_ticks_position('top')
cb1.ax.xaxis.set_label_position('top')

cax2 = fig2.add_axes([0.56, 0.994, 0.26, 0.012])
cb2 = fig2.colorbar(sc_cl_ref, cax=cax2, orientation='horizontal')
cb2.set_label('Clustering coeff.', fontsize=17, labelpad=4)
cb2.ax.tick_params(labelsize=14.5)
cb2.ax.xaxis.set_ticks_position('top')
cb2.ax.xaxis.set_label_position('top')

# ---- Row 2: semantic divergence + twin-axis ----
for ci, (net_name, (hd0, hd1, s0, s1, ov, cl)) in enumerate(chambers):
    col_off = ci * 2
    eps = 1e-6

    ax = fig2.add_subplot(gs2[1, col_off])
    axes2.append(ax)
    ax.minorticks_on()
    common = (hd0 > eps) & (hd1 > eps)
    dh = (hd1[common] - hd0[common]) / (hd1[common] + hd0[common] + eps)
    ds = (s1[common]  - s0[common])  / (s1[common]  + s0[common]  + eps)
    ov_c = ov[common]

    ax.hexbin(dh, ds, gridsize=36, cmap='inferno', mincnt=1,
              linewidths=0.15, zorder=1, rasterized=True)
    ax.scatter(dh, ds, c=ov_c, cmap='RdYlBu_r', s=12, alpha=0.55,
               edgecolors='none', zorder=2, rasterized=True,
               norm=Normalize(vmin=0,
                              vmax=max(0.01,
                                      np.percentile(ov_c[ov_c > 0], 95)
                                      if np.any(ov_c > 0) else 1)))
    ax.axhline(0, color='grey', ls='-', lw=0.6, alpha=0.5)
    ax.axvline(0, color='grey', ls='-', lw=0.6, alpha=0.5)
    ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel(r'Hyperdeg. divergence $\Delta_D$', fontsize=20)
    ax.set_ylabel(r'Strength divergence $\Delta_S$', fontsize=20)
    ax.set_aspect('equal', adjustable='box')
    ax.text(-0.95, 0.92, 'Committee\nspecialist', fontsize=7.5, color=SLATE,
            fontstyle='italic', va='top', ha='left', alpha=0.7)
    ax.text(0.95, -0.92, 'Bill\nactivist', fontsize=7.5, color=SLATE,
            fontstyle='italic', va='bottom', ha='right', alpha=0.7)
    ax.text(0.95, 0.92, 'Bill\ndominated', fontsize=7.5, color=SLATE,
            fontstyle='italic', va='top', ha='right', alpha=0.7)
    ax.text(-0.95, -0.92, 'Committee\ndominated', fontsize=7.5, color=SLATE,
            fontstyle='italic', va='bottom', ha='left', alpha=0.7)
    ax.text(0.03, 0.02, net_name, transform=ax.transAxes,
            fontsize=10, fontweight='bold', va='bottom', ha='left',
            bbox=dict(boxstyle='round,pad=0.15', fc='white',
                      ec='0.85', alpha=0.9))

    ax_l = fig2.add_subplot(gs2[1, col_off + 1])
    axes2.append(ax_l)
    ax_l.minorticks_on()
    hd_total = hd0 + hd1
    rank = np.argsort(-hd_total)
    rk_ov = ov[rank]
    rk_cl = cl[rank]
    x_idx = np.arange(1, len(rank) + 1)

    win = max(5, int(len(rank) * 0.04))

    def smooth(a, w):
        if w <= 1 or len(a) < w:
            return a
        kernel = np.ones(w) / w
        return np.convolve(a, kernel, mode='same')

    ax_l.scatter(x_idx, rk_ov, c=TEAL, s=12, alpha=0.30,
                 edgecolors='none', zorder=2, label='_nolegend_',
                 rasterized=True)
    ax_l.plot(x_idx, smooth(rk_ov, win), color=TEAL, lw=2.0, zorder=3,
              label='Overlap (left axis)')
    ax_l.set_xlabel(r'Legislator (ranked by hyperdegree)', fontsize=16)
    ax_l.set_ylabel('Cross-layer overlap', color=TEAL, fontsize=16)
    ax_l.set_box_aspect(1)
    ax_l.ticklabel_format(style='plain', axis='both')
    ax_l.tick_params(axis='y', colors=TEAL)
    ov_max = max(0.01, np.percentile(rk_ov[rk_ov > 0], 99)
                 if np.any(rk_ov > 0) else 1)
    ax_l.set_ylim(0, ov_max * 1.05)
    ax_l.yaxis.set_major_formatter(FuncFormatter(_hide_zero_tick))

    ax_r = ax_l.twinx()
    ax_r.minorticks_on()
    ax_r.scatter(x_idx, rk_cl, c=AMBER, s=12, alpha=0.30,
                 edgecolors='none', zorder=2, marker='s',
                 label='_nolegend_', rasterized=True)
    ax_r.plot(x_idx, smooth(rk_cl, win), color=AMBER, lw=2.0, ls='--',
              zorder=3, label='Clustering (right axis)')
    ax_r.set_ylabel('Cross-layer clustering coeff.', color=AMBER, fontsize=16)
    ax_r.set_box_aspect(1)
    ax_r.tick_params(axis='y', colors=AMBER)
    cl_max = max(0.01, np.percentile(rk_cl[rk_cl > 0], 99)
                 if np.any(rk_cl > 0) else 1)
    ax_r.set_ylim(0, cl_max * 1.05)
    ax_r.yaxis.set_major_formatter(FuncFormatter(_hide_zero_tick))
    ax_r.tick_params(axis='x', which='both', top=False, bottom=False,
                      labeltop=False)

    if len(rk_ov) > 5 and np.std(rk_ov) > 1e-10 and np.std(rk_cl) > 1e-10:
        rho, _ = pearsonr(rk_ov, rk_cl)
    else:
        rho = float('nan')
    print(f'  {net_name} twin-axis r_ov,cl = {rho:.2f}')

# Panel labels (a)-(h)
for idx, ax_p in enumerate(axes2):
    letter = chr(ord('a') + idx)
    ax_p.text(-0.02, 1.05, f'{letter})', transform=ax_p.transAxes,
              fontsize=22, fontweight='bold', va='bottom', ha='left')

out2 = os.path.join(OUTDIR, 'senate_house_analysis.pdf')
fig2.savefig(out2, dpi=FIG2_SAVE_DPI, bbox_inches='tight', pad_inches=0.35)
plt.close(fig2)
print(out2)

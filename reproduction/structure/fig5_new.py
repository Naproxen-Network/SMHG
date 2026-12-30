"""
Figure 5 – Classical hypergraph models under SMHG measures.

Layout: 2×2, wide landscape.
  (a) Hyperdegree histogram + KDE
  (b) Clustering histogram + KDE
  (c) Strength histogram + KDE
  (d) CCDF of hyperdegree (log-log) + strength CCDF inset

No in-panel legends.
Reads:  data/fig5_data.json.gz
Output: results/model_compare.pdf
"""
import os, json
import gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(SCRIPT_DIR, '..', 'results')
os.makedirs(OUTDIR, exist_ok=True)
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
    'font.size': 14, 'mathtext.fontset': 'stixsans',
    'axes.labelsize': 18, 'axes.titlesize': 15,
    'xtick.labelsize': 15, 'ytick.labelsize': 15,
    'legend.frameon': False, 'legend.handlelength': 1.3,
    'axes.linewidth': 1.2,
    'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
    'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6,
    'xtick.major.size': 5, 'ytick.major.size': 5,
    'xtick.minor.size': 3, 'ytick.minor.size': 3,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'lines.linewidth': 1.8, 'lines.markersize': 7,
    'axes.grid': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

TEAL   = '#0A9396'
AMBER  = '#EE9B00'
PURPLE = '#7B2D8E'
SLATE  = '#37474F'

model_names = ['BA-Hyper', 'WS-Hyper', 'ER-Hyper']
colors_m = {'BA-Hyper': AMBER, 'WS-Hyper': TEAL, 'ER-Hyper': PURPLE}



def _kde(ax, vals, color, bw=0.3):
    v = np.array(vals)
    ax.hist(v, bins=50, density=True, alpha=0.22,
            color=color, edgecolor='white', lw=0.4, zorder=1)
    if len(v) > 5 and np.std(v) > 1e-10:
        try:
            kde = gaussian_kde(v, bw_method=bw)
            xg = np.linspace(max(0, v.min() - 0.1 * np.ptp(v)),
                             v.max() + 0.1 * np.ptp(v), 500)
            ax.plot(xg, kde(xg), color=color, lw=2.0, zorder=3)
            ax.fill_between(xg, kde(xg), alpha=0.10, color=color, zorder=2)
        except Exception:
            pass


data_path = os.path.join(DATA_DIR, 'fig5_data.json.gz')
print(f"[fig5_new] Loading data from {data_path} ...")
with gzip.open(data_path, 'rt', encoding='utf-8') as f:
    data = json.load(f)

fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))

# ═══ (a) Hyperdegree ═══
ax = axes[0, 0]; ax.minorticks_on()
for nm in model_names:
    _kde(ax, data[nm]['hyperdegree']['dist'], colors_m[nm])
ax.set_xlabel('Hyperdegree')
ax.set_ylabel('Density')

# ═══ (b) Clustering ═══
ax = axes[0, 1]; ax.minorticks_on()
for nm in model_names:
    v = np.array(data[nm]['clustering']['dist'])
    _kde(ax, v[v > 0], colors_m[nm])
ax.set_xlabel('Clustering coefficient')
ax.set_ylabel('Density')


# ═══ (c) Strength ═══
ax = axes[1, 0]; ax.minorticks_on()
for nm in model_names:
    _kde(ax, data[nm]['strength']['dist'], colors_m[nm])
ax.set_xlabel('Strength')
ax.set_ylabel('Density')


# ═══ (d) CCDF hyperdegree (log-log) ═══
ax = axes[1, 1]; ax.minorticks_on()
for nm in model_names:
    v = np.sort(np.array(data[nm]['hyperdegree']['dist']))
    ccdf = 1.0 - np.arange(1, len(v) + 1) / len(v)
    m = ccdf > 0
    ax.loglog(v[m], ccdf[m], color=colors_m[nm], lw=2.2, alpha=0.85)
ax.set_xlabel('Hyperdegree')
ax.set_ylabel(r'$P(D > x)$')

ax_ins = ax.inset_axes([0.18, 0.23, 0.45, 0.45])
for nm in model_names:
    v = np.sort(np.array(data[nm]['strength']['dist']))
    ccdf = 1.0 - np.arange(1, len(v) + 1) / len(v)
    m = ccdf > 0
    ax_ins.loglog(v[m], ccdf[m], color=colors_m[nm], lw=1.3, alpha=0.85)
ax_ins.set_xlabel('Strength', fontsize=8)
ax_ins.set_ylabel(r'$P(S > x)$', fontsize=8)
ax_ins.tick_params(labelsize=8)
ax_ins.set_title('Strength CCDF', fontsize=8, fontstyle='italic',
                 color=SLATE)
ax_ins.patch.set_alpha(0.88)


labels = ['(a)', '(b)', '(c)', '(d)']
for ax, lab in zip(axes.flat, labels):
    ax.text(-0.02, 1.05, lab, transform=ax.transAxes,
            fontsize=22, fontweight='bold', va='bottom', ha='left')

fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.12,
                    hspace=0.40, wspace=0.30)
plt.savefig(os.path.join(OUTDIR, 'model_compare.pdf'),
            dpi=300, bbox_inches='tight')
plt.close()
print("[fig5_new] Done -> model_compare.pdf")

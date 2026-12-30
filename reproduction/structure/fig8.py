"""
Figure 8 – Evolution of network parameters as the SMHG grows.

Layout: 2×2, wide landscape.
  (a) Average hyperdegree vs E (confidence band + theory)
  (b) Average clustering vs E  (confidence band)
  (c) Hyperdegree distribution evolution (histogram + KDE)
  (d) Average strength vs E    (confidence band + theory)

No in-panel legends.
Reads:  data/fig8_data.json.gz
Output: results/evolution.pdf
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

DTEAL  = '#005F73'
TEAL   = '#0A9396'
AMBER  = '#EE9B00'
RUST   = '#BB3E03'
PURPLE = '#7B2D8E'
SLATE  = '#37474F'

evo_colors = [TEAL, AMBER, RUST, PURPLE]



data_path = os.path.join(DATA_DIR, 'fig8_data.json.gz')
print(f"[fig8] Loading data from {data_path} ...")
with gzip.open(data_path, 'rt', encoding='utf-8') as f:
    data = json.load(f)

record            = data['record']
deg_dists         = data['deg_dists']
avg_edge_sizes    = data['avg_edge_sizes']
avg_edge_sq_sizes = data['avg_edge_sq_sizes']
params            = data['params']
N, AVG_S, STAGES  = params['N'], params['AVG_S'], params['STAGES']
stages            = np.array(record['stage'])

E_X    = 2.0 / 7.0
theo_d = np.array([s * avg_edge_sizes.get(str(s), AVG_S) / N * E_X
                    for s in stages])
theo_s = np.array([s * avg_edge_sq_sizes.get(str(s), AVG_S**2) / N * E_X
                    for s in stages])

fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))

# ═══ (a) Average hyperdegree ═══
ax = axes[0, 0]; ax.minorticks_on()
avg_d = np.array(record['avg_deg'])
std_d = np.array(record['std_deg'])
ax.fill_between(stages, avg_d - std_d, avg_d + std_d,
                color=RUST, alpha=0.15, zorder=1)
ax.errorbar(stages, avg_d, yerr=std_d, fmt='o-', color=RUST,
            lw=1.8, capsize=4, ms=6, markeredgecolor='white',
            markeredgewidth=0.5, elinewidth=1.2, zorder=3)
ax.plot(stages, theo_d, 'k--', lw=1.8, zorder=2)
ax.set_xlabel(r'Hyperedges per layer $E$')
ax.set_ylabel('Average hyperdegree')

# ═══ (b) Average clustering ═══
ax = axes[0, 1]; ax.minorticks_on()
avg_cc = np.array(record['avg_cc'])
std_cc = np.array(record['std_cc'])
ax.fill_between(stages, avg_cc - std_cc, avg_cc + std_cc,
                color=TEAL, alpha=0.15, zorder=1)
ax.errorbar(stages, avg_cc, yerr=std_cc, fmt='s-', color=TEAL,
            lw=1.8, capsize=4, ms=6, markeredgecolor='white',
            markeredgewidth=0.5, elinewidth=1.2, zorder=3)
ax.set_xlabel(r'Hyperedges per layer $E$')
ax.set_ylabel('Average clustering')

# ═══ (c) Degree distribution evolution ═══
ax = axes[1, 0]; ax.minorticks_on()
for i, stage in enumerate(STAGES):
    dd = np.array([d for d in deg_dists[str(stage)] if d > 0])
    c  = evo_colors[i % len(evo_colors)]
    ax.hist(dd, bins=35, density=True, alpha=0.18,
            color=c, edgecolor='white', lw=0.3, zorder=1)
    if len(dd) > 5 and np.std(dd) > 1e-10:
        try:
            kde = gaussian_kde(dd, bw_method=0.35)
            xg = np.linspace(max(0, dd.min() - 0.1 * np.ptp(dd)),
                             dd.max() + 0.1 * np.ptp(dd), 400)
            ax.plot(xg, kde(xg), color=c, lw=2.0, zorder=3)
            ax.fill_between(xg, kde(xg), alpha=0.06, color=c, zorder=2)
        except Exception:
            pass
ax.set_xlabel('Hyperdegree')
ax.set_ylabel('Density')

# ═══ (d) Average strength ═══
ax = axes[1, 1]; ax.minorticks_on()
avg_s = np.array(record['avg_str'])
std_s = np.array(record['std_str'])
ax.fill_between(stages, avg_s - std_s, avg_s + std_s,
                color=AMBER, alpha=0.15, zorder=1)
ax.errorbar(stages, avg_s, yerr=std_s, fmt='^-', color=AMBER,
            lw=1.8, capsize=4, ms=6, markeredgecolor='white',
            markeredgewidth=0.5, elinewidth=1.2, zorder=3)
ax.plot(stages, theo_s, 'k--', lw=1.8, zorder=2)
ax.set_xlabel(r'Hyperedges per layer $E$')
ax.set_ylabel('Average strength')

labels = ['(a)', '(b)', '(c)', '(d)']
for ax, lab in zip(axes.flat, labels):
    ax.text(-0.02, 1.05, lab, transform=ax.transAxes,
            fontsize=22, fontweight='bold', va='bottom', ha='left')

fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.12,
                    hspace=0.40, wspace=0.30)
out_path = os.path.join(OUTDIR, 'evolution.pdf')
plt.savefig(out_path, format='pdf', bbox_inches='tight', dpi=300)
plt.close()
print(f"[fig8] Done -> {out_path}")

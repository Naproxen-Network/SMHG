"""
Figure 4 – Theoretical validation: scaling laws + Lyapunov CLT.

Layout: 2×2, wide landscape.
  (a) E[D] vs E scaling  — confidence band + residual inset
  (b) CLT convergence    — histogram + KDE + N(0,1)
  (c) Distribution evolution — histogram + KDE at different E
  (d) E[S] vs E strength — confidence band + residual inset

No in-panel legends.
Reads:  data/fig4_data.json.gz
Output: results/theoretical_validation.pdf
"""
import os, json
import gzip
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm, gaussian_kde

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

clt_colors = {'3': TEAL, '10': AMBER, '50': PURPLE}
evo_colors = [TEAL, AMBER, RUST, PURPLE]



data_path = os.path.join(DATA_DIR, 'fig4_data.json.gz')
print(f"[fig4_new] Loading data from {data_path} ...")
with gzip.open(data_path, 'rt', encoding='utf-8') as f:
    data = json.load(f)

scaling   = data['scaling']
clt_data  = data['clt']
evo_dists = data['evolution']
L_vals    = data['L_vals']
E_show    = data['E_show']

E_vals      = np.array(scaling['E_vals'])
obs_D_means = np.array(scaling['obs_D_means'])
obs_D_stds  = np.array(scaling['obs_D_stds'])
obs_S_means = np.array(scaling['obs_S_means'])
obs_S_stds  = np.array(scaling['obs_S_stds'])
theo_D      = np.array(scaling['theo_D'])
theo_S      = np.array(scaling['theo_S'])

fig, axes = plt.subplots(2, 2, figsize=(12, 5.5))

# ═══ (a) E[D] vs E ═══
ax = axes[0, 0]; ax.minorticks_on()
ax.fill_between(E_vals, obs_D_means - obs_D_stds,
                obs_D_means + obs_D_stds,
                color=TEAL, alpha=0.15, zorder=1)
ax.errorbar(E_vals, obs_D_means, yerr=obs_D_stds, fmt='o',
            color=TEAL, capsize=4, ms=6, markeredgecolor='white',
            markeredgewidth=0.6, elinewidth=1.2, capthick=1.0, zorder=3)
ax.plot(E_vals, theo_D, '-', color=RUST, lw=2.2, zorder=2)
ax.set_xlabel(r'Hyperedges per layer $E$')
ax.set_ylabel('Mean hyperdegree')

ax_res = ax.inset_axes([0.55, 0.12, 0.42, 0.32])
residual = obs_D_means - theo_D
ax_res.bar(E_vals, residual, width=np.diff(E_vals).min() * 0.6,
           color=TEAL, alpha=0.6, edgecolor='white')
ax_res.axhline(0, color='k', lw=0.8)
ax_res.set_ylabel('Residual', fontsize=8)
ax_res.tick_params(labelsize=8)
ax_res.set_title('Obs.\u2009\u2212\u2009Theory', fontsize=8,
                 fontstyle='italic', color=SLATE)

# ═══ (b) Lyapunov CLT ═══
ax = axes[0, 1]; ax.minorticks_on()
for L in L_vals:
    Lk = str(L)
    d  = clt_data[Lk]
    samples = np.array(d['samples'])
    z = (samples - d['theo_mean']) / d['theo_std']
    ax.hist(z, bins=50, density=True, alpha=0.18,
            color=clt_colors[Lk], edgecolor='white', lw=0.3, zorder=1)
    try:
        kde = gaussian_kde(z, bw_method=0.3)
        xg  = np.linspace(-4, 4, 300)
        ax.plot(xg, kde(xg), color=clt_colors[Lk], lw=2.0, zorder=3)
        ax.fill_between(xg, kde(xg), alpha=0.06,
                        color=clt_colors[Lk], zorder=2)
    except Exception:
        pass
xg = np.linspace(-4, 4, 300)
ax.plot(xg, norm.pdf(xg), 'k--', lw=2.0, zorder=4)
ax.set_xlabel('Standardised aggregate hyperdegree')
ax.set_ylabel('Density')


# ═══ (c) Distribution evolution ═══
ax = axes[1, 0]; ax.minorticks_on()
for i, E in enumerate(E_show):
    vals = np.array(evo_dists[str(E)])
    c = evo_colors[i % len(evo_colors)]
    ax.hist(vals, bins=45, density=True, alpha=0.18,
            color=c, edgecolor='white', lw=0.3, zorder=1)
    if np.std(vals) > 1e-10:
        try:
            kde = gaussian_kde(vals, bw_method=0.3)
            xg = np.linspace(max(0, vals.min() - 0.5),
                             vals.max() + 0.5, 400)
            ax.plot(xg, kde(xg), color=c, lw=2.0, zorder=3)
            ax.fill_between(xg, kde(xg), alpha=0.06, color=c, zorder=2)
        except Exception:
            pass
ax.set_xlabel('Hyperdegree')
ax.set_ylabel('Density')


# ═══ (d) E[S] vs E ═══
ax = axes[1, 1]; ax.minorticks_on()
ax.fill_between(E_vals, obs_S_means - obs_S_stds,
                obs_S_means + obs_S_stds,
                color=AMBER, alpha=0.15, zorder=1)
ax.errorbar(E_vals, obs_S_means, yerr=obs_S_stds, fmt='s',
            color=AMBER, capsize=4, ms=6, markeredgecolor='white',
            markeredgewidth=0.6, elinewidth=1.2, capthick=1.0, zorder=3)
ax.plot(E_vals, theo_S, '-', color=RUST, lw=2.2, zorder=2)
ax.set_xlabel(r'Hyperedges per layer $E$')
ax.set_ylabel('Mean strength')

ax_res = ax.inset_axes([0.55, 0.12, 0.42, 0.32])
residual_s = obs_S_means - theo_S
ax_res.bar(E_vals, residual_s, width=np.diff(E_vals).min() * 0.6,
           color=AMBER, alpha=0.6, edgecolor='white')
ax_res.axhline(0, color='k', lw=0.8)
ax_res.set_ylabel('Residual', fontsize=8)
ax_res.tick_params(labelsize=8)
ax_res.set_title('Obs.\u2009\u2212\u2009Theory', fontsize=8,
                 fontstyle='italic', color=SLATE)


labels = ['(a)', '(b)', '(c)', '(d)']
for ax, lab in zip(axes.flat, labels):
    ax.text(-0.02, 1.05, lab, transform=ax.transAxes,
            fontsize=22, fontweight='bold', va='bottom', ha='left')

fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.12,
                    hspace=0.55, wspace=0.30)
plt.savefig(os.path.join(OUTDIR, 'theoretical_validation.pdf'),
            dpi=300, bbox_inches='tight')
plt.close()
print("[fig4_new] Done -> theoretical_validation.pdf")

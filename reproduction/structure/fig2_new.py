"""
Figures 2-3 (merged) – Measure characterisation + Weight sensitivity.

Layout: 2 rows × 4 columns, wide landscape.
  Row 0 (fig 2):  Hyperdegree | Strength | Overlap | Clustering
  Row 1 (fig 3):  Hyperdeg by weight | Strength by weight
                  | Calib. mean | Calib. std

No in-panel legends.  Reads: fig2_data.json.gz, fig3_data.json.gz
Output: results/measure_characterisation.pdf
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
LTEAL  = '#94D2BD'
AMBER  = '#EE9B00'
RUST   = '#BB3E03'
PURPLE = '#7B2D8E'
SLATE  = '#37474F'

W_COL = {
    'Beta(2,5)':     TEAL,
    'Exp(1)':        AMBER,
    'Uniform(0,1)':  PURPLE,
    'Beta(0.5,0.5)': RUST,
}



def _kde(ax, vals, color, bw=0.3):
    v = np.array(vals)
    ax.hist(v, bins=50, density=True, alpha=0.22,
            color=color, edgecolor='white', lw=0.4, zorder=1)
    if len(v) > 5 and np.std(v) > 1e-10:
        try:
            kde = gaussian_kde(v, bw_method=bw)
            xg = np.linspace(v.min() - 0.1 * np.ptp(v),
                             v.max() + 0.1 * np.ptp(v), 500)
            ax.plot(xg, kde(xg), color=color, lw=2.0, zorder=3)
            ax.fill_between(xg, kde(xg), alpha=0.12, color=color, zorder=2)
        except Exception:
            pass


# ── Data ──────────────────────────────────────────────────────
print("[fig2_new] Loading fig2 + fig3 data ...")
with gzip.open(os.path.join(DATA_DIR, 'fig2_data.json.gz'), 'rt', encoding='utf-8') as f:
    d2 = json.load(f)
with gzip.open(os.path.join(DATA_DIR, 'fig3_data.json.gz'), 'rt', encoding='utf-8') as f:
    d3_rec = json.load(f)

hd_w, str_w, st = {}, {}, {}
for r in d3_rec:
    nm = r['label']
    hd_w[nm]  = np.array(r['hd_dist'])
    str_w[nm] = np.array(r['st_dist'])
    st[nm] = {k: r[k] for k in r if k not in ('label', 'hd_dist', 'st_dist')}

# ── Figure ────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(18, 7))

# ═══ Row 0: measure distributions ═══
measures  = ['hyperdegree', 'strength', 'overlap', 'clustering']
xlabs_r0  = ['Hyperdegree', 'Strength', 'Overlap', 'Clustering coeff.']

for i, (meas, xlab) in enumerate(zip(measures, xlabs_r0)):
    rec = d2[meas]
    vals = np.array(rec['dist'])
    ax = axes[0, i]; ax.minorticks_on()

    _kde(ax, vals, DTEAL)
    if rec['theo_mean'] is not None:
        ax.axvline(rec['theo_mean'], color=RUST, ls='--', lw=2.0, zorder=4)
    ax.axvline(rec['obs_mean'], color=AMBER, ls=':', lw=2.0, zorder=4)

    ax.set_xlabel(xlab)
    if i == 0:
        ax.set_ylabel('Density')


# ═══ Row 1: weight sensitivity ═══
# (e) Hyperdeg by weight
ax = axes[1, 0]; ax.minorticks_on()
for nm, vals in hd_w.items():
    _kde(ax, vals, W_COL[nm])
ax.set_xlabel('Hyperdegree'); ax.set_ylabel('Density')


# (f) Strength by weight
ax = axes[1, 1]; ax.minorticks_on()
for nm, vals in str_w.items():
    _kde(ax, vals, W_COL[nm])
ax.set_xlabel('Strength')

# (g) Calibration mean
ax = axes[1, 2]; ax.minorticks_on()
dns = list(st.keys())
tm = [st[n]['hd_mean_theo'] for n in dns]
om = [st[n]['hd_mean_obs']  for n in dns]
os_ = [st[n]['hd_std_obs']  for n in dns]
av = tm + om;  lo, hi = min(av) * 0.85, max(av) * 1.15
ax.fill_between([lo, hi], [lo, hi], [lo * 0.95, hi * 0.95],
                color='grey', alpha=0.08, zorder=0)
ax.plot([lo, hi], [lo, hi], 'k--', lw=1.0, alpha=0.4, zorder=1)
for j, nm in enumerate(dns):
    ax.errorbar(tm[j], om[j], yerr=os_[j], fmt='o', ms=11,
                color=W_COL[nm], capsize=5, capthick=1.5,
                elinewidth=1.5, markeredgecolor='white',
                markeredgewidth=1.5, zorder=3)
ax.set_xlabel(r'Theoretical $\mathbb{E}[D]$')
ax.set_ylabel(r'Observed $\bar{D}$')
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)


# (h) Calibration std
ax = axes[1, 3]; ax.minorticks_on()
ts = [st[n]['hd_std_theo'] for n in dns]
od = [st[n]['hd_std_obs']  for n in dns]
avs = ts + od;  los, his = min(avs) * 0.85, max(avs) * 1.15
ax.fill_between([los, his], [los, his], [los * 0.95, his * 0.95],
                color='grey', alpha=0.08, zorder=0)
ax.plot([los, his], [los, his], 'k--', lw=1.0, alpha=0.4, zorder=1)
for j, nm in enumerate(dns):
    ax.scatter(ts[j], od[j], s=140, c=W_COL[nm],
               edgecolors='white', linewidths=1.5, zorder=3)
ax.set_xlabel(r'Theoretical $\sigma_D$')
ax.set_ylabel(r'Observed std($D$)')
ax.set_xlim(los, his); ax.set_ylim(los, his)


labels = ['(a)', '(b)', '(c)', '(d)', '(e)', '(f)', '(g)', '(h)']
for ax, lab in zip(axes.flat, labels):
    ax.text(-0.02, 1.05, lab, transform=ax.transAxes,
            fontsize=22, fontweight='bold', va='bottom', ha='left')

fig.subplots_adjust(left=0.05, right=0.97, top=0.94, bottom=0.10,
                    hspace=0.35, wspace=0.30)
plt.savefig(os.path.join(OUTDIR, 'measure_characterisation.pdf'),
            dpi=300, bbox_inches='tight')
plt.close()
print("[fig2_new] Done -> measure_characterisation.pdf")

"""
Figure SI – Threshold-based group contagion dynamics.

The six-network panel is split into two independent 2x3 figures:
  - dynamics_real.pdf      : real / empirically calibrated networks
                             (U.S. Senate, U.S. House, synthetic SMHG)
  - dynamics_classical.pdf : classical hypergraph architectures
                             (BA, WS, ER)
Each figure has the same internal layout:
  Row 0: prevalence ρ*(β) for PW / SL / ML / SMHG
  Row 1: time series ρ(t) at β ≈ β_c^SMHG

Output:  results/dynamics_real.pdf
         results/dynamics_classical.pdf
         results/dynamics_thresholds.tex

Reads:   data/dynamics_data.json
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(SCRIPT_DIR, '..', 'results')
os.makedirs(OUTDIR, exist_ok=True)
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica Neue', 'DejaVu Sans'],
    'font.size': 16, 'mathtext.fontset': 'stixsans',
    'axes.labelsize': 28, 'axes.titlesize': 22,
    'xtick.labelsize': 22, 'ytick.labelsize': 22,
    'legend.frameon': False, 'legend.handlelength': 1.3,
    'axes.linewidth': 1.0,
    'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5,
    'xtick.major.size': 4, 'ytick.major.size': 4,
    'xtick.minor.size': 2.5, 'ytick.minor.size': 2.5,
    'xtick.direction': 'in', 'ytick.direction': 'in',
    'xtick.top': True, 'ytick.right': True,
    'xtick.minor.visible': True, 'ytick.minor.visible': True,
    'lines.linewidth': 1.6, 'lines.markersize': 5,
    'axes.grid': False,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

COL = {'PW': '#BB3E03', 'SL': '#EE9B00', 'ML': '#1565C0', 'SM': '#0A9396'}
MK  = {'PW': 'o', 'SL': 's', 'ML': '^', 'SM': 'D'}
SLATE = '#37474F'

data_path = os.path.join(DATA_DIR, 'dynamics_data.json')
print(f"[fig_dynamics] Loading data from {data_path} ...")
with open(data_path, 'r', encoding='utf-8') as f:
    raw = json.load(f)

fig_a_indices = raw['fig_a_indices']
fig_b_indices = raw['fig_b_indices']
fig_mx_indices = raw.get('fig_multiplex_indices')

results = []
for entry in raw['results']:
    name = entry['name']
    d = entry['data']
    results.append((name, {
        'betas':       np.array(d['betas']),
        'N': d['N'], 'T': d['T'], 'beta_c': d['beta_c'],
        'prev_pw':     np.array(d['prev_pw']),
        'prev_sl':     np.array(d['prev_sl']),
        'prev_ml':     np.array(d['prev_ml']),
        'prev_sm_mu':  np.array(d['prev_sm_mu']),
        'prev_sm_sig': np.array(d['prev_sm_sig']),
        'ts_pw':       np.array(d['ts_pw']),
        'ts_sl':       np.array(d['ts_sl']),
        'ts_ml':       np.array(d['ts_ml']),
        'ts_sm_mean':  np.array(d['ts_sm_mean']),
        'ts_sm_lo':    np.array(d['ts_sm_lo']),
        'ts_sm_hi':    np.array(d['ts_sm_hi']),
        'thr':         d['thr'],
    }))

subset_a = [results[i] for i in fig_a_indices]
subset_b = [results[i] for i in fig_b_indices]
subset_mx = ([results[i] for i in fig_mx_indices]
             if fig_mx_indices is not None else None)


def _plot_subset(subset, outpath, title):
    """Render a 2x3 figure: row 0 = ρ*(β), row 1 = near-critical ρ(t)."""
    print(f"[fig_dynamics] Plotting 2×3 figure -> {outpath} ({title})")
    fig, axes = plt.subplots(2, 3, figsize=(20, 11.5))
    for ni, (net_name, res) in enumerate(subset):
        # -- Prevalence curve --
        ax = axes[0, ni]; ax.minorticks_on()
        bs = res['betas']
        for k in ['PW', 'SL', 'ML']:
            ax.plot(bs, res[f'prev_{k.lower()}'], marker=MK[k],
                    c=COL[k], ms=4, lw=1.5,
                    markeredgecolor='white', markeredgewidth=0.3)
        ax.plot(bs, res['prev_sm_mu'], marker=MK['SM'], c=COL['SM'],
                ms=4, lw=1.5, markeredgecolor='white', markeredgewidth=0.3)
        ax.fill_between(
            bs,
            np.clip(res['prev_sm_mu'] - res['prev_sm_sig'], 0, None),
            res['prev_sm_mu'] + res['prev_sm_sig'],
            color=COL['SM'], alpha=0.12, linewidth=0)
        ax.set_xlabel(r'$\beta$')
        if ni == 0:
            ax.set_ylabel(r'Prevalence $\rho^*$')
        ax.set_ylim(bottom=-0.005)
        ax.text(0.96, 0.05, net_name, transform=ax.transAxes,
                fontsize=12, fontstyle='italic', va='bottom', ha='right',
                bbox=dict(boxstyle='round,pad=0.18', fc='white',
                          ec='0.85', alpha=0.92))

        # -- Time series --
        ax = axes[1, ni]; ax.minorticks_on()
        tt = np.arange(res['T'] + 1)
        ax.plot(tt, res['ts_pw'],      c=COL['PW'], lw=1.3)
        ax.plot(tt, res['ts_sl'],      c=COL['SL'], lw=1.3)
        ax.plot(tt, res['ts_ml'],      c=COL['ML'], lw=1.3)
        ax.plot(tt, res['ts_sm_mean'], c=COL['SM'], lw=1.8)
        ax.fill_between(tt, res['ts_sm_lo'], res['ts_sm_hi'],
                        color=COL['SM'], alpha=0.12, linewidth=0)
        ax.set_xlabel(r'$t$')
        if ni == 0:
            ax.set_ylabel(r'$\rho(t)$')
        ax.set_ylim(bottom=-0.003)
        ax.text(0.96, 0.05,
                f'{net_name}  $\\beta={res["beta_c"]:.3f}$',
                transform=ax.transAxes, fontsize=11, fontstyle='italic',
                va='bottom', ha='right',
                bbox=dict(boxstyle='round,pad=0.18', fc='white',
                          ec='0.85', alpha=0.92))

    fig.subplots_adjust(left=0.06, right=0.985, top=0.965, bottom=0.085,
                        hspace=0.30, wspace=0.22)
    fig.savefig(outpath, format='pdf', bbox_inches='tight', dpi=300)
    plt.close(fig)
    print(f"  Saved -> {outpath}")


_plot_subset(
    subset_a,
    os.path.join(OUTDIR, 'dynamics_real.pdf'),
    'real / empirically calibrated networks',
)
_plot_subset(
    subset_b,
    os.path.join(OUTDIR, 'dynamics_classical.pdf'),
    'classical hypergraph architectures',
)

if subset_mx is not None:
    _plot_subset(
        subset_mx,
        os.path.join(OUTDIR, 'dynamics_multiplex.pdf'),
        'multiplex hypergraph benchmarks',
    )

# ── LaTeX threshold table ──
tex_lines = [
    r'\begin{table}[htbp]', r'\centering',
    r'\caption{Estimated epidemic thresholds $\hat{\beta}_c$ '
    r'($\gamma=0.3$, $\theta=0.25$).}',
    r'\label{tab:dynamics_thresholds}',
    r'\begin{tabular}{lcccc}', r'\toprule',
    r'Network & Pairwise & Single-layer HG & Multilayer HG & SMHG \\',
    r'\midrule',
]
for name, res in results:
    t = res['thr']
    tex_lines.append(
        f'{name} & {t["PW"]:.4f} & {t["SL"]:.4f} '
        f'& {t["ML"]:.4f} & {t["SM"]:.4f} \\\\')
tex_lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
tex_path = os.path.join(OUTDIR, 'dynamics_thresholds.tex')
with open(tex_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(tex_lines))
print(f"  Saved -> {tex_path}")
print("\n[fig_dynamics] Done.")

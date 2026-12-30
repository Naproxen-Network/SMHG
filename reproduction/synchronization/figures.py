"""Regenerate phase snapshots, synchronization curves and the S64f,j comparisons."""
import argparse
import csv
import json
from pathlib import Path

from sweep import REFERENCE, MAIN_FOUR, SI_NETWORKS, build_incidence, senate

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
from scipy.spatial import ConvexHull

C_PW   = '#c62828'   # Pairwise (rust)
C_SL   = '#e65100'   # Single-layer HG (amber)
C_ML   = '#1565c0'   # Multilayer HG (blue)
C_SM   = '#00695c'   # SMHG (teal)
C_SM_F = '#80cbc4'   # SMHG fill
SLATE  = '#37474F'

cmap_phase = mcolors.LinearSegmentedColormap.from_list(
    'phase_nc',
    ['#2b1b6f', '#2f80ed', '#00a6a6', '#3bb273',
     '#f2c14e', '#f78154', '#b5179e', '#2b1b6f'],
    N=256)

REP_COLORS = {'PW': C_PW, 'SL': C_SL, 'ML': C_ML, 'SMHG': C_SM}
REP_LABEL  = {'PW': 'Pairwise', 'SL': 'Single-layer HG',
              'ML': 'Multilayer HG', 'SMHG': 'SMHG'}
REP_MARKER = {'PW': 'o', 'SL': 's', 'ML': '^', 'SMHG': 'D'}

MAIN_FOUR_SHORT = {
    'U.S. Senate':       'Senate',
    'Web of Life':       'Web of Life',
    'HCP Brain':         'HCP Brain',
    'London Transport':  'London Transport',
}


def kuramoto_hg_phases(B, inv_sizes, n, K, T=10.0, dt=0.05,
                       weight_dist=None, weight_params=None, seed=0):
    rng = np.random.RandomState(seed)
    M = B.shape[1]
    annealed = weight_dist is not None and weight_params is not None
    if not annealed:
        w = np.ones(M)
    theta = rng.uniform(0, 2 * np.pi, n)
    omega = rng.standard_normal(n) * 0.5
    ns = int(T / dt)
    B_csr = B.tocsr()
    B_T = B.T.tocsr()
    he_deg = np.array(B_csr.dot(np.ones(M))).ravel()
    he_deg_safe = np.maximum(he_deg, 1.0)
    order = np.empty(ns)
    for t in range(ns):
        order[t] = np.abs(np.mean(np.exp(1j * theta)))
        if annealed:
            w = rng.beta(*weight_params, size=M)
        sin_th, cos_th = np.sin(theta), np.cos(theta)
        edge_sin = np.array(B_T.dot(sin_th)).ravel()
        edge_cos = np.array(B_T.dot(cos_th)).ravel()
        eff = w * inv_sizes
        node_sin = np.array(B_csr.dot(edge_sin * eff)).ravel()
        node_cos = np.array(B_csr.dot(edge_cos * eff)).ravel()
        coupling = node_sin * cos_th - node_cos * sin_th
        theta += dt * (omega + K * coupling / he_deg_safe)
    return order, theta % (2 * np.pi)


def case_study_phase_snapshots(smhg, K_values, T=10.0, dt=0.05, seed=42):
    N = smhg.n
    B_full, sz_full = build_incidence(smhg.hyperedges, N)
    inv_full = 1.0 / np.maximum(sz_full, 1.0)
    wd, wp = smhg.weight_dist, smhg.weight_params
    snapshots, rs = [], []
    for K in K_values:
        order, theta = kuramoto_hg_phases(
            B_full, inv_full, N, K, T, dt,
            weight_dist=wd, weight_params=wp, seed=seed)
        tail = max(5, int(0.25 * T / dt))
        snapshots.append(theta)
        rs.append(float(order[-tail:].mean()))
        print(f'    Senate snapshot K={K:.2f}: r*={rs[-1]:.3f}')
    return snapshots, rs


def spring_layout(he_dict, n, seed=42, iterations=200):
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(n))
    edge_w = {}
    for a in he_dict:
        for e in he_dict[a]:
            m = list(e)
            if len(m) < 2:
                continue
            w = 1.0 / (len(m) - 1)
            for i in range(len(m)):
                for j in range(i + 1, len(m)):
                    a_, b_ = m[i], m[j]
                    if a_ > b_:
                        a_, b_ = b_, a_
                    edge_w[(a_, b_)] = edge_w.get((a_, b_), 0.0) + w
    for (a_, b_), w in edge_w.items():
        G.add_edge(a_, b_, weight=w)
    pos_dict = nx.spring_layout(G, seed=seed, iterations=iterations,
                                k=1.6 / np.sqrt(max(n, 1)),
                                weight='weight')
    pos = np.zeros((n, 2))
    for i in range(n):
        pos[i] = pos_dict.get(i, (0.0, 0.0))
    pos -= pos.mean(0)
    spread_x = np.percentile(np.abs(pos[:, 0]), 95) + 1e-6
    spread_y = np.percentile(np.abs(pos[:, 1]), 95) + 1e-6
    pos[:, 0] /= spread_x
    pos[:, 1] /= spread_y
    pos = np.clip(pos, -1.10, 1.10)
    return pos


LAYER_BG = ['#e8eaf6', '#fff8e1']
LAYER_LINE = ['#3949ab', '#f9a825']
LAYER_NAMES = ['Committees', 'Bills']


def draw_phase_snapshot(ax, smhg, pos_base, theta, K, r_value,
                         show_layer_labels=True):
    N, L = smhg.n, smhg.L
    dy_step = 1.92
    layer_dy = np.array([li * dy_step for li in range(L)])
    layer_dx = np.linspace(-0.05, 0.05, max(L, 2))[:L]
    color_vals = (theta % (2 * np.pi)) / (2 * np.pi)

    for li in range(L - 1, -1, -1):
        col_bg   = LAYER_BG[li % len(LAYER_BG)]
        col_line = LAYER_LINE[li % len(LAYER_LINE)]
        dy, dx = layer_dy[li], layer_dx[li]
        sc_x, sc_y = 1.46, 1.14
        x = pos_base[:, 0] * sc_x + dx
        y = pos_base[:, 1] * sc_y + dy
        pad_x, pad_y = 0.06, 0.08
        bg_xs = [x.min() - pad_x, x.max() + pad_x,
                 x.max() + pad_x, x.min() - pad_x]
        bg_ys = [y.min() - pad_y, y.min() - pad_y,
                 y.max() + pad_y, y.max() + pad_y]
        ax.fill(bg_xs, bg_ys, color=col_bg, alpha=0.34,
                zorder=li * 10, ec=col_line, lw=0.45)
        edges = smhg.hyperedges[li]
        rng = np.random.RandomState(42 + li * 7)
        n_draw = min(70, len(edges))
        chosen = (rng.choice(len(edges), n_draw, replace=False)
                  if len(edges) > n_draw else np.arange(len(edges)))
        for ei in chosen:
            e = edges[ei]
            if len(e) < 3:
                continue
            pts = np.column_stack([x[list(e)], y[list(e)]])
            try:
                hull = ConvexHull(pts)
                verts = pts[hull.vertices]
                cx, cy = verts.mean(0)
                verts = np.column_stack([
                    cx + 1.08 * (verts[:, 0] - cx),
                    cy + 1.08 * (verts[:, 1] - cy)])
                poly = Polygon(verts, closed=True,
                               fc=col_line, ec=col_line,
                               alpha=0.065, lw=0.25,
                               zorder=li * 10 + 1)
                ax.add_patch(poly)
            except Exception:
                pass
        active = set()
        for e in edges:
            active.update(e)
        active = sorted(active)
        ax.scatter(x[active], y[active], s=52,
                   c=color_vals[active], cmap=cmap_phase,
                   vmin=0, vmax=1,
                   edgecolors='white', linewidths=0.46,
                   zorder=li * 10 + 5, alpha=0.97)
        if show_layer_labels:
            ax.text(x.max() + pad_x + 0.08, np.median(y),
                    LAYER_NAMES[li % len(LAYER_NAMES)],
                    fontsize=11, color=col_line, fontweight='bold',
                    ha='left', va='center', fontstyle='italic',
                    bbox=dict(fc='white', ec=col_line, alpha=0.7,
                              boxstyle='round,pad=0.18', lw=0.5),
                    zorder=li * 10 + 9)

    ax.set_aspect('equal')
    ax.axis('off')
    ax.margins(x=0.0, y=0.0)


# ====================================================================
# Snapshot figure (Senate)
# ====================================================================
def render_snapshot_figure(senate_smhg, results, out):
    print('Computing Senate snapshots ...')
    Kc = results['U.S. Senate']['Kc']
    Kc_pw = Kc["PW"]
    Kc_smhg = Kc["SMHG"]
    K_lo, K_hi = 0.5, max(12.0, 1.4 * Kc_smhg)
    K_snap = [K_lo, max(Kc_pw, 0.6), max(Kc_smhg, Kc_pw + 1.0), K_hi]
    snapshots, snap_rs = case_study_phase_snapshots(
        senate_smhg, K_snap, T=10.0, dt=0.05, seed=42)
    pos_base = spring_layout(senate_smhg.hyperedges, senate_smhg.n,
                              seed=42, iterations=160)

    fig_snap = plt.figure(figsize=(22.0, 5.4), facecolor='white')
    gs_snap = gridspec.GridSpec(1, 4, figure=fig_snap,
                                left=0.012, right=0.995,
                                top=0.965, bottom=0.045,
                                wspace=0.015)
    snap_labels = ['a)', 'b)', 'c)', 'd)']
    snap_axes = []
    for col in range(4):
        ax = fig_snap.add_subplot(gs_snap[0, col])
        draw_phase_snapshot(ax, senate_smhg, pos_base,
                            snapshots[col], K_snap[col], snap_rs[col],
                            show_layer_labels=(col == 0))
        ax.text(-0.02, 1.04, snap_labels[col], transform=ax.transAxes,
                fontsize=22, fontweight='bold', va='bottom', ha='left')
        ax.text(0.03, 0.035, rf'$r^*={snap_rs[col]:.2f}$',
                transform=ax.transAxes, fontsize=12.5,
                color=SLATE, fontweight='bold', va='bottom', ha='left',
                bbox=dict(fc='white', ec='0.82',
                          boxstyle='round,pad=0.25', alpha=0.94))
        snap_axes.append(ax)
    ax_a = snap_axes[0]
    inset = ax_a.inset_axes([0.73, 0.04, 0.22, 0.22],
                            transform=ax_a.transAxes)
    n_wheel = 96
    th = np.linspace(0, 2 * np.pi, n_wheel, endpoint=False)
    inset.scatter(np.cos(th), np.sin(th), c=th / (2 * np.pi),
                  cmap=cmap_phase, s=24, edgecolors='none')
    inset.set_aspect('equal')
    inset.axis('off')
    inset.set_xlim(-1.55, 1.55); inset.set_ylim(-1.55, 1.55)
    inset.text(0, 1.45, r'phase $\theta_i$', fontsize=9.5,
               color=SLATE, fontweight='bold', ha='center', va='bottom')
    out_snap = out/'Fig5.pdf'
    plt.savefig(out_snap, bbox_inches='tight', dpi=260, facecolor='white')
    plt.close(fig_snap)
    print(f'Saved -> {out_snap}')


# ====================================================================
# Quantitative figure (2x4)
# ====================================================================
def _draw_phase_curve(ax, res, name):
    K = np.array(res['couplings'])
    s_sm = np.array(res['s_sm'])
    env  = 1.5 * s_sm
    r_sm = np.array(res['r_sm'])
    ax.fill_between(K,
                    np.clip(r_sm - env, 0, 1),
                    np.clip(r_sm + env, 0, 1),
                    color=C_SM_F, alpha=0.30,
                    label=r'SMHG empirical $\pm1.5\sigma$')
    for key, rep_key, color, marker, lw, ms in [
            ('r_pw', 'PW',   C_PW, 'o', 2.0, 4),
            ('r_sl', 'SL',   C_SL, 's', 2.0, 4),
            ('r_ml', 'ML',   C_ML, '^', 2.0, 4),
            ('r_sm', 'SMHG', C_SM, 'D', 2.7, 5)]:
        ax.plot(K, np.array(res[key]), color=color, lw=lw,
                marker=marker, ms=ms,
                mfc='white' if rep_key != 'SMHG' else color,
                mec=color, mew=1.0,
                label=REP_LABEL[rep_key],
                zorder=5 if rep_key == 'SMHG' else 3)
    ax.axhline(0.3, color='grey', ls=':', lw=0.8, alpha=0.6)
    ax.text(K.max() * 0.985, 0.305, r'$r^*=0.3$',
            fontsize=8.0, color='0.45', ha='right', va='bottom')
    Kc = res['Kc']
    for rep_key in ['PW', 'SL', 'ML', 'SMHG']:
        kv = Kc.get(rep_key)
        if kv is None:
            continue
        ax.axvline(kv, color=REP_COLORS[rep_key],
                   ls='--', lw=1.0, alpha=0.55, zorder=2)
    ax.text(0.03, 0.96, MAIN_FOUR_SHORT[name], transform=ax.transAxes,
            fontsize=11.5, color=SLATE, ha='left', va='top',
            fontweight='bold')
    ax.set_xlabel(r'Coupling $K$', fontsize=20)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(0, K.max() + 0.2)
    ax.tick_params(labelsize=18)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.16, ls=':')


def _draw_time_series(ax, res, name):
    ts_mean = np.array(res['ts_mean'])
    ts_lo = np.array(res['ts_lo'])
    ts_hi = np.array(res['ts_hi'])
    n = len(ts_mean)
    dt = 0.1
    t_axis = np.arange(n) * dt
    start = n // 2

    ax.fill_between(t_axis[start:], ts_lo[start:], ts_hi[start:],
                    color=C_SM_F, alpha=0.28, zorder=2)
    ax.plot(t_axis[start:], ts_mean[start:], color=C_SM, lw=1.9,
            zorder=4)
    ax.text(0.03, 0.96, MAIN_FOUR_SHORT[name], transform=ax.transAxes,
            fontsize=11.5, color=SLATE, ha='left', va='top',
            fontweight='bold')
    ax.set_xlabel('Time', fontsize=20)
    ax.set_ylim(-0.02, 1.05)
    ax.tick_params(labelsize=18)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.16, ls=':')


def render_quantitative_figure(results, out):
    """Show empirical coherence curves and time-dependent 10th–90th percentiles."""
    fig_q = plt.figure(figsize=(20.5, 10.0), facecolor='white')
    gs_q = gridspec.GridSpec(2, 4, figure=fig_q,
                             wspace=0.32, hspace=0.32,
                             left=0.055, right=0.985,
                             top=0.94, bottom=0.15)

    for col, name in enumerate(MAIN_FOUR):
        ax = fig_q.add_subplot(gs_q[0, col])
        _draw_phase_curve(ax, results[name], name)
        if col == 0:
            ax.set_ylabel(r'Order parameter $r^*$', fontsize=20)
        ax.text(-0.02, 1.05, chr(97 + col) + ')',
                transform=ax.transAxes,
                fontsize=22, fontweight='bold', va='bottom', ha='left')

    for col, name in enumerate(MAIN_FOUR):
        ax = fig_q.add_subplot(gs_q[1, col])
        _draw_time_series(ax, results[name], name)
        if col == 0:
            ax.set_ylabel(r'Order parameter $r(t)$', fontsize=20)
        ax.text(-0.02, 1.05, chr(101 + col) + ')',
                transform=ax.transAxes,
                fontsize=22, fontweight='bold', va='bottom', ha='left')

    legend_handles = [
        Line2D([0], [0], color=C_PW, marker='o', mfc='white',
               mec=C_PW, lw=2.0, label=REP_LABEL['PW']),
        Line2D([0], [0], color=C_SL, marker='s', mfc='white',
               mec=C_SL, lw=2.0, label=REP_LABEL['SL']),
        Line2D([0], [0], color=C_ML, marker='^', mfc='white',
               mec=C_ML, lw=2.0, label=REP_LABEL['ML']),
        Line2D([0], [0], color=C_SM, marker='D', mfc=C_SM,
               mec=C_SM, lw=2.7, label=REP_LABEL['SMHG']),
        Patch(facecolor=C_SM_F, edgecolor='none', alpha=0.30,
              label=r'Empirical uncertainty'),

    ]
    leg = fig_q.legend(handles=legend_handles, fontsize=20.4,
                       loc='lower center', bbox_to_anchor=(0.5, 0.018),
                       ncol=len(legend_handles), frameon=True, framealpha=0.96,
                       edgecolor='0.55', facecolor='white',
                       fancybox=True, borderpad=0.42,
                       labelspacing=0.45, handlelength=1.35,
                       columnspacing=0.55, handletextpad=0.35)
    leg.get_frame().set_linewidth(0.9)

    out_q = out/'Fig6.pdf'
    plt.savefig(out_q, bbox_inches='tight', dpi=240, facecolor='white')
    plt.close(fig_q)
    print(f'Saved -> {out_q}')


COLORS = {
    "PW": "#c62828",
    "SL": "#e65100",
    "ML": "#1565c0",
    "SMHG": "#00695c",
}
LABELS = {
    "PW": "Pairwise",
    "SL": "Single-layer HG",
    "ML": "Multilayer HG",
    "SMHG": "SMHG",
}
MARKERS = {"PW": "o", "SL": "s", "ML": "^", "SMHG": "D"}


def render(results, output_path):
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 11,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.2), sharex=True, sharey=True)
    for panel, (ax, result) in enumerate(zip(axes.flat, results)):
        coupling = np.asarray(result["couplings"])
        curves = {
            "PW": np.asarray(result["r_pw"]),
            "SL": np.asarray(result["r_sl"]),
            "ML": np.asarray(result["r_ml"]),
            "SMHG": np.asarray(result["r_sm"]),
        }
        spread = 1.5 * np.asarray(result["s_sm"])
        ax.fill_between(
            coupling,
            np.clip(curves["SMHG"] - spread, 0, 1),
            np.clip(curves["SMHG"] + spread, 0, 1),
            color="#80cbc4",
            alpha=0.30,
            linewidth=0,
        )
        for key in ("PW", "SL", "ML", "SMHG"):
            ax.plot(
                coupling,
                curves[key],
                color=COLORS[key],
                marker=MARKERS[key],
                markevery=3,
                markersize=3.2,
                linewidth=2.0 if key == "SMHG" else 1.45,
                label=LABELS[key],
            )
            kc = result["Kc"].get(key)
            if kc is not None:
                ax.axvline(kc, color=COLORS[key], linestyle="--",
                           linewidth=0.75, alpha=0.45)
        ax.axhline(0.3, color="0.45", linestyle=":", linewidth=0.8)
        ax.set_title(f"{chr(97 + panel)}) {result['name']}")
        ax.set_xlim(0, coupling.max())
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.16, linestyle=":")
    for ax in axes[-1, :]:
        ax.set_xlabel(r"Coupling $K$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Order parameter $r^*$")
    axes[0, 0].legend(frameon=True, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_one(name, res, out_pdf):
    K = np.array(res['couplings'])
    s_sm = np.array(res['s_sm'])
    env = 1.5 * s_sm
    r_pw = np.array(res['r_pw']); r_sl = np.array(res['r_sl'])
    r_ml = np.array(res['r_ml']); r_sm = np.array(res['r_sm'])
    Kc = res['Kc']

    fig = plt.figure(figsize=(5.6, 4.2), facecolor='white')
    ax = fig.add_subplot(1, 1, 1)
    ax.fill_between(K,
                    np.clip(r_sm - env, 0, 1),
                    np.clip(r_sm + env, 0, 1),
                    color=C_SM_F, alpha=0.30,
                    label=r'SMHG empirical $\pm1.5\sigma$')
    for arr, rep_key, color, marker, lw, ms, mfc in [
            (r_pw, 'PW',   C_PW, 'o', 2.0, 4, 'white'),
            (r_sl, 'SL',   C_SL, 's', 2.0, 4, 'white'),
            (r_ml, 'ML',   C_ML, '^', 2.0, 4, 'white'),
            (r_sm, 'SMHG', C_SM, 'D', 2.7, 5, C_SM)]:
        ax.plot(K, arr, color=color, lw=lw, marker=marker, ms=ms,
                mfc=mfc, mec=color, mew=1.0,
                label=REP_LABEL[rep_key],
                zorder=5 if rep_key == 'SMHG' else 3)
    ax.axhline(0.3, color='grey', ls=':', lw=0.8, alpha=0.6)
    ax.text(K.max() * 0.985, 0.305, r'$r^*=0.3$',
            fontsize=10, color='0.45', ha='right', va='bottom')
    for rep_key in ['PW', 'SL', 'ML', 'SMHG']:
        kv = Kc.get(rep_key)
        if kv is None:
            continue
        ax.axvline(kv, color=REP_COLORS[rep_key],
                   ls='--', lw=1.0, alpha=0.55, zorder=2)

    ax.set_xlabel(r'Coupling $K$', fontsize=18)
    ax.set_ylabel(r'Order parameter $r^*$', fontsize=18)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(0, K.max() + 0.2)
    ax.tick_params(labelsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(True, alpha=0.16, ls=':')
    if name in {'IMDB', 'MAG-10'}:
        leg = ax.legend(fontsize=7.8, loc='lower right',
                        bbox_to_anchor=(0.985, 0.025),
                        framealpha=0.90, edgecolor='0.55',
                        borderpad=0.25, labelspacing=0.22,
                        handlelength=1.0, handletextpad=0.35)
    else:
        leg = ax.legend(fontsize=10, loc='lower right',
                        framealpha=0.96, edgecolor='0.55')
    leg.get_frame().set_linewidth(0.9)

    plt.tight_layout()
    plt.savefig(out_pdf, dpi=240, bbox_inches='tight')
    plt.close(fig)



def paired_figure(data, out):
    """S64f plots fixed-coupling coherence changes and S64j plots crossing shifts."""
    with (data/"replicates.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if float(r["dt"]) == .00625]
    rows.sort(key=lambda r: int(r["replicate"]))
    assert len(rows) == 128
    with (data/"crossing_summary.csv").open() as f:
        contrasts = {(float(r["dt"]), r["protocol"]): r for r in csv.DictReader(f)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7, 2.6), layout="constrained")
    for j, (key, color) in enumerate([("delta_r_step", "#2274a5"), ("delta_r_physical", "#008064")]):
        values = 100*np.array([float(r[key]) for r in rows])
        jitter = np.random.default_rng(984+j).uniform(-.21, .21, len(values))
        ax.scatter(j+jitter, values, s=5, color=color, alpha=.48, edgecolors="none")
        ax.plot(j, values.mean(), "D", ms=4.2, mfc="white", mec="#24333d", mew=.8)
    ax.set(xticks=[0,1], xticklabels=["Euler step", "1 time unit"], xlabel="Renewal period",
           ylabel=r"$10^2 \Delta \bar r$", xlim=(-.5,1.5))
    for j, h in enumerate((.1, .025, .0125)):
        for mode, dx, marker, color in [("iid", -.12, "o", "#2274a5"), ("physical", .12, "s", "#ad581e")]:
            row = contrasts[h, mode]
            estimate, lo, hi = [1000*float(row[key]) for key in
                                ("delta_vs_mean", "lower_95_delta", "upper_95_delta")]
            label = "Euler step" if mode == "iid" else "1 time unit"
            bx.errorbar(j+dx, estimate, yerr=[[estimate-lo], [hi-estimate]], color=color,
                        marker=marker, mfc=color if dx < 0 else "white", ms=4, capsize=2,
                        label=label if j == 0 else None)
    bx.set(xticks=[0, 1, 2], xticklabels=["0.1", "0.025", "0.0125"], xlabel=r"Euler step $\Delta t$",
           ylabel=r"$10^3 \Delta K_{0.3}$", xlim=(-.52,2.52), ylim=(-22,22))
    bx.legend(frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(.58, 1.01))
    for letter, panel in zip(("f)", "j)"), (ax, bx)):
        panel.set_title(letter, loc="left", fontweight="bold")
        panel.spines[["top", "right"]].set_visible(False)
        panel.axhline(0, color="#52616b", lw=.6, ls=":", zorder=0)
    fig.savefig(out/"FigS64fj.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REFERENCE,
                        help="Directory containing reference or newly simulated results")
    parser.add_argument("--out", type=Path, default=Path("results/synchronization/figures"))
    parser.add_argument("--only", choices=("main", "supplement", "synthetic", "refinement"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    if args.only in (None, "main", "supplement"):
        results = {r["name"]: r for r in json.loads((args.data/"kuramoto_all.json").read_text())["results"]}
        if args.only in (None, "main"):
            render_snapshot_figure(senate(), results, args.out)
            render_quantitative_figure(results, args.out)
        if args.only in (None, "supplement"):
            for i, name in enumerate(SI_NETWORKS, 50):
                render_one(name, results[name], args.out/f"FigS{i}.pdf")
    if args.only in (None, "synthetic"):
        with plt.rc_context():
            render(json.loads((args.data/"kuramoto_synthetic.json").read_text())["results"],
                   args.out/"FigS8.pdf")
    if args.only in (None, "refinement"):
        paired_figure(args.data, args.out)


if __name__ == "__main__":
    main()

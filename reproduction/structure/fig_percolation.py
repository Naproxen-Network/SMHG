"""Fig. 4. London transport reconstruction and station removal, before the eigenvector control."""
import os
import sys
from collections import deque

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Polygon, FancyArrow
from scipy.spatial import ConvexHull

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
FIG_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'results')
os.makedirs(FIG_DIR, exist_ok=True)

from core.cross_domain_loaders import build_london_transport


# ====================================================================
# Palette
# ====================================================================
LAYER_COLORS = [
    {'node': '#3949ab', 'node_edge': '#1a237e', 'hull': '#7986cb',
     'line': '#5c6bc0', 'bg': '#e8eaf6', 'label': 'Tube'},
    {'node': '#f9a825', 'node_edge': '#f57f17', 'hull': '#fdd835',
     'line': '#fbc02d', 'bg': '#fff8e1', 'label': 'Overground'},
    {'node': '#e91e63', 'node_edge': '#880e4f', 'hull': '#f48fb1',
     'line': '#ec407a', 'bg': '#fce4ec', 'label': 'DLR'},
]

STRATEGY_COLORS = {
    'Degree':       '#c62828',
    'SMHG Overlap': '#00695c',
    'Random':       '#9e9e9e',
}

REMOVED_COLOR = '#9e9e9e'
GCC_GLOW      = '#e53935'


# ====================================================================
# Analysis helpers
# ====================================================================
def compute_degree_pw(he_dict, n):
    deg = np.zeros(n)
    for a in he_dict:
        for e in he_dict[a]:
            for v in e:
                deg[v] += len(e) - 1
    return deg


def compute_overlap_mc(smhg, n_mc=30, seed=42):
    rng = np.random.RandomState(seed)
    accum = np.zeros(smhg.n)
    for _ in range(n_mc):
        w = smhg.sample_all_weights(rng=rng)
        for v in range(smhg.n):
            s, c = 0.0, 0
            for a in range(smhg.L):
                for b in range(a + 1, smhg.L):
                    s += smhg.overlap(v, a, b, w)
                    c += 1
            if c:
                accum[v] += s / c
    return accum / n_mc


def gcc_components(he_dict, n, removed):
    """Return (gcc_size_relative, gcc_node_set). GCC is the largest
    connected component on the residual hypergraph (clique semantics).
    """
    rem = set(removed)
    adj = [set() for _ in range(n)]
    for a in he_dict:
        for e in he_dict[a]:
            act = [v for v in e if v not in rem]
            for i in range(len(act)):
                for j in range(i + 1, len(act)):
                    adj[act[i]].add(act[j])
                    adj[act[j]].add(act[i])

    visited, gcc = set(), set()
    for v in range(n):
        if v in rem or v in visited:
            continue
        q, comp = deque([v]), []
        visited.add(v)
        while q:
            u = q.popleft()
            comp.append(u)
            for w in adj[u]:
                if w not in visited and w not in rem:
                    visited.add(w)
                    q.append(w)
        if len(comp) > len(gcc):
            gcc = set(comp)

    an = n - len(rem)
    rel = len(gcc) / an if an > 0 else 0.0
    return rel, gcc


def measure_gcc(he_dict, n, removed):
    return gcc_components(he_dict, n, removed)[0]


def run_resilience(smhg, k_fracs, n_mc=20, seed=42):
    """Run resilience testing on the given SMHG."""
    N = smhg.n
    deg = compute_degree_pw(smhg.hyperedges, N)
    ov = compute_overlap_mc(smhg, n_mc=n_mc, seed=seed)
    rng = np.random.RandomState(seed)
    rand = rng.permutation(N)
    rankings = {
        'Degree':       np.argsort(-deg),
        'SMHG Overlap': np.argsort(-ov),
        'Random':       rand,
    }
    res = {}
    for sn, rank in rankings.items():
        curve = []
        for kf in k_fracs:
            k = max(1, int(kf * N))
            curve.append(measure_gcc(smhg.hyperedges, N,
                                     set(rank[:k].tolist())))
        res[sn] = curve
    return res, ov, deg, rankings


# ====================================================================
# Spring-based layout (Fruchterman-Reingold, vectorised repulsion)
# ====================================================================
def spring_layout(he_dict, n, seed=42, iterations=200):
    rng = np.random.RandomState(seed)
    pos = rng.uniform(-1, 1, (n, 2))
    k_rep, k_attr, temp = 0.8, 0.015, 0.15
    for it in range(iterations):
        disp = np.zeros((n, 2))
        cooling = temp * (1 - it / iterations)
        for i in range(0, n, max(1, n // 60)):
            diff = pos[i] - pos
            dist = np.sqrt((diff ** 2).sum(1)) + 1e-6
            disp[i] += (diff / dist[:, None] *
                        (k_rep / dist)[:, None]).sum(0)
        for a in he_dict:
            for e in he_dict[a]:
                if len(e) < 2:
                    continue
                c = pos[list(e)].mean(0)
                for v in e:
                    disp[v] += k_attr * (c - pos[v])
        norms = np.sqrt((disp ** 2).sum(1, keepdims=True)) + 1e-6
        pos += cooling * disp / norms * np.minimum(norms, 0.4)
    pos -= pos.mean(0)
    sc = np.abs(pos).max() + 1e-6
    pos /= sc * 0.85
    return pos


# ====================================================================
# Multilayer hypergraph drawing with optional node removals
# ====================================================================
def draw_multilayer_state(ax, smhg, overlap, pos_base,
                          removed_set=None, gcc_set=None,
                          show_layer_labels=True):
    """Draw stacked-layer multilayer hypergraph; mark removed nodes in
    grey, surviving non-GCC nodes by layer colour, GCC nodes with a red
    glow.
    """
    if removed_set is None:
        removed_set = set()
    if gcc_set is None:
        gcc_set = set()

    N, L = smhg.n, smhg.L
    ov_norm = (overlap - overlap.min()) / (
        overlap.max() - overlap.min() + 1e-12)
    sizes = 4 + 55 * ov_norm ** 1.3

    layer_dy = np.linspace(0, 1.3 * L, L)
    layer_dx = np.linspace(-0.15, 0.15, L)

    surviving_set = set(range(N)) - removed_set
    nongcc_set    = surviving_set - gcc_set

    for li in range(L - 1, -1, -1):
        col = LAYER_COLORS[li % len(LAYER_COLORS)]
        dy, dx = layer_dy[li], layer_dx[li]
        sc_l = 0.90 + 0.10 * (li / max(L - 1, 1))
        x = pos_base[:, 0] * sc_l * 3.0 + dx
        y = pos_base[:, 1] * sc_l * 1.5 + dy

        pad = 0.35
        bg_xs = [x.min() - pad, x.max() + pad,
                 x.max() + pad, x.min() - pad]
        bg_ys = [y.min() - pad * 0.6, y.min() - pad * 0.6,
                 y.max() + pad * 0.6, y.max() + pad * 0.6]
        ax.fill(bg_xs, bg_ys, color=col['bg'], alpha=0.30,
                zorder=li * 10, ec=col['line'], lw=0.4, ls='-')

        edges = smhg.hyperedges[li]
        rng = np.random.RandomState(42 + li * 7)
        n_draw = min(50, len(edges))
        chosen = (rng.choice(len(edges), n_draw, replace=False)
                  if len(edges) > n_draw else np.arange(len(edges)))
        for ei in chosen:
            e = edges[ei]
            members_alive = [v for v in e if v not in removed_set]
            if len(members_alive) < 3:
                continue
            pts = np.column_stack([x[members_alive], y[members_alive]])
            try:
                hull = ConvexHull(pts)
                verts = pts[hull.vertices]
                cx, cy = verts.mean(0)
                verts = (cx + 1.12 * (verts[:, 0] - cx),
                         cy + 1.12 * (verts[:, 1] - cy))
                verts = np.column_stack(verts)
                # if hyperedge fully inside GCC -> bright; otherwise dim
                in_gcc = all(v in gcc_set for v in members_alive)
                fc = col['hull']
                alpha = 0.10 if in_gcc else 0.04
                poly = Polygon(verts, closed=True,
                               fc=fc, ec=col['line'],
                               alpha=alpha, lw=0.25,
                               zorder=li * 10 + 1)
                ax.add_patch(poly)
            except Exception:
                pass

        rem_local = [v for v in removed_set if 0 <= v < N]
        if rem_local:
            ax.scatter(x[rem_local], y[rem_local], s=sizes[rem_local] * 1.6,
                       c=REMOVED_COLOR, marker='x',
                       linewidths=1.0,
                       zorder=li * 10 + 2, alpha=0.55)

        nongcc_local = [v for v in nongcc_set]
        if nongcc_local:
            ax.scatter(x[nongcc_local], y[nongcc_local],
                       s=sizes[nongcc_local],
                       c=col['node'], edgecolors=col['node_edge'],
                       linewidths=0.15, zorder=li * 10 + 3,
                       alpha=np.clip(0.20 + 0.45 *
                                     ov_norm[nongcc_local], 0.10, 0.55))

        gcc_local = [v for v in gcc_set]
        if gcc_local:
            tn = np.array(gcc_local)
            ax.scatter(x[tn], y[tn], s=sizes[tn] * 4.0,
                       c=GCC_GLOW, edgecolors='none',
                       zorder=li * 10 + 4, alpha=0.06)
            ax.scatter(x[tn], y[tn], s=sizes[tn] * 1.4,
                       c=col['node'], edgecolors=GCC_GLOW,
                       linewidths=0.55,
                       zorder=li * 10 + 5, alpha=0.92)

        if show_layer_labels:
            ax.text(x.min() - 0.55, np.median(y),
                    col['label'], fontsize=15, color=col['node_edge'],
                    fontweight='bold', ha='right', va='center',
                    fontstyle='italic', zorder=li * 10 + 9,
                    bbox=dict(fc='white', ec=col['line'], alpha=0.95,
                              boxstyle='round,pad=0.2', lw=0.4))

    ax.set_aspect('equal')
    ax.axis('off')


# ====================================================================
# Main figure
# ====================================================================
def main():
    print('Building London Transport multilayer hypergraph ...')
    smhg, info = build_london_transport(seed=42)
    N = smhg.n
    print(f'  N={N}, L={smhg.L}, total edges='
          f'{sum(len(es) for es in smhg.hyperedges.values())}')

    k_fracs = np.array([0.01, 0.02, 0.03, 0.04, 0.05,
                        0.06, 0.07, 0.08, 0.09, 0.10])

    print('  Running resilience test ...')
    res, ov, deg, rankings = run_resilience(smhg, k_fracs,
                                            n_mc=20, seed=42)

    K_VIS = 0.07
    k_vis = max(1, int(K_VIS * N))
    K_VIS_PCT = K_VIS * 100

    rem_deg  = set(rankings['Degree'][:k_vis].tolist())
    rem_smhg = set(rankings['SMHG Overlap'][:k_vis].tolist())

    rel_init, gcc_init = gcc_components(smhg.hyperedges, N, set())
    rel_deg,  gcc_deg  = gcc_components(smhg.hyperedges, N, rem_deg)
    rel_smhg, gcc_smhg = gcc_components(smhg.hyperedges, N, rem_smhg)
    print(f'  GCC sizes (K={K_VIS_PCT:.0f}%): init={rel_init:.3f}, '
          f'Degree={rel_deg:.3f}, SMHG={rel_smhg:.3f}')

    pos_base = spring_layout(smhg.hyperedges, N, seed=42, iterations=180)

    # ----------------------------------------------------------------
    # Layout: 1 row, 4 columns
    # ----------------------------------------------------------------
    print('Generating figure ...')
    fig = plt.figure(figsize=(22, 6.2), facecolor='white')
    gs = gridspec.GridSpec(1, 4, figure=fig,
                           left=0.03, right=0.985,
                           top=0.92, bottom=0.10,
                           wspace=0.18,
                           width_ratios=[1, 1, 1, 1])

    # ---- (a) Initial state ----
    ax_a = fig.add_subplot(gs[0, 0])
    draw_multilayer_state(ax_a, smhg, ov, pos_base,
                          removed_set=set(), gcc_set=gcc_init)

    # ---- (b) Degree strategy ----
    ax_b = fig.add_subplot(gs[0, 1])
    draw_multilayer_state(ax_b, smhg, ov, pos_base,
                          removed_set=rem_deg, gcc_set=gcc_deg)

    # ---- (c) SMHG-Overlap strategy ----
    ax_c = fig.add_subplot(gs[0, 2])
    draw_multilayer_state(ax_c, smhg, ov, pos_base,
                          removed_set=rem_smhg, gcc_set=gcc_smhg)

    # ---- (d) Resilience-testing curve ----
    ax_d = fig.add_subplot(gs[0, 3])
    K_pct_full = k_fracs * 100

    # Restrict the displayed range to K = 1..8% (drop the K = 9, 10 tail).
    K_MAX_PCT = 8
    mask = K_pct_full <= K_MAX_PCT + 0.5
    K_pct = K_pct_full[mask]

    # Filled stripe to emphasise the SMHG advantage over Degree
    ax_d.fill_between(K_pct,
                      np.array(res['SMHG Overlap'])[mask],
                      np.array(res['Degree'])[mask],
                      color=STRATEGY_COLORS['SMHG Overlap'],
                      alpha=0.10, zorder=1, linewidth=0)

    style = {
        'Degree':       dict(ls='-',  lw=2.4, marker='s', mfc='white',
                             mec=STRATEGY_COLORS['Degree'], mew=1.2),
        'SMHG Overlap': dict(ls='-',  lw=2.6, marker='o',
                             mfc=STRATEGY_COLORS['SMHG Overlap'],
                             mec='white', mew=0.8),
        'Random':       dict(ls='--', lw=1.4, marker='', alpha=0.85),
    }
    for sn in ['Random', 'Degree', 'SMHG Overlap']:
        ax_d.plot(K_pct, np.array(res[sn])[mask],
                  color=STRATEGY_COLORS[sn],
                  markersize=6, label=sn,
                  zorder=4 if sn == 'SMHG Overlap' else 3, **style[sn])

    ax_d.axvline(K_VIS_PCT, color='0.65', ls=':', lw=1.0, zorder=1)
    ax_d.text(K_VIS_PCT - 1.15, 1.02, f'snapshots @ K={K_VIS_PCT:.0f}%',
              fontsize=14, color='0.45', ha='center', va='bottom')

    ax_d.annotate(
        f'(b)\n{rel_deg * 100:.0f}%',
        xy=(K_VIS_PCT, rel_deg),
        xytext=(K_VIS_PCT - 1.6, rel_deg + 0.13),
        fontsize=16, color=STRATEGY_COLORS['Degree'], fontweight='bold',
        ha='center',
        arrowprops=dict(arrowstyle='-', color=STRATEGY_COLORS['Degree'],
                        lw=0.9, alpha=0.7))
    ax_d.annotate(
        f'(c)\n{rel_smhg * 100:.0f}%',
        xy=(K_VIS_PCT, rel_smhg),
        xytext=(K_VIS_PCT - 1.6, rel_smhg - 0.15),
        fontsize=16, color=STRATEGY_COLORS['SMHG Overlap'],
        fontweight='bold', ha='center',
        arrowprops=dict(arrowstyle='-',
                        color=STRATEGY_COLORS['SMHG Overlap'],
                        lw=0.9, alpha=0.7))

    ax_d.set_xlabel('Nodes removed $K$ (%)', fontsize=22)
    ax_d.set_ylabel('Relative GCC size', fontsize=22)
    ax_d.set_xlim(0.5, K_MAX_PCT + 0.5)
    ax_d.set_xticks(np.arange(1, K_MAX_PCT + 1, 1))
    ax_d.set_ylim(-0.02, 1.05)
    leg_d = ax_d.legend(fontsize=16, loc='upper right',
                        bbox_to_anchor=(0.98, 0.97),
                        framealpha=0.98,
                        edgecolor='0.85', facecolor='white')
    leg_d.set_zorder(100)
    ax_d.spines['top'].set_visible(False)
    ax_d.spines['right'].set_visible(False)
    ax_d.grid(True, alpha=0.18, ls=':')
    ax_d.tick_params(labelsize=18)

    # ---- Shared legend below all panels for the snapshots ----
    handles_state = [
        plt.Line2D([0], [0], marker='x', color='w',
                   markerfacecolor=REMOVED_COLOR,
                   markeredgecolor=REMOVED_COLOR, markersize=18,
                   markeredgewidth=2.0, label='Removed nodes'),
        plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='#3949ab',
                   markeredgecolor=GCC_GLOW, markersize=18,
                   markeredgewidth=2.0, label='Surviving GCC node'),
        plt.Line2D([0], [0], marker='o', color='w',
                   markerfacecolor='#3949ab',
                   markeredgecolor='#1a237e', markersize=18,
                   markeredgewidth=0.8, alpha=0.5,
                   label='Surviving non-GCC node'),
    ]
    bb = ax_b.get_position()
    fig.legend(handles=handles_state, loc='upper center',
               bbox_to_anchor=(bb.x0 + bb.width / 2, 0.075), ncol=3,
               fontsize=18, frameon=True,
               edgecolor='0.85', framealpha=0.98, facecolor='white')

    # Panel labels at one absolute height across all four axes.
    label_y = max(ax.get_position().y1 for ax in [ax_a, ax_b, ax_c, ax_d]) + 0.015
    for ax_lab, lab in zip([ax_a, ax_b, ax_c, ax_d],
                           ['(a)', '(b)', '(c)', '(d)']):
        bb_lab = ax_lab.get_position()
        fig.text(bb_lab.x0 - 0.006, label_y, lab,
                 fontsize=22, fontweight='bold', va='bottom', ha='left')

    plt.savefig(os.path.join(FIG_DIR, 'percolation.pdf'),
                bbox_inches='tight', dpi=260, facecolor='white')
    plt.close()
    print(f'Saved -> {FIG_DIR}/percolation.pdf')


if __name__ == '__main__':
    main()

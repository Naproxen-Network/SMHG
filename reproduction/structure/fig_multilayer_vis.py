"""Fig. 3. Cross-layer overlap on four domain-inspired networks."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(SCRIPT_DIR))
FIG_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), 'results')
os.makedirs(FIG_DIR, exist_ok=True)

from core.cross_domain_loaders import (
    build_sociopatterns_school, build_web_of_life,
    build_hcp_brain, build_london_transport
)

# ====================================================================
#  Layer colour families
# ====================================================================
LAYER_COLORS = [
    # Layer 1 — indigo / cobalt
    {'node_core': '#3949ab', 'node_rim': '#1a237e',
     'hull_fill': '#9fa8da', 'hull_edge': '#5c6bc0',
     'bg': '#e8eaf6', 'tag_bg': '#c5cae9', 'label': 'Layer 1'},
    # Layer 2 — amber / gold
    {'node_core': '#ffb300', 'node_rim': '#ff6f00',
     'hull_fill': '#ffe082', 'hull_edge': '#ffa000',
     'bg': '#fff8e1', 'tag_bg': '#ffecb3', 'label': 'Layer 2'},
    # Layer 3 — rose / magenta
    {'node_core': '#ec407a', 'node_rim': '#880e4f',
     'hull_fill': '#f48fb1', 'hull_edge': '#d81b60',
     'bg': '#fce4ec', 'tag_bg': '#f8bbd0', 'label': 'Layer 3'},
]

DOMAIN_TITLES = ['(a)', '(b)', '(c)', '(d)']


# ====================================================================
#  Overlap computation (lightweight)
# ====================================================================
def compute_overlap(smhg, n_mc=25, seed=42):
    rng = np.random.RandomState(seed)
    acc = np.zeros(smhg.n)
    for _ in range(n_mc):
        w = smhg.sample_all_weights(rng=rng)
        for v in range(smhg.n):
            s, c = 0.0, 0
            for a in range(smhg.L):
                for b in range(a + 1, smhg.L):
                    s += smhg.overlap(v, a, b, w); c += 1
            if c:
                acc[v] += s / c
    return acc / n_mc


# ====================================================================
#  Force-directed layout (dense, organic)
# ====================================================================
def force_layout(he_dict, n, seed=42, iters=250):
    rng = np.random.RandomState(seed)
    pos = rng.uniform(-1, 1, (n, 2))
    k_rep, k_attr = 0.6, 0.025
    for it in range(iters):
        cool = 0.12 * (1 - it / iters) ** 0.7
        disp = np.zeros_like(pos)
        # Repulsion — sample pairs for speed
        step = max(1, n // 80)
        for i in range(0, n, step):
            diff = pos[i] - pos
            d2 = (diff ** 2).sum(1) + 1e-8
            d = np.sqrt(d2)
            disp[i] += (diff / d[:, None] * (k_rep / d)[:, None]).sum(0)
        # Attraction
        for a in he_dict:
            for e in he_dict[a]:
                if len(e) < 2:
                    continue
                cent = pos[list(e)].mean(0)
                for v in e:
                    disp[v] += k_attr * (cent - pos[v])
        nm = np.sqrt((disp ** 2).sum(1, keepdims=True)) + 1e-8
        pos += cool * disp / nm * np.minimum(nm, 0.35)
    pos -= pos.mean(0)
    pos /= (np.abs(pos).max() + 1e-8)
    return pos


# ====================================================================
#  Drawing one panel
# ====================================================================
def draw_panel(ax, smhg, overlap, seed=42):
    N = smhg.n
    L = smhg.L
    pos = force_layout(smhg.hyperedges, N, seed=seed, iters=200)

    ov_n = (overlap - overlap.min()) / (overlap.max() - overlap.min() + 1e-12)

    # Node sizes: small baseline + strong emphasis on high-overlap
    sizes = 5 + 80 * ov_n ** 1.2

    # Vertical / horizontal offsets per layer
    dy_vals = np.linspace(0, 1.8 * (L - 1), L)
    dx_vals = np.linspace(-0.12, 0.12, L)

    top_k = max(4, N // 40)
    top_set = set(np.argsort(-overlap)[:top_k])
    top_list = list(top_set)

    # ---------- back-to-front ----------
    for li in range(L - 1, -1, -1):
        col = LAYER_COLORS[li % len(LAYER_COLORS)]
        dy, dx = dy_vals[li], dx_vals[li]
        sc = 0.88 + 0.12 * (li / max(L - 1, 1))
        x = pos[:, 0] * sc * 3.5 + dx
        y = pos[:, 1] * sc * 2.0 + dy

        # --- Layer background panel ---
        pad_x, pad_y = 0.50, 0.35
        bx = [x.min() - pad_x, x.max() + pad_x,
              x.max() + pad_x, x.min() - pad_x]
        by = [y.min() - pad_y, y.min() - pad_y,
              y.max() + pad_y, y.max() + pad_y]
        ax.fill(bx, by, fc=col['bg'], alpha=0.28,
                ec=col['hull_edge'], lw=0.5, zorder=li * 10)

        # --- Hyperedge hulls (draw many for density) ---
        edges = smhg.hyperedges[li]
        rng_e = np.random.RandomState(seed * 3 + li * 11)
        n_draw = min(70, len(edges))
        sel = (rng_e.choice(len(edges), n_draw, replace=False)
               if len(edges) > n_draw else np.arange(len(edges)))
        for ei in sel:
            e = list(edges[ei])
            pts = np.column_stack([x[e], y[e]])
            if len(pts) < 3:
                # Just draw edges for 2-node hyperedges
                ax.plot(pts[:, 0], pts[:, 1],
                        color=col['hull_edge'], alpha=0.08, lw=0.4,
                        zorder=li * 10 + 1)
                continue
            try:
                hull = ConvexHull(pts)
                v_h = pts[hull.vertices]
                # Inflate slightly for organic bubble
                cx, cy = v_h.mean(0)
                v_h = np.column_stack([
                    cx + 1.15 * (v_h[:, 0] - cx),
                    cy + 1.15 * (v_h[:, 1] - cy)])
                poly = Polygon(v_h, closed=True,
                               fc=col['hull_fill'], ec=col['hull_edge'],
                               alpha=0.07, lw=0.2,
                               zorder=li * 10 + 1)
                ax.add_patch(poly)
            except:
                pass

        # --- Nodes ---
        normal = np.array([v for v in range(N) if v not in top_set])
        if len(normal):
            alphas = np.clip(0.25 + 0.6 * ov_n[normal], 0.15, 0.82)
            ax.scatter(x[normal], y[normal], s=sizes[normal],
                       c=col['node_core'], edgecolors=col['node_rim'],
                       linewidths=0.12, zorder=li * 10 + 3, alpha=alphas)

        # --- Ghost-hub nodes (top overlap) — glow effect ---
        if top_list:
            tn = np.array(top_list)
            # Wide soft glow
            ax.scatter(x[tn], y[tn], s=sizes[tn] * 7,
                       c='#ff1744', edgecolors='none',
                       zorder=li * 10 + 4, alpha=0.08)
            # Medium glow
            ax.scatter(x[tn], y[tn], s=sizes[tn] * 3.5,
                       c='#ff1744', edgecolors='none',
                       zorder=li * 10 + 4, alpha=0.18)
            # Core dot
            ax.scatter(x[tn], y[tn], s=sizes[tn] * 1.8,
                       c='#ff1744', edgecolors='#b71c1c',
                       linewidths=0.4, zorder=li * 10 + 5, alpha=0.92)

        # --- Layer label ---
        ax.text(x.max() + 0.65, np.median(y), col['label'],
                fontsize=18, color=col['node_rim'],
                fontweight='bold', fontstyle='italic',
                ha='left', va='center', zorder=li * 10 + 9,
                bbox=dict(fc=col['tag_bg'], ec=col['hull_edge'],
                          alpha=0.55, boxstyle='round,pad=0.25', lw=0.5))

    # ---------- Inter-layer dashed lines ----------
    n_lines = min(5, len(top_list))
    for v in top_list[:n_lines]:
        for li in range(L - 1):
            s0 = 0.88 + 0.12 * (li / max(L - 1, 1))
            s1 = 0.88 + 0.12 * ((li + 1) / max(L - 1, 1))
            x0 = pos[v, 0] * s0 * 3.5 + dx_vals[li]
            y0 = pos[v, 1] * s0 * 2.0 + dy_vals[li]
            x1 = pos[v, 0] * s1 * 3.5 + dx_vals[li + 1]
            y1 = pos[v, 1] * s1 * 2.0 + dy_vals[li + 1]
            ax.plot([x0, x1], [y0, y1],
                    color='#d50000', ls=(0, (5, 3)), lw=1.0,
                    alpha=0.45, zorder=L * 10 + 10)

    ax.set_aspect('equal')
    ax.axis('off')


# ====================================================================
#  Main
# ====================================================================
def main():
    print("Building networks for visualization ...")
    builders = [
        build_sociopatterns_school,
        build_web_of_life,
        build_hcp_brain,
        build_london_transport,
    ]
    data = []
    for bld in builders:
        smhg, info = bld(seed=42)
        print(f"  {info['source']}: N={smhg.n}, L={smhg.L}")
        ov = compute_overlap(smhg, n_mc=20, seed=42)
        data.append((smhg, ov, info))

    print("Drawing 2×2 full-page figure ...")
    fig, axes = plt.subplots(2, 2, figsize=(22, 17), facecolor='white')
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.02,
                         hspace=0.06, wspace=0.14)

    for idx, (smhg, ov, info) in enumerate(data):
        r, c = divmod(idx, 2)
        ax = axes[r, c]
        draw_panel(ax, smhg, ov, seed=42 + idx * 3)
        ax.text(-0.02, 1.03, DOMAIN_TITLES[idx], transform=ax.transAxes,
                fontsize=44, fontweight='bold', color='#212121',
                va='bottom', ha='left')

    out = os.path.join(FIG_DIR, 'multilayer_vis.pdf')
    plt.savefig(out, bbox_inches='tight', dpi=300, facecolor='white')
    plt.close()
    print(f"Saved -> {out}")


if __name__ == '__main__':
    main()

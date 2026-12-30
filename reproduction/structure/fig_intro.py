"""
Figure 1 - Network representations used in the Introduction.

The script first writes explicit topology files to code/data/fig_intro/*.txt
and then reads those files back for plotting. This keeps the figure auditable:
nodes, pairwise edges, hyperedges, layer-specific structures, and inter-layer
correspondences are all stored as plain text.

Output:
  results/network_types.pdf
  code/data/fig_intro/*.txt
"""

import os
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(PROJECT_DIR, "results")
DATA_DIR = os.path.join(SCRIPT_DIR, "data", "fig_intro")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


plt.rcParams.update({
    "font.size": 11,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica Neue", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
})


PALETTES = [
    {"node": "#8ecae6", "rim": "#2a83b9", "edge": "#58c79b",
     "bridge": "#e76f51", "hull": "#88d498", "hull_edge": "#2ca25f",
     "bg": "#e8f6ef", "label": "Layer 1"},
    {"node": "#ffd166", "rim": "#b7791f", "edge": "#c89f36",
     "bridge": "#d62828", "hull": "#f6c85f", "hull_edge": "#b7791f",
     "bg": "#fff4d6", "label": "Layer 2"},
    {"node": "#f4a6a6", "rim": "#c0392b", "edge": "#df7d7d",
     "bridge": "#d62828", "hull": "#f2a6a6", "hull_edge": "#c0392b",
     "bg": "#fde7e7", "label": "Layer 3"},
]
COMMUNITY_COLORS = ["#8ecae6", "#f4c2bb", "#b8e0d2", "#cdb4db", "#ffe08a"]
COMMUNITY_RIMS = ["#2a83b9", "#c0392b", "#21867a", "#7b2cbf", "#b7791f"]


# ---------------------------------------------------------------------
# Plain-text topology I/O
# ---------------------------------------------------------------------
def write_positions(path, pos, community):
    with open(path, "w", encoding="utf-8") as f:
        f.write("# node_id x y community_id\n")
        for i, (xy, c) in enumerate(zip(pos, community)):
            f.write(f"{i} {xy[0]:.6f} {xy[1]:.6f} {int(c)}\n")


def write_edges(path, edges, header):
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for i, j in sorted({tuple(sorted((int(i), int(j)))) for i, j in edges}):
            f.write(f"{i} {j}\n")


def write_hyperedges(path, hyperedges, header):
    with open(path, "w", encoding="utf-8") as f:
        f.write(header + "\n")
        for e in hyperedges:
            f.write(" ".join(str(int(v)) for v in e) + "\n")


def read_positions(path):
    data = np.loadtxt(path, comments="#")
    ids = data[:, 0].astype(int)
    pos = data[:, 1:3]
    community = data[:, 3].astype(int)
    order = np.argsort(ids)
    return pos[order], community[order]


def read_edges(path):
    edges = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            i, j = [int(x) for x in line.split()[:2]]
            edges.append((i, j))
    return edges


def read_hyperedges(path):
    hyperedges = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            hyperedges.append([int(x) for x in line.split()])
    return hyperedges


# ---------------------------------------------------------------------
# Deterministic topology generation
# ---------------------------------------------------------------------
def generate_positions(n_nodes=240, n_communities=5, seed=21):
    """Custom clustered layout, avoiding a graph-layout library."""
    rng = np.random.default_rng(seed)
    counts = np.array([58, 52, 48, 44, 38])
    counts[-1] += n_nodes - counts.sum()

    centers = np.array([
        [-1.35, -0.35],
        [-0.40,  0.68],
        [ 0.66,  0.48],
        [ 1.25, -0.35],
        [-0.08, -0.92],
    ])

    pos = np.zeros((n_nodes, 2))
    community = np.zeros(n_nodes, dtype=int)
    cursor = 0
    for c, count in enumerate(counts):
        angle = -0.55 + 0.28 * c
        rot = np.array([[np.cos(angle), -np.sin(angle)],
                        [np.sin(angle),  np.cos(angle)]])
        scale = np.diag([0.25 + 0.03 * rng.random(),
                         0.17 + 0.02 * rng.random()])
        cloud = rng.normal(size=(count, 2)) @ scale @ rot.T
        ids = np.arange(cursor, cursor + count)
        pos[ids] = centers[c] + cloud
        community[ids] = c
        cursor += count

    pos -= pos.mean(axis=0)
    pos /= np.max(np.abs(pos)) + 1e-12
    return pos, community


def generate_pairwise_edges(community, seed=22, p_in=0.115, p_out=0.018):
    rng = np.random.default_rng(seed)
    n = len(community)
    intra, inter = [], []
    for i, j in combinations(range(n), 2):
        same = community[i] == community[j]
        if same and rng.random() < p_in:
            intra.append((i, j))
        elif (not same) and rng.random() < p_out:
            inter.append((i, j))
    return intra, inter


def generate_hyperedges(community, seed=23, n_per_community=18, n_bridge=28):
    rng = np.random.default_rng(seed)
    hyperedges = []
    for c in np.unique(community):
        members = np.where(community == c)[0]
        for _ in range(n_per_community):
            size = int(rng.choice([5, 6, 7, 8, 9, 10],
                                  p=[0.12, 0.18, 0.24, 0.22, 0.16, 0.08]))
            hyperedges.append(sorted(rng.choice(members, size=size,
                                                replace=False).tolist()))

    communities = np.unique(community)
    for _ in range(n_bridge):
        c1, c2 = rng.choice(communities, size=2, replace=False)
        m1 = np.where(community == c1)[0]
        m2 = np.where(community == c2)[0]
        k1 = int(rng.choice([2, 3, 4]))
        k2 = int(rng.choice([2, 3, 4]))
        e = np.r_[rng.choice(m1, size=k1, replace=False),
                  rng.choice(m2, size=k2, replace=False)]
        hyperedges.append(sorted(e.tolist()))
    return hyperedges


def perturb_hyperedges(hyperedges, community, seed, keep=0.72):
    rng = np.random.default_rng(seed)
    out = []
    n = len(community)
    for e in hyperedges:
        if rng.random() > keep:
            continue
        ne = list(e)
        if len(ne) > 5 and rng.random() < 0.35:
            ne.pop(int(rng.integers(len(ne))))
        if rng.random() < 0.35:
            c = community[ne[0]]
            members = np.where(community == c)[0]
            cand = int(rng.choice(members))
            if cand not in ne:
                ne.append(cand)
        if rng.random() < 0.12:
            cand = int(rng.integers(n))
            if cand not in ne:
                ne.append(cand)
        out.append(sorted(ne))
    return out


def write_all_topologies():
    pos, community = generate_positions()
    intra, inter = generate_pairwise_edges(community)
    hyperedges = generate_hyperedges(community)

    write_positions(os.path.join(DATA_DIR, "positions.txt"), pos, community)
    write_edges(os.path.join(DATA_DIR, "panel_a_intra_edges.txt"), intra,
                "# i j  (Panel a -- intra-community pairwise edges)")
    write_edges(os.path.join(DATA_DIR, "panel_a_inter_edges.txt"), inter,
                "# i j  (Panel a -- inter-community pairwise edges)")
    write_hyperedges(os.path.join(DATA_DIR, "panel_b_hyperedges.txt"),
                     hyperedges,
                     "# v1 v2 v3 ...  (Panel b -- single-layer hyperedges)")

    for li, seed in enumerate([31, 32], start=1):
        lintra, linter = generate_pairwise_edges(
            community, seed=seed, p_in=0.09 + 0.02 * li, p_out=0.012)
        write_edges(os.path.join(DATA_DIR, f"panel_c_layer{li}_intra.txt"),
                    lintra, f"# i j  (Panel c -- layer {li} intra edges)")
        write_edges(os.path.join(DATA_DIR, f"panel_c_layer{li}_inter.txt"),
                    linter, f"# i j  (Panel c -- layer {li} inter edges)")

    anchors = np.r_[np.where(community == 0)[0][:6],
                    np.where(community == 1)[0][:5],
                    np.where(community == 2)[0][:5],
                    np.where(community == 3)[0][:4]].astype(int)
    write_edges(os.path.join(DATA_DIR, "panel_c_interlayer_edges.txt"),
                [(v, v) for v in anchors],
                "# node_layer1 node_layer2  (Panel c -- same-node coupling)")

    for li, seed in enumerate([41, 42, 43], start=1):
        hes = perturb_hyperedges(hyperedges, community, seed=seed,
                                 keep=0.72 - 0.04 * li)
        write_hyperedges(os.path.join(DATA_DIR,
                                      f"panel_d_layer{li}_hyperedges.txt"),
                         hes,
                         f"# v1 v2 v3 ...  (Panel d -- layer {li} hyperedges)")
    write_edges(os.path.join(DATA_DIR, "panel_d_interlayer_nodes.txt"),
                [(v, v) for v in anchors[:16]],
                "# node_layer_l node_layer_l+1  (Panel d -- same-node coupling)")


# ---------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------
def load_intro_data():
    pos, community = read_positions(os.path.join(DATA_DIR, "positions.txt"))
    data = {
        "pos": pos,
        "community": community,
        "a_intra": read_edges(os.path.join(DATA_DIR, "panel_a_intra_edges.txt")),
        "a_inter": read_edges(os.path.join(DATA_DIR, "panel_a_inter_edges.txt")),
        "b_hyper": read_hyperedges(os.path.join(DATA_DIR, "panel_b_hyperedges.txt")),
        "c_l1_intra": read_edges(os.path.join(DATA_DIR, "panel_c_layer1_intra.txt")),
        "c_l1_inter": read_edges(os.path.join(DATA_DIR, "panel_c_layer1_inter.txt")),
        "c_l2_intra": read_edges(os.path.join(DATA_DIR, "panel_c_layer2_intra.txt")),
        "c_l2_inter": read_edges(os.path.join(DATA_DIR, "panel_c_layer2_inter.txt")),
        "c_interlayer": read_edges(os.path.join(DATA_DIR, "panel_c_interlayer_edges.txt")),
        "d_interlayer": read_edges(os.path.join(DATA_DIR, "panel_d_interlayer_nodes.txt")),
        "d_hyper": [
            read_hyperedges(os.path.join(DATA_DIR, f"panel_d_layer{li}_hyperedges.txt"))
            for li in [1, 2, 3]
        ],
    }
    return data


def transform(pos, sx=1.0, sy=1.0, dx=0.0, dy=0.0):
    p = pos.copy()
    p[:, 0] = p[:, 0] * sx + dx
    p[:, 1] = p[:, 1] * sy + dy
    return p


def draw_lines(ax, pos, edges, color, alpha=0.25, lw=0.45, ls="solid", zorder=1):
    if not edges:
        return
    segs = [[pos[i], pos[j]] for i, j in edges]
    lc = LineCollection(segs, colors=color, linewidths=lw, alpha=alpha,
                        linestyles=ls, zorder=zorder)
    ax.add_collection(lc)


def draw_nodes_by_community(ax, pos, community, size=18, alpha=0.88, zorder=5):
    for c in np.unique(community):
        ids = np.where(community == c)[0]
        ax.scatter(pos[ids, 0], pos[ids, 1], s=size,
                   c=COMMUNITY_COLORS[c % len(COMMUNITY_COLORS)],
                   edgecolors=COMMUNITY_RIMS[c % len(COMMUNITY_RIMS)],
                   linewidths=0.45, alpha=alpha, zorder=zorder)


def draw_background(ax, pos, palette, zorder=0, alpha=0.24):
    pad_x, pad_y = 0.14, 0.12
    xs, ys = pos[:, 0], pos[:, 1]
    ax.fill([xs.min() - pad_x, xs.max() + pad_x, xs.max() + pad_x, xs.min() - pad_x],
            [ys.min() - pad_y, ys.min() - pad_y, ys.max() + pad_y, ys.max() + pad_y],
            fc=palette["bg"], ec=palette["hull_edge"], lw=0.55,
            alpha=alpha, zorder=zorder)


def draw_hyperedge(ax, pos, e, palette, alpha=0.08, lw=0.35, zorder=2,
                   inflate=1.16):
    pts = pos[np.asarray(e, dtype=int)]
    if len(pts) < 3:
        draw_lines(ax, pos, [(e[0], e[1])], palette["hull_edge"],
                   alpha=0.18, lw=0.45, zorder=zorder)
        return
    try:
        hull = ConvexHull(pts)
        verts = pts[hull.vertices]
        centre = verts.mean(axis=0)
        verts = centre + inflate * (verts - centre)
        poly = Polygon(verts, closed=True, fc=palette["hull"],
                       ec=palette["hull_edge"], alpha=alpha,
                       lw=lw, zorder=zorder)
        ax.add_patch(poly)
        outline = Polygon(verts, closed=True, fc="none",
                          ec=palette["hull_edge"], alpha=min(alpha * 2.8, 0.42),
                          lw=lw + 0.25, zorder=zorder + 0.05)
        ax.add_patch(outline)
    except Exception:
        pass


def draw_hyperedges(ax, pos, hyperedges, palette, max_draw=None,
                    alpha=0.075, zorder=2):
    draw_set = hyperedges if max_draw is None else hyperedges[:max_draw]
    # Larger groups first; smaller groups on top make high-order membership clearer.
    draw_set = sorted(draw_set, key=len, reverse=True)
    for e in draw_set:
        draw_hyperedge(ax, pos, e, palette, alpha=alpha, zorder=zorder)


def draw_layer_tag(ax, pos, palette, zorder=100, inside_layer_box=True):
    """Place the layer label inside the same axis-aligned layer backdrop box
    used by ``draw_background`` (not outside the plot to the right)."""
    pad_x, pad_y = 0.14, 0.12
    xs, ys = pos[:, 0], pos[:, 1]
    if inside_layer_box:
        x0, x1 = xs.min() - pad_x, xs.max() + pad_x
        y0, y1 = ys.min() - pad_y, ys.max() + pad_y
        bw, bh = x1 - x0, y1 - y0
        tx = x1 - 0.055 * bw
        ty = y0 + 0.085 * bh
        ha, va = "right", "bottom"
    else:
        tx = xs.max() + 0.16
        ty = float(np.median(ys))
        ha, va = "left", "center"
    ax.text(tx, ty, palette["label"],
            fontsize=13, fontweight="bold", fontstyle="italic",
            color=palette["rim"], va=va, ha=ha, zorder=zorder,
            bbox=dict(fc="white", ec=palette["hull_edge"], lw=0.6,
                      alpha=0.88, boxstyle="round,pad=0.22"))


def style_axis(ax, label, compact_height=False):
    ax.set_aspect("equal", adjustable="datalim")
    # Keep a common x-range for identical exported panel widths.  For the
    # single-layer panels, crop only vertical whitespace (no coordinate scaling).
    ax.set_xlim(-1.45, 1.55)
    if compact_height:
        ax.set_ylim(-1.35, 1.4625)  # 75% of the multilayer viewport height
    else:
        ax.set_ylim(-1.60, 2.15)
    ax.axis("off")
    ax.text(0.018, 0.985, label, transform=ax.transAxes,
            fontsize=22, fontweight="bold", color="#222222",
            ha="left", va="top", zorder=1000)


# ---------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------
def panel_pairwise(ax, data):
    pos, community = data["pos"], data["community"]
    draw_background(ax, pos, PALETTES[0], alpha=0.16)
    draw_lines(ax, pos, data["a_intra"], "#67c69b", alpha=0.30, lw=0.45, zorder=1)
    draw_lines(ax, pos, data["a_inter"], "#d95f5f", alpha=0.34, lw=0.65,
               ls=(0, (2.0, 2.2)), zorder=2)
    draw_nodes_by_community(ax, pos, community, size=19, alpha=0.92, zorder=4)


def panel_hypergraph(ax, data):
    pos, community = data["pos"], data["community"]
    pal = PALETTES[1]
    draw_background(ax, pos, pal, alpha=0.18)
    draw_hyperedges(ax, pos, data["b_hyper"], pal, max_draw=110,
                    alpha=0.095, zorder=2)
    # Emphasise a few large hyperedges with stronger outlines.
    for e in sorted(data["b_hyper"], key=len, reverse=True)[:12]:
        draw_hyperedge(ax, pos, e, pal, alpha=0.15, lw=0.65,
                       zorder=3, inflate=1.20)
    draw_nodes_by_community(ax, pos, community, size=18, alpha=0.90, zorder=5)


def panel_multilayer_graph(ax, data):
    base, community = data["pos"], data["community"]
    p1 = transform(base, sx=0.96, sy=0.78, dx=-0.12, dy=-0.55)
    p2 = transform(base, sx=0.96, sy=0.78, dx=0.20, dy=0.82)
    for p, pal, intra, inter, z in [
        (p2, PALETTES[1], data["c_l2_intra"], data["c_l2_inter"], 10),
        (p1, PALETTES[0], data["c_l1_intra"], data["c_l1_inter"], 30),
    ]:
        draw_background(ax, p, pal, zorder=z, alpha=0.22)
        draw_lines(ax, p, intra, pal["edge"], alpha=0.25, lw=0.42, zorder=z + 1)
        draw_lines(ax, p, inter, pal["bridge"], alpha=0.24, lw=0.55,
                   ls=(0, (2.0, 2.2)), zorder=z + 2)
        draw_nodes_by_community(ax, p, community, size=14, alpha=0.82,
                                zorder=z + 4)
        draw_layer_tag(ax, p, pal, zorder=z + 10)

    for v, _ in data["c_interlayer"]:
        ax.plot([p1[v, 0], p2[v, 0]], [p1[v, 1], p2[v, 1]],
                color="#c62828", lw=0.75, ls=(0, (4, 3)), alpha=0.50,
                zorder=80)
        ax.scatter([p1[v, 0], p2[v, 0]], [p1[v, 1], p2[v, 1]],
                   s=44, marker="s", c="#ffcf33", edgecolors="#7a5a00",
                   linewidths=0.7, zorder=90)


def panel_multilayer_hypergraph(ax, data):
    base, community = data["pos"], data["community"]
    layers = [
        transform(base, sx=0.92, sy=0.62, dx=-0.26, dy=-0.78),
        transform(base, sx=0.92, sy=0.62, dx=0.02, dy=0.30),
        transform(base, sx=0.92, sy=0.62, dx=0.30, dy=1.38),
    ]
    for li in [2, 1, 0]:
        pal = PALETTES[li]
        p = layers[li]
        z = 10 + li * 20
        draw_background(ax, p, pal, zorder=z, alpha=0.24)
        draw_hyperedges(ax, p, data["d_hyper"][li], pal, max_draw=80,
                        alpha=0.075, zorder=z + 1)
        for e in sorted(data["d_hyper"][li], key=len, reverse=True)[:8]:
            draw_hyperedge(ax, p, e, pal, alpha=0.13, lw=0.55,
                           zorder=z + 2, inflate=1.18)
        draw_nodes_by_community(ax, p, community, size=13, alpha=0.78,
                                zorder=z + 5)
        draw_layer_tag(ax, p, pal, zorder=z + 9)

    for v, _ in data["d_interlayer"]:
        for li in [0, 1]:
            p0, p1 = layers[li], layers[li + 1]
            ax.plot([p0[v, 0], p1[v, 0]], [p0[v, 1], p1[v, 1]],
                    color="#c62828", lw=0.70, ls=(0, (4, 3)),
                    alpha=0.46, zorder=95)
        ax.scatter([layers[0][v, 0], layers[1][v, 0], layers[2][v, 0]],
                   [layers[0][v, 1], layers[1][v, 1], layers[2][v, 1]],
                   s=38, marker="s", c="#ffcf33", edgecolors="#7a5a00",
                   linewidths=0.65, zorder=100)


def main():
    print("Writing Figure 1 topology files ...")
    write_all_topologies()
    print(f"  topology txt -> {DATA_DIR}")

    data = load_intro_data()
    print("Drawing 2x2 introduction figure ...")
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 12.0), facecolor="white")
    fig.subplots_adjust(left=0.012, right=0.992, top=0.992, bottom=0.012,
                        wspace=0.012, hspace=0.001)

    panels = [
        (panel_pairwise, "(a)"),
        (panel_hypergraph, "(b)"),
        (panel_multilayer_graph, "(c)"),
        (panel_multilayer_hypergraph, "(d)"),
    ]
    for idx, (ax, (fn, label)) in enumerate(zip(axes.ravel(), panels)):
        fn(ax, data)
        style_axis(ax, label, compact_height=(idx in [0, 1]))

    out = os.path.join(FIG_DIR, "network_types.pdf")
    plt.savefig(out, bbox_inches="tight", dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()

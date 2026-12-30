#!/usr/bin/env python3
"""Draw the semantic, connector, and temporal SMHG panels of Fig. 1."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.font_manager import FontProperties
NODE_COLORS = ["#2e97ed", "#e53d35", "#048771", "#3b58e2", "#f47567"]
STEEL = "#0c4c63"
LIGHT_STEEL = "#9db6c1"
EDGE = "#5f8899"
GOLD = "#e2b761"
GRAY = "#88898a"
TEXT = "#292929"
CORAL = "#e53d35"

from matplotlib import pyplot as plt
from matplotlib.collections import EllipseCollection, LineCollection, PatchCollection, PolyCollection
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from scipy.spatial import ConvexHull


TEAL = NODE_COLORS[2]
REPLICA = "#3a3e47"
SLAB_FACE = "#efefef"
SLAB_EDGE = "#3f3c39"
STANDARD_STACK = (0.0, 0.133, 1.0, 0.78)
REFERENCE_LAYERS = 3

# Draw in points, using panel d's source geometry at the assembly print scale.
D_SCALE = 0.19991
D_FRAME = np.array([396.716, 172.538]) * D_SCALE
D_CORNER = 41 * D_SCALE
D_OFFSETS = np.array([[0, 0], [50.954, 184.541], [97.624, 369.082]]) * D_SCALE
C_FRAME = np.array([413.222, 238.815]) * D_SCALE
C_OFFSETS = np.array([[0, 0], [56.048, 272.177]]) * D_SCALE
D_NODE_SCALES = np.array([171.810, 105.559]) * D_SCALE
D_NODE_CENTERS = np.array([[190.125, 92.046], [191.461, 91.382], [197.081, 90.718]]) * D_SCALE
FRAME_STROKE = 0.40
REPLICA_STROKE = 0.50
REPLICA_DASHES = (0, (0.56 / REPLICA_STROKE, 0.42 / REPLICA_STROKE))


@dataclass
class Network:
    points: np.ndarray
    communities: np.ndarray
    layers: tuple
    replicas: np.ndarray


def load_network(cache):
    """Reuse the indexed node layout and the three hyperedge sets from panel d."""
    rows = np.loadtxt(cache / "positions.txt")
    rows = rows[rows[:, 0].argsort()]
    points = rows[:, 1:3]
    communities = rows[:, 3].astype(int)
    layers = []
    for number in (1, 2, 3):
        path = cache / f"panel_d_layer{number}_hyperedges.txt"
        edges = (line.partition("#")[0].split() for line in path.read_text().splitlines())
        layers.append(tuple(np.asarray(edge, dtype=int) for edge in edges if edge))
    replicas = np.loadtxt(cache / "panel_d_interlayer_nodes.txt", dtype=int, usecols=0)
    return Network(points, communities, tuple(layers), replicas)


def label(ax, x, y, text, font, size=7.2, **kwargs):
    ax.text(x, y, text, va="center", color=TEXT, fontsize=size, fontproperties=font, **kwargs)


def axis_frame(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.patch.set_visible(False)


def group_hull(points):
    return points[ConvexHull(points).vertices]


def hyperedges(ax, coordinates, edges, weights, varying=False):
    # Place stronger groups over weaker ones, retaining panel d's steel outlines.
    order = np.argsort(weights)
    weights = weights[order]
    polygons = [group_hull(coordinates[edges[i]]) for i in order]
    emphasized = np.arange(len(weights)) >= len(weights) - 8
    if varying:
        facecolors = [to_rgba(LIGHT_STEEL, 0.04 + 0.60 * weight) for weight in weights]
    else:
        facecolors = [to_rgba(LIGHT_STEEL, 0.07 + 0.36 * weight) for weight in weights]
    edgecolors = [to_rgba(STEEL, 0.11 + 0.78 * weight if strong else 0.11 + 0.32 * weight)
                  for weight, strong in zip(weights, emphasized)]
    ax.add_collection(PolyCollection(
        polygons, facecolors=facecolors, edgecolors=edgecolors,
        linewidths=np.where(emphasized, 0.40, 0.30), zorder=2,
    ))


def square_ports(ax, coordinates, scale):
    if len(coordinates):
        width, height = 2.04 * scale, 1.86 * scale
        patches = [Rectangle((x - width / 2, y - height / 2), width, height)
                   for x, y in coordinates]
        ax.add_collection(PatchCollection(patches, facecolors=GOLD, edgecolors="#7a5a00",
                                          linewidths=0.13, zorder=6))


def panel_size_pts(panel):
    bbox = panel.get_position()
    fig_w, fig_h = panel.figure.get_size_inches()
    return np.array([bbox.width * fig_w, bbox.height * fig_h]) * 72


def make_stack_axes(panel, bounds):
    ax = panel.inset_axes(bounds)
    size = panel_size_pts(panel) * np.asarray(bounds[2:], dtype=float)
    ax.set(xlim=(0, size[0]), ylim=(0, size[1]))
    ax.axis("off")
    ax.patch.set_visible(False)
    return ax, size


def as_xy_scale(scale):
    scale = np.asarray(scale, dtype=float)
    if scale.shape == ():
        return np.array([float(scale), float(scale)])
    return np.asarray(scale, dtype=float)


def reference_stack_size(scale):
    scale = as_xy_scale(scale)
    return D_FRAME * scale + D_OFFSETS[REFERENCE_LAYERS - 1] * scale


def stack_origin(size, scale, left=0.45):
    _, stack_height = reference_stack_size(scale)
    return np.array([left, (size[1] - stack_height) / 2])


def draw_stack(panel, bounds, network, font, *, relations=None, unmatched=None, cross_links=(),
               highlights=(), weights=None, compact=False, ax=None, origin=None, scale=None,
               layer_labels=True, layer_offsets=None, corner_radius=None):
    """Draw parallel d-style slabs with matched physical aspect and stroke."""
    if ax is None:
        ax, size = make_stack_axes(panel, bounds)
    else:
        size = np.array([ax.get_xlim()[1], ax.get_ylim()[1]])
    if scale is None:
        scale = 0.64 if compact else 1.0
    scale = as_xy_scale(scale)
    if origin is None:
        origin = stack_origin(size, scale)
    layers = network.layers[:len(relations)] if relations else network.layers
    varying = weights is not None
    if weights is None:
        rng = np.random.default_rng(319)
        weights = tuple(rng.beta(2, 5, len(edges)) for edges in layers)
    colors = np.asarray(NODE_COLORS)[network.communities]
    active = np.ones((len(layers), len(network.points)), dtype=bool)
    if unmatched is not None:
        layer, node = unmatched
        active[:, node] = False
        active[layer, node] = True

    width, height = D_FRAME * scale
    offsets = D_OFFSETS if layer_offsets is None else layer_offsets
    mark = float(np.mean(scale))
    radius = D_CORNER * mark if corner_radius is None else corner_radius
    coordinates = []
    for layer, (edges, slab_weights) in enumerate(zip(layers, weights)):
        left, bottom = origin + offsets[layer] * scale
        ax.add_patch(FancyBboxPatch(
            (left, bottom), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
            facecolor=SLAB_FACE, edgecolor=SLAB_EDGE, linewidth=FRAME_STROKE,
            zorder=0,
        ))
        xy = (network.points * D_NODE_SCALES + D_NODE_CENTERS[layer]) * scale + [left, bottom]
        coordinates.append(xy)
        mask = np.array([active[layer, edge].all() for edge in edges])
        displayed = [edges[i] for i in np.flatnonzero(mask)]
        hyperedges(ax, xy, displayed, slab_weights[mask], varying=varying)
        node_xy = xy[active[layer]]
        node_colors = colors[active[layer]]
        ax.add_collection(EllipseCollection(
            np.full(len(node_xy), 1.19 * mark), np.full(len(node_xy), 1.09 * mark),
            np.zeros(len(node_xy)), units="points", offsets=node_xy, offset_transform=ax.transData,
            facecolors=node_colors, edgecolors=node_colors, linewidths=0.09, zorder=4,
        ))

        if layer_labels:
            label_x = left + width + 2.0 * scale[0]
            label_y = bottom + height / 2
            label(ax, label_x, label_y + (3.4 if relations else 0), f"Layer {layer + 1}",
                  font, size=6.0 if compact else 7.2, clip_on=False)
            if relations:
                label(ax, label_x, label_y - 5.4, relations[layer], font, size=6.1, clip_on=False)

    ports = [set() for _ in coordinates]
    replica_segments = []
    for lower in range(len(layers) - 1):
        for node in network.replicas:
            if active[lower:lower + 2, node].all():
                replica_segments.append([coordinates[lower][node], coordinates[lower + 1][node]])
                ports[lower].add(node)
                ports[lower + 1].add(node)
    ax.add_collection(LineCollection(
        replica_segments, colors=to_rgba(REPLICA, 0.55), linewidths=REPLICA_STROKE,
        linestyles=REPLICA_DASHES, zorder=3,
    ))

    if cross_links:
        cross_segments = []
        for upper, source, lower, target in cross_links:
            cross_segments.append([coordinates[upper][source], coordinates[lower][target]])
            ports[upper].add(source)
            ports[lower].add(target)
        ax.add_collection(LineCollection(cross_segments, colors=CORAL, linewidths=REPLICA_STROKE,
                                         linestyles=REPLICA_DASHES, zorder=3.4))

    for layer, members, weight, color in highlights:
        ax.add_collection(PolyCollection(
            [group_hull(coordinates[layer][members])], facecolors=[to_rgba(color, 0.04 + 0.91 * weight)],
            edgecolors=[to_rgba(color, 0.75 + 0.25 * weight)], linewidths=0.40, zorder=3.5,
        ))

    for xy, indices in zip(coordinates, ports):
        square_ports(ax, xy[sorted(indices)], mark)
    if unmatched is not None:
        layer, node = unmatched
        ax.scatter(*coordinates[layer][node], s=12, facecolors=NODE_COLORS[4], edgecolors="#a43428",
                   linewidths=0.72, zorder=6)
    return origin, width, height, scale


def draw_semantic(ax, network, font):
    stack_ax, size = make_stack_axes(ax, STANDARD_STACK)
    scale = C_FRAME / D_FRAME
    stack_size = C_FRAME + C_OFFSETS[1]
    origin = np.array([0.45, (size[1] - stack_size[1]) / 2])
    draw_stack(ax, STANDARD_STACK, network, font, relations=("Bills", "Committees"),
               ax=stack_ax, origin=origin, scale=scale,
               layer_offsets=C_OFFSETS / scale, corner_radius=D_CORNER)
    label(ax, 0.5, 0.083, "Mixed hyperedge sizes", font, size=6.5, ha="center")


def draw_connector(ax, network, font):
    groups = [np.flatnonzero(network.communities == cluster) for cluster in range(len(NODE_COLORS))]
    target = groups[3][6]
    draw_stack(
        ax, STANDARD_STACK, network, font, unmatched=(1, groups[4][5]),
        cross_links=((2, groups[2][11], 1, target), (2, groups[3][17], 1, target)),
    )
    for x, style, color, name in (
        (0.07, REPLICA_DASHES, REPLICA, "Replica"), (0.48, REPLICA_DASHES, CORAL, "Cross-node"),
    ):
        ax.plot([x, x + 0.10], [0.097, 0.097], ls=style, color=color, lw=REPLICA_STROKE)
        label(ax, x + 0.124, 0.097, name, font, size=6.5)
    ax.scatter(0.12, 0.038, s=9, facecolors=NODE_COLORS[4], edgecolors="#a43428", linewidths=0.6)
    label(ax, 0.194, 0.038, "Unmatched", font, size=6.5)


def representative_group(network, layer, community):
    def area(edge):
        shape = group_hull(network.points[edge])
        x, y = shape.T
        return abs(x @ np.roll(y, 1) - y @ np.roll(x, 1))

    candidates = [edge for edge in network.layers[layer]
                  if len(edge) <= 8 and np.all(network.communities[edge] == community)]
    return max(candidates, key=area)


def draw_temporal(ax, network, font):
    # Illustrative distinct redraws make the fixed-membership group's shade
    # easy to compare, while other groups independently retain or redraw.
    tracked_weights = np.random.default_rng(1031).beta(2, 5, 3)
    tracked = representative_group(network, 0, 2)
    changing = tuple(representative_group(network, 2, community) for community in (1, 2, 4))
    excluded = {tuple(edge) for edge in changing}
    background = Network(
        network.points, network.communities,
        (tuple(edge for edge in network.layers[0] if tuple(edge) != tuple(tracked)),
         network.layers[1], tuple(edge for edge in network.layers[2] if tuple(edge) not in excluded)),
        network.replicas,
    )
    rng = np.random.default_rng(206)
    weights = tuple(rng.beta(2, 5, len(edges)) for edges in background.layers)
    stack_ax, size = make_stack_axes(ax, STANDARD_STACK)
    label_pad = 22.0
    stack_w = D_FRAME[0] + D_OFFSETS[REFERENCE_LAYERS - 1, 0] + 0.45
    scale = np.array([min(1.0, (size[0] - label_pad) / (3 * stack_w)), 1.0])
    column = stack_w * scale[0]
    gap = (size[0] - label_pad - 3 * column) / 4
    baseline = stack_origin(size, scale, left=0)[1]
    centers = []
    for index, (w, members) in enumerate(zip(tracked_weights, changing)):
        if index:
            weights = tuple(np.where(rng.random(len(old)) < 0.5, old, rng.beta(2, 5, len(old)))
                            for old in weights)
        origin = np.array([gap + index * (column + gap), baseline])
        draw_stack(
            ax, STANDARD_STACK, background, font, ax=stack_ax, origin=origin, scale=scale,
            compact=True, layer_labels=index == 2, weights=weights,
            highlights=((0, tracked, w, STEEL), (2, members, 0.42, TEAL)),
        )
        center = (origin[0] + column / 2) / size[0]
        centers.append(STANDARD_STACK[0] + STANDARD_STACK[2] * center)
        label(ax, centers[-1], 0.078, rf"$t_{index + 1}$", font, size=7.8, ha="center")

    for left, right in zip(centers, centers[1:]):
        mid = 0.5 * (left + right)
        ax.annotate("", xy=(mid + 0.016, 0.078), xytext=(mid - 0.016, 0.078),
                    arrowprops={"arrowstyle": "->", "linewidth": 0.68, "color": GRAY,
                                "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
    for x, color, name in (
        (0.12, TEAL, "Changing group"), (0.58, STEEL, "Tracked group"),
    ):
        ax.plot([x, x + 0.066], [0.028, 0.028], color=color, lw=1.1)
        label(ax, x + 0.080, 0.028, name, font, size=6.5)


def render(cache, output, font):
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
    figure = plt.figure(figsize=(180 / 25.4, 54 / 25.4))
    axes = [figure.add_axes(bounds) for bounds in (
        (0.008, 0.015, 0.235, 0.965), (0.258, 0.015, 0.235, 0.965), (0.508, 0.015, 0.484, 0.965),
    )]
    network = load_network(cache)
    for ax, letter, title, draw in zip(
        axes, "efg", ("Semantic layers", "General interlayer links", "Stochastic weight dynamics"),
        (draw_semantic, draw_connector, draw_temporal),
    ):
        axis_frame(ax)
        ax.text(0, 0.99, f"{letter})", va="top", fontsize=6.6, fontweight="bold", color="#111111")
        if letter == "e":
            label(ax, 0.5, 0.950, title, font, size=7.8, ha="center")
        else:
            label(ax, 0.09 if letter != "g" else 0.045, 0.950, title, font, size=7.8)
        draw(ax, network, font)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output)
    plt.close(figure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    render(Path(__file__).resolve().parent / "data/fig_intro", args.output, FontProperties(family="DejaVu Sans"))

if __name__ == "__main__":
    main()

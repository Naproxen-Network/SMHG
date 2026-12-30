"""Draw the Fig. 7 paired-threshold cloud from archived run-level results."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.stats import gaussian_kde

from r12b_six_networks import NETWORKS, RAW, OUTPUT, crossings

HERE = Path(__file__).resolve().parent
ARCHIVES = {
    "cloud": (HERE / "r12b_six_network_cloud_runs.csv.gz", HERE / "r12b_six_network_cloud.json"),
    "primary": (RAW, OUTPUT),
}


def paired_threshold_draws(experiment="cloud"):
    """Recompute the paired bootstrap and verify every point and interval in its archive."""
    raw, summary = ARCHIVES[experiment]
    results = json.loads(Path(summary).read_text())
    settings = results["settings"]
    runs = settings["runs"]
    modes = {"constant": 0, "iid": 1}
    counts = {
        name: np.full((runs, 2, len(results["networks"][name]["grid"])), -1, dtype=int)
        for name in NETWORKS
    }
    with gzip.open(raw, "rt", newline="") as source:
        for row in csv.DictReader(source):
            if row["mode"] in modes:
                key = int(row["run"]), modes[row["mode"]], int(row["grid_index"])
                counts[row["network"]][key] = int(row["last_50_active_node_steps"])

    draws_by_network = {}
    for index, name in enumerate(NETWORKS):
        network = results["networks"][name]
        if np.any(counts[name] < 0):
            raise ValueError(f"Incomplete {experiment} trajectory archive for {name}")
        prevalence = counts[name] / (settings["final_window"] * network["nodes"])
        grid = np.asarray(network["grid"])
        points = crossings(prevalence.mean(axis=0), grid)
        # Identical replicate multiplicities across beta values and weight protocols.
        bootstrap_seed = 90302 + index if experiment == "primary" else network["bootstrap_seed"]
        rng = np.random.default_rng(bootstrap_seed)
        weights = rng.multinomial(runs, np.full(runs, 1 / runs), size=settings["bootstrap_draws"])
        mean_curves = np.einsum("br,rmg->bmg", weights, prevalence, optimize=False) / runs
        thresholds = crossings(mean_curves, grid)
        diffs = thresholds[:, 1] - thresholds[:, 0]
        estimate = points[1] - points[0]
        ci = np.percentile(diffs, [2.5, 97.5])
        archived = network["contrasts"]["iid_minus_constant"]
        if not np.isfinite(diffs).all() or len(diffs) != archived["bracketed"]:
            raise ValueError(f"Unbracketed paired crossing for {name}")
        np.testing.assert_allclose([estimate, *ci], [archived["estimate"], *archived["ci95"]],
                                   rtol=0, atol=1e-12, err_msg=name)
        draws_by_network[name] = (diffs, estimate, ci)
    return draws_by_network


def draw_paired_cloud(ax, font_scale=1.0, cloud_color="#2ea7db", interval_color="#05507a",
                      experiment="cloud"):
    """Draw signed differences in units of 1e-3. Leave the panel title to the caller."""
    summaries = paired_threshold_draws(experiment)
    display_points = 768
    for index, (name, (diffs, estimate, ci)) in enumerate(summaries.items()):
        # Show observed order statistics from evenly spaced ranks; no x jitter.
        rank = ((np.arange(display_points) + 0.5) * len(diffs) / display_points).astype(int)
        cloud = 1000 * np.sort(diffs)[rank]
        # Vertical packing follows density. The x coordinate is always the sampled contrast.
        density = gaussian_kde(cloud)(cloud)
        half_height = 0.30 * density / density.max()
        layout = np.random.default_rng(720 + index)
        y_offset = layout.uniform(-1, 1, display_points) * half_height
        ax.scatter(cloud, index + y_offset, s=(0.66 * font_scale) ** 2, c=cloud_color,
                   alpha=0.60, linewidths=0, zorder=2)
        ax.plot(1000 * ci, [index, index], color=interval_color, lw=0.86 * font_scale,
                solid_capstyle="round", zorder=3)
        ax.plot(1000 * estimate, index, marker="D", ms=2.95 * font_scale, color=interval_color,
                markeredgecolor="white", markeredgewidth=0.4 * font_scale, zorder=4)
    ax.axvline(0, color="#036855", linestyle="--", lw=0.65 * font_scale, zorder=1)
    ax.set_yticks(np.arange(len(NETWORKS)), NETWORKS)
    ax.set_ylim(len(NETWORKS) - 0.37, -0.52)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="both", labelsize=6.55 * font_scale, pad=1.4 * font_scale)
    ax.set_xlabel(r"Threshold change ($\times 10^{-3}$)", fontsize=6.8 * font_scale)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3, 2.4))
    draw_paired_cloud(ax)
    out = HERE.parent / "results"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "fig7d.pdf", bbox_inches="tight")
    plt.close(fig)

"""Draw the six-network calibration points and paired onset distributions in SI Fig. S9."""
import argparse
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.text import Text
import numpy as np
from scipy.ndimage import gaussian_filter1d


from r12b_figure_data import load_figure_data


NETWORK_LABELS = ("U.S. Senate", "U.S. House", "Synthetic", "BA", "WS", "ER")
CALIBRATION = (("Budget ML", "#546877", "s"), ("Calibrated ML", "#b4772d", "^"),
               ("Original SMHG", "#24333b", "o"))
COHORTS = (("Primary", "#196b9c", "o"), ("Refined", "#087a6d", "D"),
           ("Fixed budget", "#b95532", "^"))
INK = "#273943"
DOTS = 192
# The natural abscissa is the difference in beta times 1000. Plotting in asinh
# coordinates retains the sign and resolves sub-unit WS differences on the same
# axis as the much wider House distributions. Ticks report the original units.
LINEAR_WIDTH = 1.6
def display_x(values):
    return np.arcsinh(values / LINEAR_WIDTH)


def raincloud(ax, samples, point, y, color, marker, rng):
    ordered = np.sort(samples)
    # Estimate density in the original units. The common axis transformation
    # changes horizontal spacing only and cannot introduce modes in the profile.
    edges = np.linspace(ordered[0], ordered[-1], 385)
    counts, _ = np.histogram(ordered, edges)
    step = edges[1] - edges[0]
    bandwidth = ordered.std(ddof=1) * ordered.size ** (-1 / 5)
    density = gaussian_filter1d(counts.astype(float), bandwidth / step, mode="constant")
    centers = (edges[1:] + edges[:-1]) / 2
    centers = np.r_[ordered[0], centers, ordered[-1]]
    density = np.r_[0, density, 0] / density.max()
    tint = .58 * np.array(to_rgb(color)) + .42
    ax.fill_between(display_x(centers), y + .014, y + .014 + .148 * density,
                    facecolor=tint, edgecolor="none", zorder=2)
    ax.plot(display_x(centers), np.where(density > .012, y + .014 + .148 * density, np.nan),
            lw=.45, color=color, zorder=3)

    # Draw actual, evenly spaced order statistics including both extremes.
    # Only the ordinate is jittered. A permutation of evenly spaced vertical
    # ranks distributes the dots through the lower half without changing x.
    shown = ordered[np.linspace(0, len(ordered) - 1, DOTS).round().astype(int)]
    radius = np.interp(shown, centers, density) ** .60
    jitter = (rng.permutation(DOTS) + .5) / DOTS
    ax.scatter(display_x(shown), y - .030 - .13 * radius * jitter, s=.48, lw=0,
               color=color, alpha=.64, zorder=2)
    low, high = display_x(np.percentile(samples, [2.5, 97.5]))
    ax.plot([low, high], [y, y], lw=1.05, solid_capstyle="butt", color=INK, zorder=4)
    ax.plot([low, high], [y, y], ls="none", marker="|", ms=2.05,
            mew=.55, color=INK, zorder=4)
    ax.plot(display_x(point), y, marker=marker, ms=3.8, linestyle="none", color=color,
            markeredgecolor="white", markeredgewidth=.55, zorder=5)


def draw_figure(output):
    historical, draws, estimates = load_figure_data()
    draws = 1000 * draws
    estimates = 1000 * estimates
    plt.rcParams.update({
        "font.size": 7.2, "axes.labelsize": 7.8, "axes.linewidth": .55,
        "mathtext.fontset": "dejavusans", "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 2.7,
        "xtick.major.width": .55, "pdf.fonttype": 42, "savefig.facecolor": "white",
    })
    fig, axes = plt.subplots(1, 4, figsize=(7.05, 4.83),
                             gridspec_kw={"width_ratios": [1.20, 1.32, 1.32, 1.32]})
    fig.subplots_adjust(left=.096, right=.992, bottom=.16, top=.947, wspace=.11)
    rows = np.arange(5, -1, -1)
    for ax in axes:
        ax.set_ylim(-.54, 5.54)
        ax.set_yticks([])
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#7e8b90")
        ax.tick_params(axis="x", pad=3, labelsize=7)
        for boundary in np.arange(.5, 5):
            ax.axhline(boundary, color="#dfe5e7", lw=.42, zorder=0)

    ax = axes[0]
    ax.set_yticks(rows, NETWORK_LABELS)
    ax.tick_params(axis="y", length=0, pad=5, labelsize=7.3)
    ax.set_xlim(.027, .166)
    ax.set_xticks([.04, .08, .12, .16])
    ax.set_xlabel(r"Onset $\hat{\beta}_c$", labelpad=2.8)
    # Before and after calibration, measure the distance to the same archived SMHG onset.
    for row, (budget, calibrated, smhg) in zip(rows, historical):
        before, after = row + .285, row + .025
        ax.plot([smhg, smhg], [before, after], color="#8a999e", lw=.55, ls=(0, (1.4, 1.4)))
        for onset, height, (_, color, marker) in zip((budget, calibrated), (before, after), CALIBRATION[:2]):
            ax.plot([onset, smhg], [height, height], color=color, lw=1.1, solid_capstyle="butt")
            ax.plot(onset, height, ls="none", marker=marker, ms=4.2,
                    mfc="white" if marker == "s" else color, mec=color, mew=.75, zorder=4)
        ax.plot(smhg, before, ls="none", marker="o", ms=3.4, color=CALIBRATION[2][1], zorder=5)
        ax.plot(smhg, after, ls="none", marker="|", ms=3.7, mew=.7, color=CALIBRATION[2][1], zorder=3)

        # A short independent 0–100% meter summarizes the change in each gap.
        # Keep the true fraction for the synthetic network, which slightly overshoots.
        fraction = (calibrated - budget) / (smhg - budget)
        start, span, meter_y = .048, .48, row - .275
        meter_coords = ax.get_yaxis_transform()
        ax.plot([start, start + span], [meter_y] * 2, transform=meter_coords,
                lw=2.55, solid_capstyle="butt", color="#e1e7e6")
        ax.plot([start, start + span * fraction], [meter_y] * 2, transform=meter_coords,
                lw=2.55, solid_capstyle="butt", color="#617f80")
        ax.text(start + span + .06, meter_y, f"{100 * fraction:.1f}%", transform=meter_coords,
                ha="left", va="center", fontsize=7.15, color="#3c575b")

    rng = np.random.default_rng(907)
    limit = max(25, np.ceil(np.max(np.abs(draws))))
    for panel, ax in enumerate(axes[1:]):
        ax.set_xlim(-display_x(limit) - .07, display_x(limit) + .07)
        ticks = np.array([-20, -5, 0, 5, 20])
        ax.set_xticks(display_x(ticks), [str(t).replace("-", "−") for t in ticks])
        ax.axvline(0, color="#7e8c92", lw=.62, ls=(0, (2.3, 2.5)), zorder=1)
        for network, row in enumerate(rows):
            for cohort, ((_, color, marker), offset) in enumerate(zip(COHORTS, (.30, 0., -.30))):
                raincloud(ax, draws[panel, network, cohort], estimates[panel, network, cohort],
                          row + offset, color, marker, rng)
    axes[2].set_xlabel(r"Paired onset difference $\Delta\hat{\beta}_c$ ($10^{-3}$)", labelpad=2.8)

    def handles(series, calibration=False):
        return [Line2D([], [], ls="none" if calibration else "-", lw=1, color=color if calibration else INK,
                       marker=marker, ms=4, mfc="white" if calibration and i == 0 else color,
                       mec=color if calibration else "white", mew=.55)
                for i, (_, color, marker) in enumerate(series)]

    for series, anchor, calibration in [(CALIBRATION, .225, True), (COHORTS, .735, False)]:
        fig.legend(handles(series, calibration), [name for name, _, _ in series], loc="lower center",
                   bbox_to_anchor=(anchor, .016), ncol=3, fontsize=7.1, frameon=False,
                   columnspacing=.82, borderaxespad=0., handletextpad=.34,
                   handlelength=1.12 if calibration else 1.55)
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw_figure(parser.parse_args().output)

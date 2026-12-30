"""Rebuild the London comparison in Fig. 4(d), preserving the three original snapshots."""

import csv
import io
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ORIGINAL = ROOT / "results/percolation.pdf"
OUTPUT = ROOT / "results/london.pdf"

# Coordinates in points on the original 1 x 4 PDF (measured from its top left).
PANEL_START = 1206
AXIS_LEFT, AXIS_RIGHT = 1279.33, 1612.53
AXIS_TOP, AXIS_BOTTOM = 35.08, 401.14

STYLES = {
    "random": dict(label="Random", color="#979797", ls="--", lw=1.6, zorder=2),
    "degree": dict(label="Degree", color="#c62828", marker="s", ls="-", lw=2.0,
                   markerfacecolor="white", markeredgewidth=1.1, zorder=5),
    "overlap": dict(label="SMHG overlap", color="#00695c", marker="o", ls="-", lw=2.5,
                    markeredgecolor="white", markeredgewidth=0.7, zorder=6),
    "cec": dict(label="Clique eigenvector", color="#bc6b14", marker="D", ls="--",
                lw=2.0, markerfacecolor="white", markeredgewidth=1.0, zorder=3),
}


def read_curves():
    with (HERE / "curves.csv").open(newline="") as handle:
        series = {key: {} for key in STYLES}
        for row in csv.DictReader(handle):
            pct = int(row["pct"])
            if 1 <= pct <= 8:
                points = series[row["method"]]
                if pct in points:
                    raise ValueError(f"Duplicate {row['method']} point at {pct}%")
                points[pct] = float(row["value"])
    x = np.arange(1, 9)
    for key, points in series.items():
        if set(points) != set(x):
            raise ValueError(f"Missing values for {key}")
    return x, {key: np.array([points[k] for k in x]) for key, points in series.items()}


def curve_panel(width, height):
    x, curves = read_curves()
    fig = plt.figure(figsize=(width / 72, height / 72), facecolor="white")
    ax = fig.add_axes(((AXIS_LEFT - PANEL_START) / width, (height - AXIS_BOTTOM) / height,
                       (AXIS_RIGHT - AXIS_LEFT) / width, (AXIS_BOTTOM - AXIS_TOP) / height))
    for key, style in STYLES.items():
        ax.plot(x, curves[key], markersize=5.8, **style)

    ax.axvline(7, color="0.65", ls=":", lw=1, zorder=1)
    for key, panel, xytext in (("degree", "b", (5.45, 0.675)),
                               ("overlap", "c", (5.4, 0.11))):
        gcc = curves[key][6]
        color = STYLES[key]["color"]
        ax.annotate(f"({panel}) {gcc:.0%}", xy=(7, gcc), xytext=xytext,
                    ha="center", va="center", fontsize=15.5, weight="bold", color=color,
                    arrowprops=dict(arrowstyle="-", lw=1, color=color, shrinkB=4))

    ax.set(xlim=(0.5, 8.5), ylim=(-0.02, 1.05), xticks=x,
           yticks=np.linspace(0, 1, 6))
    ax.set_xlabel(r"Nodes removed $K$ (%)", fontsize=22)
    ax.set_ylabel("Relative GCC size", fontsize=22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.18, ls=":")
    ax.tick_params(labelsize=18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2,
              fontsize=15.0, handlelength=1.35, handletextpad=0.32,
              columnspacing=0.52, labelspacing=0.38, borderpad=0.43,
              framealpha=0.98, edgecolor="0.85", facecolor="white")
    buf = io.BytesIO()
    fig.savefig(buf, format="pdf")
    plt.close(fig)
    return buf.getvalue()


def main():
    matplotlib.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    with fitz.open(ORIGINAL) as src, fitz.open() as final:
        width, height = src[0].rect.width, src[0].rect.height
        left = fitz.Rect(0, 0, PANEL_START, height)
        right = fitz.Rect(PANEL_START, 0, width, height)
        panel_label = fitz.Rect(1264, 0, 1310, 31)
        page = final.new_page(width=width, height=height)
        page.show_pdf_page(left, src, 0, clip=left)
        with fitz.open("pdf", curve_panel(right.width, height)) as panel:
            page.show_pdf_page(right, panel, 0)
        page.show_pdf_page(panel_label, src, 0, clip=panel_label)
        final.save(OUTPUT, deflate=True, garbage=4)


if __name__ == "__main__":
    main()

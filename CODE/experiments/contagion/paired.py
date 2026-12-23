"""Run the mean-matched SIS controls in Table 2 or regenerate Table S15 counts."""

from concurrent.futures import ThreadPoolExecutor
import csv
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.special import betaincinv

from networks import NETWORKS, network


MEAN = 2 / 7
MODES = ("constant", "iid", "persistent", "frozen", "frozen_layer_mean")
# Reference static ML crossings from the 40-run scan, used only to place the grids.
STATIC_ML = (0.04053885709308276, 0.12102916399521248, 0.07148119793129264,
             0.05289497082249495, 0.04385031634752709, 0.0712959183672456)
RELATIVE = np.array([.45, .60, .72, .82, .90, .96, 1.02, 1.08, 1.15, 1.24, 1.36, 1.52, 1.80])
# Replicates, seed offset, kernel protocol, number of arms kept in the archive.
PRIMARY = {"paired": (192, 0, "", 5)}
REFINED = {
    "iid_a": (1024, 90000, "two-mode", 2),
    "iid_b": (384, 30000, "", 2),
    "iid_c": (384, 761299, "two-mode", 2),
    "fixed_a": (384, 60000, "exact-budget", 4),
    "fixed_b": (768, 881337, "exact-budget", 4),
}


def design(i, refined):
    n, layers = network(NETWORKS[i])
    sizes = [len(groups) for groups in layers.values()]
    budget = sizes[0] / sum(sizes)
    scale = -np.expm1(np.log1p(-STATIC_ML[i]) * budget / MEAN)
    grid = RELATIVE
    if refined:
        grid = np.sort(np.r_[grid, (grid[1:] + grid[:-1]) / 2])
    rates = scale * grid
    incidence = "".join(" ".join(map(str, (layer, len(edge), *edge))) + "\n"
                        for layer, groups in layers.items() for edge in groups)
    header = f"{n} {sum(sizes)} {len(sizes)} {len(grid)}\n"
    inputs = header + " ".join(map(str, rates)) + "\n" + incidence
    decks = []
    for size in sizes:
        values = betaincinv(2, 5, (np.arange(size) + 0.5) / size)
        values += MEAN - values.mean()
        decks.append(" ".join(map(str, values)) + "\n")
    return n, rates, inputs, "".join(decks)


def simulate(executable, design_data, i, cohort, spec, quick):
    nodes, rates, inputs, decks = design_data
    repeats, offset, protocol, keep = spec
    if quick:
        repeats = 3
    base = executable.parent / f"{NETWORKS[i]}_{cohort}"
    source, target = base.with_suffix(".txt"), base.with_suffix(".csv")
    source.write_text(inputs + (decks if protocol == "exact-budget" else ""))
    seed = 682110 + i + offset
    command = [executable, source, target, str(repeats), str(seed)]
    if protocol:
        command.append(protocol)
    subprocess.run(command, check=True)
    raw = np.loadtxt(target, delimiter=",", skiprows=1, dtype=np.int64, usecols=3)
    counts = raw.reshape(repeats, 5 if not protocol else keep, len(rates))[:, :keep]
    # Shared node events imply a monotone response for each realization.
    if counts.min() < 0 or counts.max() > 50 * nodes or (np.diff(counts, axis=-1) < 0).any():
        raise ValueError(f"Invalid counts in {base.name}")
    print(f"{NETWORKS[i]} {cohort} completed ({repeats} pairs per rate)", flush=True)
    return counts.astype(np.uint32)


def summarize(out, arrays):
    with (out / "paired_thresholds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["network", "protocol", "runs", "threshold"])
        for i, name in enumerate(NETWORKS):
            rates, counts = arrays["beta"][i], arrays["paired"][i]
            curves = (counts / (50 * int(arrays["nodes"][i]))).mean(axis=0)
            for arm, curve in zip(MODES, curves):
                above = np.flatnonzero(curve > 0.02)
                estimate = np.nan
                if len(above) and above[0] > 0:
                    j = above[0]
                    frac = (0.02 - curve[j - 1]) / (curve[j] - curve[j - 1])
                    estimate = rates[j - 1] + frac * (rates[j] - rates[j - 1])
                writer.writerow([name, arm, len(counts), estimate])


def run(out, refined, quick, workers):
    cohorts = REFINED if refined else PRIMARY
    designs = [design(i, refined) for i in range(len(NETWORKS))]
    arrays = {"nodes": np.array([d[0] for d in designs], dtype=np.uint16),
              "beta": np.stack([d[1] for d in designs])}
    with tempfile.TemporaryDirectory() as folder:
        executable = Path(folder) / "sis"
        subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                        Path(__file__).with_name("kernel.cpp"), "-o", executable], check=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            tasks = {key: [pool.submit(simulate, executable, d, i, key, spec, quick)
                           for i, d in enumerate(designs)] for key, spec in cohorts.items()}
            for key, jobs in tasks.items():
                arrays[key] = np.stack([job.result() for job in jobs])
    if refined:
        np.savez_compressed(out / "s15_counts.npz", **arrays)
    else:
        np.savez_compressed(out / "paired_counts.npz", **arrays)
        summarize(out, arrays)

"""Reproduce the six paired-network controls using the original topology generators.

Run with Python 3, NumPy, SciPy, Matplotlib, and a C++17 compiler.
Use the default invocation for the primary grid, --sensitivity for the finer grid,
and --exact-budget for per-step conservation in each layer. Each compressed CSV
contains raw per-trajectory counts over the final 50 steps. Use --cloud for
1,024 new constant and independent-redraw pairs on the refined grid.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from scipy.special import betaincinv, hyp1f1
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))
from core.exp_dynamics import build_ba_hypergraph, build_er_hypergraph, build_ws_hypergraph
from core.senate_loader import build_senate_smhg, build_house_smhg
from core.smhg_model import SMHG

MODES = ("constant", "iid", "persistent", "frozen", "frozen_layer_mean")
MU = 2 / 7
RUNS = 192
DRAWS = 4000
SENSITIVITY_RUNS = 384
CLOUD_RUNS = 1024
OUTPUT = HERE / "r12b_six_networks.json"
RAW = HERE / "r12b_six_network_runs.csv.gz"
NETWORKS = ("Senate", "House", "Synthetic", "BA", "WS", "ER")
# Span well beyond the threshold estimated from the original budget arm.
RELATIVE_GRID = np.array([0.45, 0.60, 0.72, 0.82, 0.90, 0.96, 1.02, 1.08, 1.15, 1.24, 1.36, 1.52, 1.80])


def original_graphs():
    return [build_senate_smhg(seed=42, max_edges_per_layer=650)[0],
            build_house_smhg(seed=42, max_edges_per_layer=650)[0],
            SMHG(300, 2, 200, avg_size=6, seed=99),
            build_ba_hypergraph(300, 3, 200, 6, seed=42),
            build_ws_hypergraph(300, 3, 200, 6, p_rewire=0.1, seed=42),
            build_er_hypergraph(300, 3, 200, 6, seed=42)]


def crossings(curves, grid):
    """First bracketed crossing per curve; leave a missing value outside grid."""
    high = curves > .02
    right = high.argmax(axis=-1)
    left = np.maximum(0, right - 1)
    below = np.take_along_axis(curves, left[..., None], -1)[..., 0]
    above = np.take_along_axis(curves, right[..., None], -1)[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((right > 0) & high.any(axis=-1),
                        grid[left] + (.02 - below) * (grid[right] - grid[left]) / (above - below), np.nan)


def simulate(job):
    idx, graph, old, executable, temporary, runs, relative_grid, seed_offset, exact_budget, cloud = job
    modes = MODES[:2] if cloud else (MODES[:4] if exact_budget else MODES)
    label = NETWORKS[idx]
    counts = [len(layer) for layer in graph.hyperedges.values()]
    budget = counts[0] / sum(counts)
    mapped = -np.expm1(np.log1p(-old["ML"]) * budget / MU)
    beta = relative_grid * mapped
    graph_path = temporary / (label + ".txt")
    incidence = ''.join(' '.join(map(str, [layer, len(e), *e])) + '\n'
                        for layer, edges in sorted(graph.hyperedges.items()) for e in edges)
    decks = []
    if exact_budget:
        for size in counts:
            quantiles = betaincinv(2, 5, (np.arange(size) + .5) / size)
            deck = quantiles + (MU - quantiles.mean())
            assert np.isclose(deck.mean(), MU) and np.all((deck > 0) & (deck < 1))
            decks.append(deck)
    deck_text = ''.join(' '.join(map(str, d)) + '\n' for d in decks)
    graph_path.write_text(f"{graph.n} {sum(counts)} {graph.L} {len(beta)}\n"
                          + ' '.join(map(str, beta)) + '\n' + incidence + deck_text)
    data_path = temporary / (label + ".csv")
    seed = 682110 + idx + seed_offset
    print(f"{label}: {runs} runs, {len(beta)} grid points", flush=True)
    run_args = [str(executable), str(graph_path), str(data_path), str(runs), str(seed)]
    if exact_budget:
        run_args.append("exact-budget")
    elif cloud:
        run_args.append("two-mode")
    subprocess.run(run_args, check=True)
    with data_path.open() as f:
        rows = np.loadtxt(f, delimiter=",", skiprows=1, dtype=int, ndmin=2)
    assert rows.shape == (runs * len(modes) * len(beta), 4)
    raw = rows[:, 3].reshape(runs, len(modes), len(beta))
    assert (np.diff(raw, axis=-1) >= 0).all()  # common uniforms imply grid monotonicity
    data = raw / (50 * graph.n)
    points = crossings(data.mean(axis=0), beta)
    bootstrap_seed = 90302 + idx + (90000 if cloud else 0)
    multiplicities = np.random.default_rng(bootstrap_seed).multinomial(runs, np.full(runs, 1/runs), size=DRAWS)
    curves = np.einsum("br,rmg->bmg", multiplicities, data, optimize=False) / runs
    draws = crossings(curves, beta)
    def stats(point, samples):
        return {"estimate": float(point), "ci95": np.nanpercentile(samples,[2.5,97.5]).tolist(),
                "ci95_six_network_bonferroni": np.nanpercentile(samples, [2.5 / 6, 100 - 2.5 / 6]).tolist(),
                "bracketed": int(np.isfinite(samples).sum())}
    onset = {name:stats(point, samples) for name, point, samples in zip(modes, points, draws.T)}
    diffs = {}
    pairs = [(1,0)]
    if not cloud:
        pairs.extend([(2,0),(3,0),(2,1)])
        if not exact_budget:
            pairs.append((3,4))
    for a,b in pairs:
        diffs[modes[a]+"_minus_"+modes[b]] = stats(points[a] - points[b], draws[:,a] - draws[:,b])
    summary = dict(nodes=graph.n, edges=counts, incidence_sha256=hashlib.sha256(incidence.encode()).hexdigest(),
                   simulation_seed=seed, grid=beta.tolist(), budget_weight=budget,
                   original_thresholds=old, mapped_budget=float(mapped),
                   calibrated_annealed_null=float(brentq(lambda x:hyp1f1(2,7,np.log1p(-x))-np.exp(MU*np.log1p(-mapped)), 0, .95)),
                   fraction_of_original_gap=float((mapped-old["ML"])/(old["SM"]-old["ML"])),
                   mean_prevalence=data.mean(axis=0).tolist(), thresholds=onset, contrasts=diffs)
    if cloud:
        summary["bootstrap_seed"] = bootstrap_seed
    if exact_budget:
        summary["fixed_weight_decks"] = [{"count": len(d), "mean": float(d.mean()), "variance": float(d.var())} for d in decks]
        del summary["calibrated_annealed_null"]  # analytic Beta result assumes independent edges
    print(label, json.dumps(onset), flush=True)
    return label, rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=3)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--exact-budget", action="store_true", help="Keep every realized layer mean fixed by permutation")
    options.add_argument("--sensitivity", action="store_true", help="Independent seeds and twice as fine a beta grid")
    options.add_argument("--cloud", action="store_true", help="1,024 new paired trajectories per refined-grid cell, constant and independent redraws")
    args = parser.parse_args()
    finer_grid = args.sensitivity or args.exact_budget or args.cloud
    runs = SENSITIVITY_RUNS if finer_grid else RUNS
    seed_offset = 30000 if args.sensitivity else 0
    if args.exact_budget:
        seed_offset = 60000
    if args.cloud:
        seed_offset = 90000
        runs = CLOUD_RUNS
    relative_grid = RELATIVE_GRID
    if finer_grid:
        midpoints = (relative_grid[:-1] + relative_grid[1:]) / 2
        relative_grid = np.sort(np.concatenate((relative_grid, midpoints)))
    historical = json.loads((CODE / "structure/data/dynamics_data.json").read_text())["results"]
    graphs = original_graphs()
    settings = dict(runs=runs, steps=200, final_window=50, theta=.25, gamma=.3,
                    initial=10, modes=MODES[:4] if args.exact_budget else MODES, keep_probability=.9, weight_law="Beta(2,5)",
                    bootstrap_draws=DRAWS, relative_grid=relative_grid.tolist(), cutoff=.02,
                    compiler=subprocess.check_output([os.environ.get("CXX","c++"),"--version"], text=True).splitlines()[0],
                    rng="std::mt19937_64 (streams separated by seed_seq; gamma_distribution from platform C++ library)")
    if args.cloud:
        settings["modes"] = MODES[:2]
        settings.pop("keep_probability")
    if args.exact_budget:
        settings["weight_law"] = "Beta(2,5) midpoint quantiles recentered to exact layer mean; uniform layerwise permutations"
        settings["renewal"] = "independent layerwise refresh probability 0.1; a refreshed layer receives an independent permutation"
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        exe = tmp / "joint-trajectories"
        subprocess.run([os.environ.get("CXX","c++"),"-O3","-std=c++17",str(HERE / "r12b_six_network_kernel.cpp"),"-o",str(exe)], check=True)
        jobs = [(i, g, h["data"]["thr"], exe, tmp, runs, relative_grid, seed_offset, args.exact_budget, args.cloud) for i, (g,h) in enumerate(zip(graphs,historical))]
        with ThreadPoolExecutor(max_workers=args.jobs) as workers:
            results = list(workers.map(simulate, jobs))
    raw_path = RAW if not args.sensitivity else HERE / "r12b_six_network_sensitivity_runs.csv.gz"
    summary_path = OUTPUT if not args.sensitivity else HERE / "r12b_six_network_sensitivity.json"
    if args.exact_budget:
        raw_path = HERE / "r12b_six_network_fixed_budget_runs.csv.gz"
        summary_path = HERE / "r12b_six_network_fixed_budget.json"
    if args.cloud:
        raw_path = HERE / "r12b_six_network_cloud_runs.csv.gz"
        summary_path = HERE / "r12b_six_network_cloud.json"
    with gzip.open(raw_path,"wt") as f:
        writer=csv.writer(f)
        writer.writerow(("network","run","mode","grid_index","last_50_active_node_steps"))
        for name, rows, _ in results:
            writer.writerows((name,r,MODES[m],k,count) for r,m,k,count in rows)
    summary_path.write_text(json.dumps({"settings":settings,"networks":{name:s for name,_,s in results}},indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()

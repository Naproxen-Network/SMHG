"""Reanalyze archived weight experiments or run a new copy in an empty directory."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from zipfile import ZipFile


SOURCE = Path(__file__).resolve().parent


def extract_counts(folder):
    """Restore the 288 compact replicate files used by the QS estimators."""
    pattern = r"(?:(?:long_window|production|fig7_multisize)/n\d+_g\d+_r\d+|fig7_fixed/(?:fine/)?run_\d+)\.csv"
    with ZipFile(folder / "transition/trajectories.zip") as data:
        if len(set(data.namelist())) != 288:
            raise ValueError("Incomplete susceptibility sample")
        for item in data.infolist():
            if not re.fullmatch(pattern, item.filename):
                raise ValueError(f"Unexpected archive member {item.filename}")
            with data.open(item) as stream, (folder / "transition" / item.filename).open("xb") as out:
                shutil.copyfileobj(stream, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New output directory")
    parser.add_argument("--simulate", action="store_true", help="Regenerate the simulation arrays too")
    parser.add_argument("--plots-only", action="store_true", help="Use the archived summaries for plotting")
    args = parser.parse_args()
    if args.simulate and args.plots_only:
        parser.error("Choose either new simulations or archived plots")
    target = args.out.resolve()
    if SOURCE in target.parents or (SOURCE.parent / "core") in target.parents or target.exists():
        parser.error("--out must be a new directory outside the weights source directory")
    folder = target / "weights"
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "*.pdf", "*.png")
    scripts_only = shutil.ignore_patterns("__pycache__", "*.pyc", "*.csv", "*.npz", "*.zip",
                                          "*.json", "*.png", "*.pdf", ".DS_Store")
    shutil.copytree(SOURCE, folder, ignore=scripts_only if args.simulate else skip)
    shutil.copytree(SOURCE.parent / "core", target / "core", ignore=skip)
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(target / ".mpl"))
    env.setdefault("XDG_CACHE_HOME", str(target / ".cache"))
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("VECLIB_MAXIMUM_THREADS", "2")

    def execute(script, *options):
        print("Running", script, *options, flush=True)
        subprocess.run([sys.executable, "-B", script, *options], cwd=folder, env=env, check=True)

    new = ["--simulate"] if args.simulate else []
    analyze = [] if args.simulate else ["--analyze-only"]
    if not args.simulate:
        extract_counts(folder)
    if args.simulate:
        execute("distributions.py")
        execute("exp_matched_mean_dynamics.py")
    if not args.plots_only:
        for study in ("phase", "dense_phase", "confirmation", "calibrated_families"):
            execute(study + ".py", *new)
        execute("linear_response.py", *new)
        execute("linear_response.py", "--dense", *new)
        execute("checks/check_memory.py", *new)
        execute("checks/exact_layer_budget.py", *new)
    execute("checks/repeat_map.py", *new)
    if not args.plots_only:
        if args.simulate:
            execute("feedback/feedback.py")
            execute("feedback/new_runs.py")
            execute("transition/run.py")
            execute("transition/run.py", "--graphs", "10", "--repeats", "2", "--burn", "1600",
                    "--sample", "2200", "--name", "long_window", "--seed-offset", "89173")
        execute("feedback/summarize.py")
        execute("feedback/reactivation.py", *analyze)
        execute("transition/analyze.py")
        execute("transition/analyze.py", "--folder", "long_window")
        execute("transition/fig7_fixed/run_fixed.py", *analyze)
        execute("transition/fig7_fixed/run_fixed.py", "--fine", *analyze)
        execute("transition/fig7_multisize/run_multisize.py", *analyze)
    execute("transition/fig7_fixed/compare.py")
    execute("transition/fig7_multisize/plot_multisize.py")
    execute("transition/plot.py")
    execute("feedback/plot.py")
    execute("plot.py")
    if not args.simulate and not args.plots_only:
        execute("verify.py", str(SOURCE))
    print("Output directory", folder)


if __name__ == "__main__":
    main()

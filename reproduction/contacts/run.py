"""Run the contact analyses with the public SocioPatterns files in a local directory."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

HERE = Path(__file__).resolve().parent
FILES = ("HighSchool2013_proximity_net.csv.gz", "HighSchool2013_metadata.txt",
         "hospital_lyon_contacts.dat.gz")
# Explicit allowlist. Member identifiers, prediction matrices and frame-level records
# belong in temporary storage only.
SUMMARIES = {
    "school": ("conditional_codes.csv", "fitted_retention.csv", "point_days.csv",
               "point_summary.csv", "point_frontier.csv", "results/empirical_results.json"),
    "matched": ("params.csv", "scores.csv", "days.csv", "paired.csv",
                "conditional_positive_duration.csv", "paired_blocks.csv", "decomposition.csv",
                "description_lengths.csv", "saturation.csv", "continued_contact.csv", "code_params.csv", "checks.json"),
    "ward": ("forecast_summary.json", "data_checks.json", "forecast_checks.json",
             "forecast_coverage.csv", "block_coverage.csv", "forecast_parameters.csv", "forecast_scores.csv",
             "forecast_blocks.csv", "endpoint_routing_summary.json", "tables/mechanism.csv",
             "tables/role_pairs.csv", "tables/connector_budgets.csv", "tables/mechanism_mc_check.csv",
             "tables/endpoint_routing_scores.csv", "tables/endpoint_routing_blocks.csv",
             "tables/endpoint_routing_coverage.csv")
}


def collect(work, dest):
    for section, files in SUMMARIES.items():
        target = dest / section
        target.mkdir(exist_ok=True, parents=True)
        for filename in files:
            shutil.copyfile(work / section / filename, target / Path(filename).name)
    if (work / "school/budget_replay.csv").exists():
        shutil.copyfile(work / "school/budget_replay.csv", dest / "school/budget_replay.csv")
    table = pd.read_csv(work / "ward/tables/mechanism_matching.csv")
    table = table.drop(columns=["left_no_matched_partner_ids", "right_no_matched_partner_ids"])
    table.to_csv(dest / "ward/role_matching.csv", index=False)
    plots = dest / "plots"
    plots.mkdir(exist_ok=True)
    for path in work.glob("*/*.pdf"):
        name = "S67.pdf" if path.name == "ward_endpoints.pdf" else path.name
        shutil.copyfile(path, plots / name)


def checkpoints(folder):
    """Collect the numerical checks used to test the release, in physical units."""
    school = json.loads((folder / "school/empirical_results.json").read_text())
    matched = pd.read_csv(folder / "matched/scores.csv")
    estimates = {}
    for site, subset, full in (("school", "catalog", "M20"), ("ward", "seen", "M1")):
        mask = ((matched.site == site) & (matched["view"] == subset) &
                (matched.order == "all") & (matched.minutes == 5) & (matched.condition == "all"))
        values = matched[mask].set_index("model")
        for model in ("M0", "occ", full):
            estimates[f"{site}_{model}_CRPS_s"] = values.loc[model, "crps"]
        if abs(values.loc["occ", "brier"] - values.loc[full, "brier"]) > 1e-12:
            raise ValueError(f"Different occurrence probabilities at {site}")
    if school["protocol"]["runs"]:
        replay = pd.DataFrame(school["spreading"])
        for model in ("iid_smhg", "persistent_smhg"):
            distances = replay.loc[replay.model == model, "wasserstein"]
            estimates[f"school_{model}_peak_W1_pp"] = 100 * sum(r["peak"] for r in distances) / len(distances)
    ward = pd.read_csv(folder / "ward/mechanism.csv")
    values = ward[ward.regime == "iid"].groupby("connector").mean_node_variance_s2.mean()
    for label in ("observed", "matched", "permuted"):
        estimates[f"ward_{label}_variance_s2"] = values[label]
    return estimates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Folder with the three SocioPatterns files")
    parser.add_argument("--out", type=Path, default=Path("results/contacts"), help="New or empty output folder")
    parser.add_argument("--runs", type=int, default=0, help="School replay replicates per setting (paper: 512)")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.runs < 0:
        parser.error("--runs must be nonnegative")
    missing = [name for name in FILES if not (args.data / name).is_file()]
    if missing:
        parser.error("Missing input files: " + ", ".join(missing) + ". See docs/data.md.")
    if args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir())):
        parser.error("Specify a new or empty --out directory")
    with tempfile.TemporaryDirectory(prefix="smhg_contacts_") as tmp:
        work = Path(tmp)
        for section in SUMMARIES:
            (work / section).mkdir()
        env = dict(os.environ, CONTACT_DATA=str(args.data.resolve()), CONTACT_RUN=str(work))
        env.pop("PYTHONOPTIMIZE", None)
        env.setdefault("MPLCONFIGDIR", str(work / "fonts"))
        env.setdefault("XDG_CACHE_HOME", str(work / "cache"))
        env.setdefault("NUMBA_NUM_THREADS", str(min(os.cpu_count() or 1, 4)))

        def run(script, *args):
            print("Running", script, flush=True)
            subprocess.run([sys.executable, "-B", str(HERE / script), *args], env=env, check=True)

        for stage in ("prepare", "check_data", "forecast", "check_forecasts", "mechanism", "endpoint_routing"):
            run(f"ward/{stage}.py")
        run("school/analysis.py", "--runs", str(args.runs))
        for stage in ("forecast", "paired", "mdl", "saturation"):
            run(f"matched/{stage}.py")
        if args.runs:
            run("school/budget_replay.py")
        if not args.no_plots:
            for script in ("school/plots.py", "school/complexity.py", "ward/plot_ward.py", "matched/plot.py"):
                run(script)
        collect(work, args.out)
    keys = checkpoints(args.out)
    (args.out / "checkpoints.json").write_text(json.dumps(keys, indent=2, allow_nan=False) + "\n")
    print(json.dumps(keys, indent=2))
    print("Outputs:", args.out)


if __name__ == "__main__":
    main()

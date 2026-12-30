"""Recompute summary statistics from the bundled archive and check optional fresh runs."""
import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

from connector import summarize
from renewal import table_s12, fine_summary
from sweep import REFERENCE, estimate_kc, MAIN_FOUR, SI_NETWORKS

sys.path.insert(0, str(REFERENCE.parents[2]/"CODE/experiments/kuramoto"))
from intervals import write_intervals


def check_equal(a, b):
    np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-9)


def compare_csv(path, expected):
    with path.open() as source, expected.open() as target:
        actual = list(csv.reader(source))
        reference = list(csv.reader(target))
    assert len(actual) == len(reference), path
    for left, right in zip(actual, reference):
        assert len(left) == len(right), path
        for a, b in zip(left, right):
            if a != b:
                check_equal(float(a), float(b))


def curves(file):
    data = json.loads(file.read_text())["results"]
    assert len(set(r["name"] for r in data)) == len(data) > 0
    for row in data:
        for mode, key in [("PW","r_pw"), ("SL","r_sl"), ("ML","r_ml"), ("SMHG","r_sm")]:
            computed = estimate_kc(row["couplings"], row[key])
            expected = row["Kc"][mode]
            if expected is None:
                assert np.isnan(computed)
            else:
                check_equal(computed, expected)
    return {r["name"]:r for r in data}


def check_archive(out):
    with np.load(REFERENCE/"connector_runs.npz", allow_pickle=False) as f:
        outcomes = f["target_activity"]
    assert outcomes.shape == (16, 256, 3)
    summarize(outcomes, out)
    compare_csv(out/"connector.csv", REFERENCE/"connector.csv")

    with (out/"crossing_summary.csv").open("w", newline="") as f:
        write_intervals(REFERENCE/"crossing_replicates.npz", f, 5000)
    compare_csv(out/"crossing_summary.csv", REFERENCE/"crossing_summary.csv")

    data = json.loads((REFERENCE/"kuramoto_renewal.json").read_text())
    assert len(data["records"]) == 96*4
    table_s12(data, out/"table_s12.csv")
    compare_csv(out/"table_s12.csv", REFERENCE/"table_s12.csv")

    fine = json.loads((REFERENCE/"design_and_contrasts.json").read_text())
    assert fine["topology_sha256"] == data["topology_sha256"]
    contrast = fine.pop("derived_mean_and_pointwise_95ci")
    with (REFERENCE/"replicates.csv").open() as f:
        fine["records"] = [{k: float(v) for k, v in row.items() if v} for row in csv.DictReader(f)]
    assert len(fine["records"]) == 128*5
    fine_summary(fine, out)
    compare_csv(out/"summary.csv", REFERENCE/"summary.csv")
    summary = json.loads((out/"design_and_contrasts.json").read_text())
    for key, values in contrast.items():
        check_equal(summary["derived_mean_and_pointwise_95ci"][key], values)
    assert set(curves(REFERENCE/"kuramoto_all.json")) == set(MAIN_FOUR+SI_NETWORKS)
    assert len(curves(REFERENCE/"kuramoto_synthetic.json")) == 4
    print("Archive checks passed for 17 networks, Table S12, S64f/j and S12.1.")


def compare_runs(folder):
    checked = []
    for name in ("kuramoto_all.json","kuramoto_synthetic.json"):
        if (folder/name).is_file():
            original = curves(REFERENCE/name)
            for network, row in curves(folder/name).items():
                ref = original[network]
                for field in ("N","E_0","E_total","couplings","r_pw","r_sl","r_ml","r_sm",
                              "s_pw","s_sl","s_ml","s_sm","ts_mean","ts_lo","ts_hi"):
                    if field in ref:
                        check_equal(row[field], ref[field])
                checked.append(network)
    for name in ("connector.csv","replicates.csv","summary.csv","table_s12.csv","crossing_summary.csv"):
        if (folder/name).is_file():
            compare_csv(folder/name, REFERENCE/name)
            checked.append(name)
    for name, key in (("connector_runs.npz", "target_activity"), ("crossing_replicates.npz", "coherence")):
        if (folder/name).is_file():
            with np.load(folder/name, allow_pickle=False) as actual, np.load(REFERENCE/name, allow_pickle=False) as ref:
                check_equal(actual[key], ref[key])
            checked.append(name)
    if not checked:
        raise FileNotFoundError(f"No supported outputs in {folder}")
    print("Fresh runs matched:", ", ".join(checked))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Compare supported outputs in one results directory.")
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check_archive(Path(temp))
    if opts.runs:
        compare_runs(opts.runs)

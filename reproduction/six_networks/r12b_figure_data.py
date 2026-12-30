"""Reconstruct the archived point estimates and paired bootstrap draws for SI Fig. S9."""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from r12b_six_networks import DRAWS, NETWORKS, crossings


HERE = Path(__file__).resolve().parent
COHORTS = (
    ("r12b_six_networks.json", "r12b_six_network_runs.csv.gz"),
    ("r12b_six_network_sensitivity.json", "r12b_six_network_sensitivity_runs.csv.gz"),
    ("r12b_six_network_fixed_budget.json", "r12b_six_network_fixed_budget_runs.csv.gz"),
)


def load_figure_data():
    """Return historical onsets, paired draws, and full-sample contrasts in beta units.

    Historical columns are budget ML, calibrated ML, and original SMHG. The two
    contrast arrays are indexed by panel B/C/D, NETWORKS, and primary/refined/
    fixed-budget cohort. Only the draws array has a fourth (bootstrap) axis.
    """
    historical = np.empty((len(NETWORKS), 3))
    estimates = np.empty((3, len(NETWORKS), len(COHORTS)))
    draws = np.empty((*estimates.shape, DRAWS))
    for cohort, (summary_name, raw_name) in enumerate(COHORTS):
        archive = json.loads((HERE / summary_name).read_text())
        settings = archive["settings"]
        runs = settings["runs"]
        mode_index = {name: i for i, name in enumerate(settings["modes"])}
        shape = (runs, len(mode_index), len(settings["relative_grid"]))
        counts = {net: np.full(shape, -1, dtype=int) for net in NETWORKS}
        with gzip.open(HERE / raw_name, "rt", newline="") as stream:
            reader = csv.reader(stream)
            next(reader)
            for net, run, mode, grid_index, active_node_steps in reader:
                counts[net][int(run), mode_index[mode], int(grid_index)] = int(active_node_steps)

        # In the fixed-budget cohort every realized layer mean equals the constant.
        frozen_control = "frozen_layer_mean" if "frozen_layer_mean" in mode_index else "constant"
        contrasts = (("iid", "constant"), ("persistent", "iid"), ("frozen", frozen_control))
        for index, net in enumerate(NETWORKS):
            record = archive["networks"][net]
            if cohort == 0:
                original = record["original_thresholds"]
                historical[index] = [original["ML"], record["mapped_budget"], original["SM"]]
            if np.any(counts[net] < 0):
                raise ValueError(f"Missing run-level counts for {net} in {raw_name}")
            prevalence = counts[net] / (settings["final_window"] * record["nodes"])
            grid = np.asarray(record["grid"])
            onsets = crossings(prevalence.mean(axis=0), grid)
            # A replicate uses the same run multiplicities at every grid point and in every mode.
            weights = np.random.default_rng(90302 + index).multinomial(
                runs, np.full(runs, 1 / runs), size=settings["bootstrap_draws"]
            )
            curves = np.einsum("br,rmg->bmg", weights, prevalence, optimize=False) / runs
            bootstrap_onsets = crossings(curves, grid)
            for panel, (treatment, control) in enumerate(contrasts):
                a, b = mode_index[treatment], mode_index[control]
                point = onsets[a] - onsets[b]
                samples = bootstrap_onsets[:, a] - bootstrap_onsets[:, b]
                key = f"{treatment}_minus_{control}"
                published = record["contrasts"][key]
                context = f"{summary_name}, {net}, {key}"
                if np.isfinite(samples).sum() != published["bracketed"]:
                    raise ValueError(f"Bracketed draw count differs from archive for {context}")
                np.testing.assert_allclose(
                    [point, *np.nanpercentile(samples, [2.5, 97.5])],
                    [published["estimate"], *published["ci95"]],
                    rtol=0, atol=1e-12, err_msg=context,
                )
                estimates[panel, index, cohort] = point
                draws[panel, index, cohort] = samples
    return historical, draws, estimates

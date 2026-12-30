"""Paired fixed-time Senate integrations for Table S12 and Fig. S64f."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import variance

import numpy as np

from sweep import REFERENCE, build_incidence, senate

HORIZON = 10
RENEWAL = 1.0
MEAN = 2 / 7
BOOTSTRAPS = 5000


def phases(incidence, transpose, inv_sizes, degree, coupling, initial, omega,
           step, protocol, seed, persistent_weights):
    """Time-average r on the identical physical grid in every simulation."""
    theta = initial.copy()
    weights = np.full(incidence.shape[1], MEAN)
    rng = np.random.default_rng(seed)
    n_steps = round(HORIZON / step)
    renewal_steps = round(RENEWAL / step)
    observation_steps = round(0.1 / step)
    start = round(0.7 * HORIZON / step)
    order = []
    for tick in range(n_steps):
        unit = np.exp(1j * theta)
        if tick >= start and tick % observation_steps == 0:
            order.append(abs(unit.mean()))
        if protocol == "step":
            weights = rng.beta(2, 5, size=incidence.shape[1])
        elif protocol == "physical" and tick % renewal_steps == 0:
            weights = persistent_weights[tick // renewal_steps]
        group_mean = (transpose @ unit) * inv_sizes
        force = ((incidence @ (weights * group_mean)) * unit.conj()).imag
        theta += step * (omega + coupling * force / degree)
    return np.exp(1j * theta), float(np.mean(order))


def chordal_distance(first, second):
    return float(np.sqrt(np.mean(np.abs(first - second) ** 2)))


def run(runs, seed, steps):
    smhg = senate()
    incidence, sizes = build_incidence(smhg.hyperedges, smhg.n)
    matrix = incidence.tocsr()
    transpose = incidence.T.tocsr()
    degree = np.maximum(np.asarray(incidence.sum(axis=1)).ravel(), 1)
    archive = json.loads((REFERENCE / "kuramoto_all.json").read_text())
    recorded = next(item for item in archive["results"] if item["name"] == "U.S. Senate")
    coupling = recorded["Kc"]["SMHG"]
    assert (recorded["N"], recorded["E_total"]) == matrix.shape

    trials = []
    for replicate in range(runs):
        init_seed, weight_seed, *step_seeds = np.random.SeedSequence(
            [seed, replicate]).spawn(2 + len(steps))
        rng = np.random.default_rng(init_seed)
        initial = rng.uniform(0, 2 * np.pi, size=smhg.n)
        omega = rng.normal(0, 0.5, size=smhg.n)
        blocks = np.random.default_rng(weight_seed).beta(
            2, 5, size=(round(HORIZON / RENEWAL), matrix.shape[1]))
        previous = {}
        for step_index, step in enumerate(steps):
            final_phase, coherence = {}, {}
            for protocol in ("mean", "step", "physical"):
                final_phase[protocol], coherence[protocol] = phases(
                    matrix, transpose, 1 / sizes, degree, coupling, initial, omega,
                    step, protocol, step_seeds[step_index], blocks)
            record = {"replicate": replicate, "dt": step}
            for protocol in coherence:
                record[f"r_{protocol}"] = coherence[protocol]
                if protocol != "mean":
                    record[f"d_{protocol}"] = chordal_distance(
                        final_phase[protocol], final_phase["mean"])
                    record[f"delta_r_{protocol}"] = coherence[protocol] - coherence["mean"]
                if previous and protocol != "step":
                    # Both runs have the exact same physical forcing and initial state.
                    record[f"refine_{protocol}"] = chordal_distance(
                        final_phase[protocol], previous[protocol])
            previous = final_phase
            trials.append(record)

    topology = [[list(map(int, group)) for group in smhg.hyperedges[layer]]
                for layer in sorted(smhg.hyperedges)]
    raw = json.dumps(topology, separators=(",", ":")).encode()
    return {"nodes": smhg.n, "groups": matrix.shape[1],
            "topology_sha256": hashlib.sha256(raw).hexdigest(), "K": coupling,
            "T": HORIZON, "renewal_period": RENEWAL, "steps": list(steps),
            "n_pairs": runs, "seed": seed, "bootstrap_replicates": BOOTSTRAPS,
            "records": trials}



def table_s12(data, path):
    """Write all paired means and sample variances with full numerical precision."""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dt", "metric", "mean", "sample_variance", "n"])
        for field in ("d_step", "d_physical", "refine_mean", "refine_physical",
                      "delta_r_step", "delta_r_physical"):
            for h in data["steps"]:
                if field.startswith("refine") and h == max(data["steps"]):
                    continue
                values = [row[field] for row in data["records"] if row["dt"] == h]
                assert len(values) == data["n_pairs"]
                writer.writerow([h, field, np.mean(values), variance(values), len(values)])


def summarize(data):
    summaries = {}
    rng = np.random.default_rng(data["seed"] + 1)
    indices = rng.integers(data["n_pairs"], size=(BOOTSTRAPS, data["n_pairs"]))
    for step in data["steps"]:
        records = [r for r in data["records"] if r["dt"] == step]
        summary = {}
        for field in records[0]:
            if field in ("dt", "replicate"):
                continue
            values = np.asarray([r[field] for r in records])
            interval = np.quantile(values[indices].mean(axis=1), [0.025, 0.975])
            summary[field] = [float(values.mean()), *interval.tolist()]
        summaries[str(step)] = summary
    return summaries


def save_csv(path, rows):
    names = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def fine_summary(data, output):
    N, SEED, STEPS = data["n_pairs"], data["seed"], data["steps"]
    rows = data['records']
    results = []
    chain = np.random.default_rng(SEED + 1).integers(N, size=(BOOTSTRAPS, N))
    def summarize(observed, sampled):
        limits = np.quantile(sampled, [.025, .975])
        return [float(observed), *limits.tolist()]
    for step in STEPS:
        subset = [row for row in rows if row['dt'] == step]
        assert [row['replicate'] for row in subset] == list(range(N))
        for field in subset[0].keys() - {'dt', 'replicate'}:
            vals = np.array([row[field] for row in subset])
            mean, lo, hi = summarize(vals.mean(), vals[chain].mean(axis=1))
            results.append(dict(dt=step, metric=field, mean=mean, lo95=lo, hi95=hi))
    derived = {}
    for field in ['d_step', 'd_physical']:
        distances = np.array([[row[field] for row in rows if row['dt'] == h] for h in STEPS])
        mean = distances.mean(axis=1)
        boot = distances[:, chain].mean(axis=-1)
        x = np.log(STEPS)
        slope = (x-x.mean())/np.sum((x-x.mean())**2)
        fitted = np.sum(slope * np.log(mean))
        bootstrap_fits = np.sum(slope[:, None] * np.log(boot), axis=0)
        derived[field+'_power_slope'] = summarize(fitted, bootstrap_fits)
        derived[field+'_fine_over_coarse'] = summarize(mean[-1]/mean[0], boot[-1]/boot[0])
    save_csv(output/'summary.csv', sorted(results, key=lambda row:(-row['dt'],row['metric'])))
    save_csv(output/'replicates.csv', rows)

    metadata = {key: val for key, val in data.items() if key != "records"}
    metadata["derived_mean_and_pointwise_95ci"] = derived
    (output/"design_and_contrasts.json").write_text(json.dumps(metadata, indent=2)+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fine", action="store_true", help="Independent 128-replicate refinement")
    parser.add_argument("--out", type=Path, default=Path("results/synchronization"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    steps = (0.1, 0.05, 0.025, 0.0125)
    if args.fine:
        data = run(128, 91267041, steps+(0.00625,))
        fine_summary(data, args.out)
    else:
        data = run(96, 190423, steps)
        data["summary"] = summarize(data)
        table_s12(data, args.out/"table_s12.csv")
        (args.out/"kuramoto_renewal.json").write_text(json.dumps(data, indent=2)+"\n")
    print(f"Wrote {data['n_pairs']} paired replicates to {args.out}")


if __name__ == "__main__":
    main()

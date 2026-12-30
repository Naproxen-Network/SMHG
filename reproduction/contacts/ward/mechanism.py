"""Full-record linear signal variance on observed and controlled ward connectors.

Run after prepare.py and forecast.py. Forecast calibration supplies the sole
shared persistence parameter. Full-record matrices and empirical laws in this
program serve only the descriptive mechanism calculation.
"""
import csv
from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from connectors import PERMUTATION_SEEDS, activity_strata, one_to_one, permute_identities


ROOT = Path(os.environ["CONTACT_RUN"]) / "ward"
TABLES = ROOT / "tables"
HORIZON = 6


def write_table(name, rows):
    with (TABLES / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalization(C):
    strengths = C.sum(axis=1, keepdims=True)
    return np.divide(C, strengths, out=np.zeros(C.shape), where=strengths > 0)


def variance_factor(r):
    return HORIZON + 2 * sum((HORIZON - lag) * r ** lag for lag in range(1, HORIZON))


def matching_report(original, match, roles, ids):
    edges = []
    pairs = []
    for left, right in combinations(np.unique(roles), 2):
        a = np.flatnonzero(roles == left)
        b = np.flatnonzero(roles == right)
        raw, retained = (matrix[np.ix_(a, b)] for matrix in (original, match))
        records = dict(left_role=left, right_role=right, observed_edges=int((raw > 0).sum()),
                       matched_edges=int((retained > 0).sum()), lost_edges=int(((raw > 0) & (retained == 0)).sum()),
                       observed_undirected_s=int(raw.sum()), matched_undirected_s=int(retained.sum()))
        for side, nodes, axis in (("left", a, 1), ("right", b, 0)):
            lost = (raw.sum(axis) > 0) & (retained.sum(axis) == 0)
            absent = retained.sum(axis) == 0
            records.update({f"{side}_no_matched_partner": int(absent.sum()),
                            f"{side}_no_matched_partner_ids": " ".join(map(str, ids[nodes[absent]])),
                            f"{side}_lost_last_partner": int(lost.sum())})
            assert (np.count_nonzero(retained,axis=axis) <= 1).all()
        pairs.append(records)
        for i, j in np.argwhere(raw > 0):
            edges.append(dict(left_role=left, right_role=right, left_id=ids[a[i]], right_id=ids[b[j]],
                              observed_seconds=int(raw[i, j]), matched_seconds=int(retained[i, j])))
    write_table("mechanism_matching.csv", pairs)
    write_table("mechanism_matching_edges.csv", edges)


def verify_relabel(original, relabeled, roles, strata, order):
    for members in strata:
        np.testing.assert_array_equal(np.sort(order[members]), np.sort(members))
    for left, right in combinations(np.unique(roles), 2):
        rolepair = np.ix_(roles == left, roles == right)
        original_block, control_block = original[rolepair], relabeled[rolepair]
        np.testing.assert_array_equal(np.sort(original_block.ravel()), np.sort(control_block.ravel()))
        for axis in (0, 1):
            for measure in (lambda matrix: (matrix > 0).sum(axis=axis), lambda matrix: matrix.sum(axis=axis)):
                np.testing.assert_array_equal(np.sort(measure(original_block)), np.sort(measure(control_block)))


def save_laws(X, member, ids, roles):
    laws = []
    moments = []
    for g, row in enumerate(member):
        group = ids[row]
        values, counts = np.unique(X[:, g], return_counts=True)
        support = Counter(dict(zip(map(int, values), map(int, counts))))
        support.setdefault(0, 0)
        for value, count in sorted(support.items()):
            laws.append(dict(group_id=g, seconds=value, windows=count, probability=count / len(X)))
        moments.append(dict(group_id=g, role=roles[row][0], size=len(group), members=" ".join(map(str, group)),
                            n_windows=len(X), positive_windows=len(X) - support[0], mean_s=X[:, g].mean(),
                            population_variance_s2=X[:, g].var()))
    write_table("group_weight_pmf_full.csv", laws)
    write_table("group_weight_moments_full.csv", moments)


def monte_carlo_check(X, routes, shared_r, exact):
    """Check the observed and matched graphs with common innovations and holds.

    A draw is a whole H-window path. Each group samples its own empirical law
    independently by indexing an independently chosen original window. We use
    the known expected received signal for the squared-deviation estimator.
    """
    means = X.mean(axis=0)
    expected = {name: HORIZON * np.einsum("ig,g->i", routing, means) for name, routing in routes.items()}
    sparse_routes = {name: csr_matrix(routing) for name, routing in routes.items()}
    n, batch = 32768, 512
    rng = np.random.default_rng(113912)
    idx = np.arange(X.shape[1])
    scores = {(name, regime): [] for name in routes for regime in ("iid", "persistent", "frozen")}
    for _ in range(n // batch):
        state = X[rng.integers(len(X), size=(batch, len(idx))), idx]
        totals = {"persistent": state.copy(), "iid": state.copy(), "frozen": HORIZON * state}
        for _ in range(1, HORIZON):
            innovation = X[rng.integers(len(X), size=state.shape), idx]
            state = np.where(rng.random(state.shape) < shared_r, state, innovation)
            totals["persistent"] += state
            totals["iid"] += innovation
        for name, routing in sparse_routes.items():
            for regime, group_totals in totals.items():
                received = (routing @ group_totals.T).T
                score = np.mean((received - expected[name]) ** 2, axis=1)
                scores[name, regime].append(score)
    rows = []
    for (name, regime), parts in scores.items():
        samples = np.concatenate(parts)
        value = exact[name, regime]
        se = samples.std(ddof=1) / np.sqrt(n)
        estimate = samples.mean()
        if abs(estimate - value) > 6 * se:
            raise AssertionError(f"Monte Carlo check exceeded six standard errors for {name}/{regime}")
        rows.append(dict(connector=name, regime=regime, paired_paths=n, exact_mean_node_variance_s2=value,
                         simulated_mean_node_variance_s2=estimate, monte_carlo_se_s2=se,
                         residual_se=(estimate - value) / se))
    write_table("mechanism_mc_check.csv", rows)


def main():
    TABLES.mkdir(exist_ok=True)
    with np.load(ROOT / "arrays.npz", allow_pickle=False) as arr:
        X = arr["seconds"].astype(np.int32)
        member = arr["member"].astype(bool)
        ids, roles = arr["ids"], arr["roles"]
        C = arr["C_full"].astype(np.int64)
        node_activity = arr["node_full_seconds"]
    shared_r = float(json.loads((ROOT / "forecast_shared.json").read_text())["shared_r"])
    assert 0 <= shared_r <= 1 and np.array_equal(C, C.T)
    assert (C[roles[:, None] == roles[None, :]] == 0).all()
    assert member.shape == (516, 75) and np.count_nonzero(np.triu(C)) == 864
    np.testing.assert_array_equal(X % 20, 0)
    assert X.min() >= 0 and X.max() <= 300
    save_laws(X, member, ids, roles)

    split = (member / member.sum(axis=1, keepdims=True)).T
    means, variances = X.mean(axis=0), X.var(axis=0)
    source_mean = np.einsum("ig,g->i", split, means)
    source_cov = np.einsum("ig,g,jg->ij", split, variances, split)
    strata = activity_strata(roles, node_activity)
    strata_rows = []
    for i, people in enumerate(strata):
        for p in people:
            strata_rows.append(dict(stratum=i, role=roles[p], stratum_size=len(people),
                                    id=int(ids[p]), contact_seconds=int(node_activity[p])))
    write_table("mechanism_permutation_strata.csv", strata_rows)
    matched = one_to_one(C, roles)
    matching_report(C, matched, roles, ids)
    graphs = [("observed", "", C), ("matched", "", matched)]
    for seed in PERMUTATION_SEEDS:
        permuted, order = permute_identities(C, strata, seed)
        verify_relabel(C, permuted, roles, strata, order)
        graphs.append(("permuted", seed, permuted))

    budgets, rows, node_rows = [], [], []
    checked_routes, exact = {}, {}
    for name, seed, graph in graphs:
        P = normalization(graph)
        source_has_partner = graph.sum(axis=1) > 0
        np.testing.assert_allclose(P.sum(axis=1), source_has_partner.astype(float))
        routing = np.einsum("ij,ig->jg", P, split)
        receive_mean = np.einsum("ig,g->i", routing, means)
        np.testing.assert_allclose(receive_mean.sum(), source_mean[source_has_partner].sum())
        single_var = np.einsum("ig,g->i", routing ** 2, variances)
        # Independent route through the full covariance of the node-level inputs.
        np.testing.assert_allclose(single_var, np.einsum("ij,ik,kj->j", P, source_cov, P), atol=1e-12)
        zero_input = receive_mean == 0
        node_set = dict(no_cross_partner_nodes=int((~source_has_partner).sum()),
                        no_own_group_nodes=int((member.sum(axis=0) == 0).sum()),
                        zero_input_nodes=int(zero_input.sum()), zero_routing_rows=int((routing.sum(axis=1) == 0).sum()))
        budgets.append(dict(connector=name, seed=seed, edges=int(np.count_nonzero(np.triu(graph))),
                            raw_undirected_s=int(np.triu(graph).sum()), normalized_source_sum=P.sum(),
                            source_group_s_per_window=means.sum(), received_s_per_window=receive_mean.sum(), **node_set))
        for j, identifier in enumerate(ids):
            node_rows.append(dict(connector=name, seed=seed, id=identifier, role=roles[j],
                                  cross_degree=np.count_nonzero(graph[j]), cross_strength_s=graph[j].sum(),
                                  own_group_count=int(member[:, j].sum()), expected_own_s=source_mean[j],
                                  expected_received_s=receive_mean[j], variable_received=bool(single_var[j] > 0),
                                  zero_input=bool(zero_input[j])))
        protocol = (("constant", None, 0.0), ("iid", 0.0, variance_factor(0.0)),
                    ("persistent", shared_r, variance_factor(shared_r)), ("frozen", 1.0, variance_factor(1.0)))
        for regime, r, factor in protocol:
            if r is not None:
                lags = np.abs(np.arange(HORIZON)[:, None] - np.arange(HORIZON)[None, :])
                np.testing.assert_allclose(factor, np.sum(r ** lags))
            value = factor * single_var.mean()
            rows.append(dict(connector=name, seed=seed, regime=regime, r=r, mean_node_variance_s2=value,
                             ratio_to_iid=factor / HORIZON, mean_ward_received_s=HORIZON * receive_mean.sum(),
                             zero_input_nodes=int(zero_input.sum())))
            if name != "permuted":
                exact[name, regime] = value
        if name != "permuted":
            checked_routes[name] = routing
    write_table("mechanism.csv", rows)
    write_table("connector_budgets.csv", budgets)
    write_table("mechanism_node_inputs.csv", node_rows)
    monte_carlo_check(X, checked_routes, shared_r, exact)
    print(f"Verified {len(graphs)} connectors, {len(rows)} analytic variances and six stochastic MC checks.")


if __name__ == "__main__":
    main()

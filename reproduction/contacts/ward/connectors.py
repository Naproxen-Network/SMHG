"""Structural controls for the Lyon contact network. Weights are contact seconds."""
from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment


PERMUTATION_SEEDS = tuple(range(42001, 42033))


def one_to_one(C, roles):
    """Retain a maximum-weight bipartite matching in each observed role pair.

    Ties in the primary objective (integer contact seconds) favor more observed
    edges. Rows and columns remain in the archived anonymous-identifier order.
    Zero-weight assignments do not represent observed partners and are removed.
    """
    C = np.asarray(C)
    roles = np.asarray(roles)
    matched = np.zeros_like(C)
    for left, right in combinations(np.unique(roles), 2):
        a = np.flatnonzero(roles == left)
        b = np.flatnonzero(roles == right)
        block = C[np.ix_(a, b)]
        # At most min(len(a), len(b)) unit tie-break contributions can be gained.
        objective = block * (min(len(a), len(b)) + 1) + (block > 0)
        rows, cols = linear_sum_assignment(objective, maximize=True)
        values = block[rows, cols]
        matched[a[rows], b[cols]] = values
        matched[b[cols], a[rows]] = values
    return matched


def activity_strata(roles, activity, eligible=None):
    """Within each role, split activity-ranked people into up to four equal-count bins.

    Tiny roles have fewer bins so bins have at least two members where possible.
    The archival order breaks activity ties. Only eligible people may be relabeled.
    """
    roles = np.asarray(roles)
    activity = np.asarray(activity)
    eligible = np.ones(len(roles), dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    strata = []
    for role in np.unique(roles[eligible]):
        ids = np.flatnonzero(eligible & (roles == role))
        ranked = ids[np.argsort(activity[ids], kind="stable")]
        strata.extend(np.array_split(ranked, min(4, max(1, len(ids) // 2))))
    return strata


def permute_identities(C, strata, seed):
    """Relabel both endpoints with the same within-stratum identity permutation."""
    order = np.arange(len(C))
    rng = np.random.default_rng(seed)
    for members in strata:
        order[members] = rng.permutation(members)
    return C[np.ix_(order, order)], order

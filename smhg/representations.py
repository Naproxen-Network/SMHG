"""Sparse pairwise and incidence representations derived from a hypergraph."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import scipy.sparse as sp

HyperedgeMap = Mapping[int, Sequence[Sequence[int]]]


def build_incidence_matrix(
    hyperedges: HyperedgeMap,
    number_of_nodes: int,
) -> tuple[sp.csc_matrix, np.ndarray]:
    """Return node-hyperedge incidence matrix and hyperedge sizes."""
    rows: list[int] = []
    columns: list[int] = []
    sizes: list[float] = []
    edge_index = 0

    for layer in sorted(hyperedges):
        for edge in hyperedges[layer]:
            rows.extend(int(node) for node in edge)
            columns.extend([edge_index] * len(edge))
            sizes.append(float(len(edge)))
            edge_index += 1

    matrix = sp.csc_matrix(
        (
            np.ones(len(rows), dtype=float),
            (rows, columns),
        ),
        shape=(number_of_nodes, edge_index),
    )
    return matrix, np.asarray(sizes, dtype=float)


def build_pairwise_projection(
    hyperedges: HyperedgeMap,
    number_of_nodes: int,
) -> sp.csr_matrix:
    """Project all hyperedges and layers onto an unweighted simple graph."""
    rows: list[int] = []
    columns: list[int] = []
    for layer in sorted(hyperedges):
        for edge in hyperedges[layer]:
            members = list(edge)
            for left_index, left_node in enumerate(members):
                for right_node in members[left_index + 1 :]:
                    rows.extend([int(left_node), int(right_node)])
                    columns.extend([int(right_node), int(left_node)])

    adjacency = sp.csr_matrix(
        (
            np.ones(len(rows), dtype=float),
            (rows, columns),
        ),
        shape=(number_of_nodes, number_of_nodes),
    )
    if adjacency.nnz:
        adjacency.data[:] = 1.0
        adjacency.eliminate_zeros()
    return adjacency


def interaction_budget_weights(
    hyperedges: HyperedgeMap,
    reference_layer: int = 0,
) -> np.ndarray:
    """Assign constant multilayer weights preserving one layer's edge budget."""
    total_edges = sum(len(edges) for edges in hyperedges.values())
    reference_edges = len(hyperedges[reference_layer])
    value = reference_edges / max(total_edges, 1)
    return np.full(total_edges, value, dtype=float)

"""Run the original and paired transmission scans on one synthetic hypergraph."""

import argparse
from pathlib import Path

from smhg import StochasticMultilayerHypergraph, build_incidence_matrix

import original
import paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/weight_families"))
    parser.add_argument("--protocol", choices=("original", "paired", "all"), default="all")
    args = parser.parse_args()

    graph = StochasticMultilayerHypergraph(200, 2, 100, average_edge_size=5, seed=99)
    incidence, sizes = build_incidence_matrix(graph.hyperedges, graph.n_nodes)
    for name, protocol in (("original", original), ("paired", paired)):
        if args.protocol in ("all", name):
            out = args.out / name
            out.mkdir(parents=True, exist_ok=True)
            print(f"{name} -> {out}", flush=True)
            protocol.run(incidence, sizes, out)


if __name__ == "__main__":
    main()

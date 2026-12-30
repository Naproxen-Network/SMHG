# Structural benchmark inputs and layer pairs

The three measured or affiliation datasets are separate from the eight domain-inspired reconstructions. The contact-prediction study uses a different school preprocessing rule, documented in [contacts](../contacts/).

## Example without external data

Run from the repository root. The export command generates the two chambers and eight simulated networks. Select a network by its name in [reference.csv](reference.csv).

```sh
python reproduction/layers/export.py
python reproduction/layers/sample.py London_Transport
python reproduction/layers/verify.py London_Transport
python reproduction/layers/render.py London_Transport
```

Outputs go to `reproduction/layers/results/`. The generated layer files record members in ascending order. Each of the 500 realizations uses a shared set of independent Beta(2,5) weights across a network's metrics and layer pairs. The seed is 99. Each array has one row per realization and one column per active node. For each pair the code checks the constant-weight limit and a selection of individual nodes against the scalar implementation.

## External inputs for HS, MAG-10 and IMDb

Use `reproduction/inputs/data/multiplex_hgx/` as the base folder below. Alternatively, set the SMHG_INPUTS environment variable to the directory **containing** `data/multiplex_hgx/`. Place these inputs under the base folder, subject to the providers' terms. The [input hashes](inputs.sha256) identify the source files used in this work. The IMDb downloads change over time.

| Relative path | Source and purpose |
| --- | --- |
| hs/High-School_data_2013.csv | [HypergraphX school example](https://github.com/HGX-Team/hypergraphx/tree/main/tests/test_data/hs), based on [SocioPatterns](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/), Mastrandrea, Fournet and Barrat (2015). The structural experiment uses connected components in 600-second bins. |
| mag10/cat-edge-MAG-10/hyperedges.txt and hyperedge-labels.txt | [MAG-10](https://www.cs.cornell.edu/~arb/data/cat-edge-MAG-10/), Amburg, Veldt and Benson (2020). Keep the input order, including the one label outside the valid range that the loader skips. |
| imdb/title.basics.tsv.gz and imdb/title.principals.tsv.gz | [IMDb non-commercial datasets](https://developer.imdb.com/non-commercial-datasets/) from [IMDb](https://datasets.imdbws.com/). Download these directly. Keep both files compressed. |

To build the IMDb layer files from the two local downloads, run the following commands in the same shell from the repository root. Use an empty working directory apart from the source files.

```sh
scripts="$PWD/reproduction/layers"
(
  cd "${SMHG_INPUTS:-$PWD/reproduction/inputs}/data/multiplex_hgx/imdb" || exit 1
  python "$scripts/select_films.py" &&
  python "$scripts/_extract_casts.py" &&
  python "$scripts/_build_layers.py"
)
```

The selection retains non-adult titles classified as movies since 2000 and uses the first matching genre in source order. Cast contributions use the actor, actress and self categories. The final layer files contain groups of at least two distinct members. The full cast network contributes the Table S1 totals. The capped network used for pair plots and synchronization has 2,967 nodes in the reference data. The complete benchmark uses 11 networks, excluding the two chambers.

```sh
python reproduction/layers/export.py --external
python reproduction/layers/sample.py --resume
python reproduction/layers/verify.py
python reproduction/layers/render.py
```

The sample command generates about 3.56 GB across 99 NPZ archives. The CSV records the expected dimensions, correlations, SI page mapping, and original SHA-256 hashes. If byte-level comparisons differ, the verifier checks the array dimensions, finite values and both correlations. Use `--strict` for byte-level verification only. Compressed files can vary across software builds. The three external inputs are also used by the extended [synchronization analysis](../synchronization/).

# Network inputs

[Experiment guide](../CODE/README.md) · [Build a network in Python](model.md#explicit-topology)

## Group memberships

The [SIS](../CODE/experiments/contagion/) and [Kuramoto](../CODE/experiments/kuramoto/) modules share a compact [incidence archive](../CODE/data/congress.npz). The source is the U.S. Senate and House committee and bill datasets in [Austin Benson’s hypergraph collection](https://www.cs.cornell.edu/~arb/data/).

Committees and bills form separate layers. Multiple identifiers for the same person are matched using parsed names, first initials and party information where available. Unmatched identifiers stay in one layer. Only integer arrays are stored.

| Array suffix | Meaning |
| --- | --- |
| `_nodes` | Number of node positions in the chamber |
| `_layers` | Group counts for committees and bills, in that order |
| `_sizes` | Number of members in each group |
| `_members` | Concatenated zero-based member indices |

The array prefix is `Senate` or `House`. SIS uses 650 sampled bills per chamber. Kuramoto uses the subset of 400 bills indexed by `Senate_sync_bills` in the combined Senate group list. Sampling uses seed 42.

## Generated networks

[Network generators](../CODE/experiments/contagion/networks.py) construct random, preferential attachment and small-world group layers. [Station removal](../CODE/experiments/percolation/) uses synthetic routes inspired by [London multiplex transport](https://manliodedomenico.com/data.php). The other synthetic simulations generate their own groups at runtime.

## Contact data

The optional contact modules read three files from [SocioPatterns](https://sociopatterns.org/). From the repository root, download them into a local folder and leave the compressed files intact.

```bash
mkdir -p data
for file in HighSchool2013_proximity_net.csv.gz HighSchool2013_metadata.txt hospital_lyon_contacts.dat.gz; do
  curl -fL "https://sociopatterns.org/assets/data/$file" -o "data/$file"
done
```

- [High school contacts](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/) by Mastrandrea and collaborators. Use the proximity file and class metadata together.
- [Lyon hospital ward contacts](https://sociopatterns.org/datasets/hospital-ward-dynamic-contact-network/) by Vanhems and collaborators. Use the hospital proximity file.

SocioPatterns distributes both datasets under [CC BY-NC-SA 3.0](https://creativecommons.org/licenses/by-nc-sa/3.0/). Credit the data creators when using their datasets. The input files stay outside version control.

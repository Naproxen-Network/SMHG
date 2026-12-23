# Sources for the 13 structural benchmarks

This index follows Section S2 of the Supplementary Information. Four networks use recorded group memberships, one aggregates measured contacts, and eight use generated groups. The structural comparisons assign independent `Beta(2, 5)` weights to each fixed topology.

The repository includes selected core analyses. It does not include scripts to build all 13 networks. See the [README](../README.md) for the available analyses and input files.

## Recorded group memberships

| Network and source | How groups and layers were formed |
| --- | --- |
| [U.S. Senate](https://www.cs.cornell.edu/~arb/data/) | The two layers contain 315 committee rosters and 650 uniformly sampled bills. Each bill groups its sponsor and cosponsors. |
| [U.S. House](https://www.cs.cornell.edu/~arb/data/) | The same procedure retained 340 committee rosters and sampled 650 bills without replacement. |
| [MAG-10](https://www.cs.cornell.edu/~arb/data/cat-edge-MAG-10/) | Each paper contributes its author list to one of ten conference layers. The loader drops one anomalous label row. |
| [IMDb](https://developer.imdb.com/non-commercial-datasets/) | Feature films from 2000 onward contribute casts of at least two performers. The first qualifying genre assigns each film to one of eight layers. |

For both chambers, the committee and bill files use different identifiers. The analysis matches parsed names, with first initials and party as fallbacks. Unresolved entries stay in a single layer.

[congress.npz](../CODE/data/congress.npz) stores only integer node counts, group counts by layer, group sizes and member indices. The [SIS simulations](../CODE/experiments/contagion/) use 650 bills per chamber. [Senate synchronization](../CODE/experiments/kuramoto/) uses the same 315 committees and the 400 bill groups indexed by `Senate_sync_bills` in the combined Senate group list. Both samples use seed 42. All 412 Senate node positions contribute to coherence, including 16 isolated after sampling.

## Groups aggregated from measured contacts

The [SocioPatterns high-school study](https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/) supplies 20-second proximity records for five weekdays. The structural benchmark uses one layer per day. Within each nonoverlapping 10-minute bin, every connected component of at least two students becomes a group. Two members can belong to the same component without direct contact.

## Source-informed reconstructions

The linked sources guide the choice of entities, layers and interaction patterns. The study generated the group memberships below. Results depend on those construction choices.

| Network and source | How groups were generated |
| --- | --- |
| [SocioPatterns primary school](https://sociopatterns.org/datasets/primary-school-temporal-network-data/) | Divide 240 model students among ten classes. Sample groups within classes and across two or three classes. |
| [BBC Pandemic, Haslemere](https://datacompass.lshtm.ac.uk/id/eprint/2319/) | Sample groups from simulated households, workplaces and community sites. |
| [Web of Life](https://www.web-of-life.es) | Generate visitor groups around plants and parasite groups around hosts. Some groups span multiple plants or hosts. |
| [Interaction Web Database food web](http://www.ecologia.ib.usp.br/iwdb/) | Assign species to three trophic levels and generate groups linked by predation or competition for shared resources. |
| [Human Connectome Project](https://www.humanconnectome.org/study/hcp-young-adult/data-releases) | Partition 100 model cortical regions into six modules. Sample structural, alpha and beta assemblies within and across modules. |
| [NeuroData / Open Connectome](https://neurodata.io/project/ocp/) | Place 300 model neurons along a line. Chemical synapses connect nearby and distant neurons, while gap junctions are local. |
| [London multiplex transport](https://manliodedomenico.com/data.php) | Generate synthetic stations and routes for the Tube, Overground and DLR. Group consecutive stops in segments of three to five. |
| [European air transport](https://manliodedomenico.com/data.php) | Sample hub-and-spoke bundles and multi-stop routes across three airline layers, with 5% of model airports designated as major hubs. |

## Separate contact forecasts

The high-school and Lyon ward forecasts estimate durations and persistence from measured contacts. They identify maximal cliques in 20-second frames and sum their durations over five-minute windows. The ward analysis also uses observed cross-role contacts. The ward is outside the 13 structural benchmarks.

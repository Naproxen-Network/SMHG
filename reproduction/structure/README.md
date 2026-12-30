# Structural analyses, growth and station removal

Run these commands from the repository root. Figures are regenerated from the numerical outputs in [data](data/) or from seeded network construction. Plots are written to `reproduction/results/`. The scripts use the original simulation file names internally. Use the figure mapping below to select experiments. The fonts, panel assembly and labels may differ from the typeset article.

| Article | Plot command after python reproduction/structure/ | Numerical source |
| --- | --- | --- |
| Fig. 1 | fig_intro.py and fig1_features.py --output results/features.pdf | Illustrative topology in data/fig_intro, with coordinates, group memberships and connectors |
| Fig. 2 | fig_congress_unified.py | congress.py checks the six arrays per chamber in fig6_data and fig7_data |
| Fig. 3 | fig_multilayer_vis.py | [Domain-inspired network generators](../core/cross_domain_loaders.py) |
| Fig. 4 and Table S3 | fig_percolation.py followed by london/plot_london_centrality.py | london/run_london_centrality.py reuses the archived tie order and includes the clique eigenvector control. The final figure is london.pdf. |
| Fig. S1 | fig_s1.py | exp_ablation.py uses average ranks for ties |
| Fig. S2 | fig2_new.py | exp_fig2.py and exp_fig3.py |
| Fig. S3 | fig4_new.py | exp_fig4.py |
| Fig. S4 | fig5_new.py | exp_fig5.py |
| Fig. S5 | fig8.py | exp_fig8.py |
| Figs. S6 and S7, contagion part of Table S4 | fig_dynamics.py | ../core/exp_dynamics.py generates dynamics_data.json |

For example, the following commands verify the Congressional calculations and render the corresponding panels.

```sh
python reproduction/structure/congress.py
python reproduction/structure/fig_congress_unified.py
python reproduction/structure/fig_s1.py
```

For independent simulations run numerical scripts on a working copy. They write to the same data filenames as the supplied reference outputs. For the third-party datasets and the reconstructed network specifications in Table S1, see [layers](../layers/).

## Congressional samples

The source affiliations come from the [U.S. Congress committee and bill datasets](https://www.cs.cornell.edu/~arb/data/). The [loader](../core/senate_loader.py) matches profile names and retains unmatched nodes separately. The supplied [numeric incidence archive](../core/chambers.json) contains index lists and counts without profiles or names. Sampling uses seed 42. To rebuild from external profiles, pass the directory containing the chamber subfolders as base_dir to the corresponding builder.

* Fig. 2 uses 800 bills per chamber. The archived figure data contain 500 weight draws with seed 99, rounded to six decimals. The checker recomputes all 7,089,000 values.
* Table S1 and the contagion benchmarks use 650 bills per chamber. Fig. S1 uses the 650-bill Senate sample.
* The synchronization sweep samples 400 bills in each chamber.

The layer size matters for comparisons. The archive retains the three sampled incidence lists independently.

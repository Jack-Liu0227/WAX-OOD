# Supplementary Figure 18 source data

Metrics table of the matched Ti leakage experiment, read by `plot_figure_S18.py`.

`Figure_S18_model_metrics.csv` is a byte-preserving copy of the exported metrics
table (`data.csv` of the first bundle draft, kept as `_support/data.csv`). One row
per (model, property, cohort) with 51 alloys per cohort:

| column group | meaning |
| --- | --- |
| `family`, `model` | baseline family and the eleven conventional model ids used by the figure |
| `target`, `test_set`, `n_samples` | property, cohort (`old_test` / `new_test`) and cohort size |
| `mae`, `rmse`, `r2`, `mape` | error metrics; only `mae` is plotted |
| `metrics_file` | provenance path of the per-model `final_evaluation_metrics.json` upstream record (not read at render time) |
| `gpt_new_mean_mae`, `gpt_old_mean_mae`, `gpt_new_std`, `gpt_old_std` | GPT-5.5's own MAE and s.d. on each cohort, repeated on every row |
| `rel_gap_pct`, `is_best` | convenience columns of the export, not read by the figure |

Every number the figure prints — including the s.d. of the conventional
%-changes, the z statistic and its p value — is recomputed from `mae` and the
four GPT-5.5 columns; nothing is transcribed by hand.

`provenance.json` records the upstream root, the SHA-256 of each of the 22
upstream metrics JSON records, the estimator definition, the library versions and
the git revision. The upstream `output/ti_leakage_matched/` tree is untouched.

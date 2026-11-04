# Supplementary Figure S3 source data

This bundle is the formal independent task-wise variance decomposition for the
same eight-task, 960 model-environment records used by main Figure 2d. Figure
2c remains the pooled benchmark-level result; Figure S3 is a complementary
within-task analysis with a different estimand.

## Files

- `Figure_S3a.csv`: 48 independent task-wise top-level R² shares and bootstrap intervals (8 tasks x 6 blocks).
- `Figure_S3a_pattern_detail.csv`: 32 independent task-wise WaX descriptor shares and intervals (8 tasks x 4 descriptors).
- `Figure_S3b.csv`: 160,000 accepted bootstrap estimates (2,000 replicates x 80 top-level/detail rows).
- `Figure_S3_source_data.xlsx`: the same canonical tables on worksheets `a`, `a_pattern_detail`, and `b`.
- `analysis_metadata.json`: calculation contract, task-wise completeness checks, and bootstrap settings.
- `analysis_notes.md`: interpretation and numerical results.
- `provenance.json`: source paths, SHA-256 hashes, row/column counts, figure identity, and the relationship to Figure 2d.

## Independent task-wise estimand

The decomposition uses the same records as Figure 2d:

```text
8 tasks x 10 environments x 12 models = 960 records
```

The outcome is raw-scale NRMSE. For each task separately, the model is fitted
with an intercept and 12 model identities as fixed effects (one reference
model plus 11 dummy variables):

```text
NRMSE_(m,e,t) = alpha_t + sum_j gamma_(j,t) I(m=j) + epsilon_(m,e,t)
```

The baseline contains no task dummy, Rx, Ry, WaX pattern, or interaction. For
task t, SST_t is the sum of squared deviations from the task mean and
SSE_model,t is the residual sum of squares from this intercept-plus-model fit;
the displayed model-fixed-effects value is 100 * (1 - SSE_model,t/SST_t).
The subsequent decomposition adds the following four predictor blocks:

```text
Model fixed effects within task
Covariate shift: z_task(Rx)
Target shift: z_task(Ry)
WaX pattern: z_task(pattern_distance) + z_task(hhi)
             + z_task(top1_share) + z_task(composition_share)
Interaction: z_task(Rx) * z_task(Ry)
Residual: full-model residual
```

The predictor standardization uses the ten unique environment rows within each
task and is held fixed across bootstrap replicates. The outer Shapley
calculation averages all 24 orders of the four high-level predictor blocks. The
WaX pattern block is expanded using all 24 orders of its four descriptors within
each outer context. Because each fit is an ordinary least-squares projection
within one task, all R² increments are non-negative apart from numerical
round-off, and every task's top-level shares sum to 100%.

## Relationship to Figure 2d

Figure 2d is a pooled 960-record decomposition with `Task + model fixed effects`
and pooled predictor scaling. Figure S3 instead fits each task independently
with `Model fixed effects`. Therefore S3 task-wise shares are not expected to
sum to Figure 2d percentages, and no pooled reconciliation is claimed. The two
figures answer different questions:

- Figure 2d: how the total variance is allocated across the full benchmark.
- Figure S3: how each task's own variance is allocated when that task is fitted
  independently.

The right-hand panel expands the independent task-wise `WaX pattern` segment
into its four descriptors. It is not a second pooled Figure 2d estimate.

## Bootstrap and reproduction

Bootstrap draws resample ten complete environment clusters within each task,
retaining all 12 model rows in every selected cluster. Rank-deficient resamples
are evaluated using their valid least-squares QR projection; this avoids
silently discarding the ordinary cluster bootstrap draws. The formal run uses
2,000 accepted replicates with seed 42 and 0 rejected attempts.

From the repository root:

```text
Rscript manuscript/paper/plot/plot_figure_S3.R
```

The compatibility command below forwards to the same R workflow:

```text
python -B manuscript/paper/plot/plot_figure_S3.py
```

All formal Figure S3 calculation, bootstrap, drawing, and rendering are
performed by R. The formal PNGs are written to both
`source_data/Figure_S3/Figure_S3.png` and
`supplementary_figures/Figure_S3.png`.

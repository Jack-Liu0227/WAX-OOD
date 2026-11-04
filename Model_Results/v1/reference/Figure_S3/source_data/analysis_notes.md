# Figure S3 independent task-wise R² decomposition

## Status

This is the formal independent task-wise decomposition corresponding to the
same eight tasks and 960 model-environment records used in main Figure 2d. It
is not a task-wise redistribution of the pooled Figure 2d values.

## Analysis contract

- Outcome: raw-scale NRMSE.
- Records: 8 tasks x 10 environments x 12 models = 960 model-environment rows.
- Per-task fit: intercept + 12 model identities as fixed effects.
- Outer blocks: Covariate shift, Target shift, grouped WaX pattern, and Interaction.
- WaX pattern members: pattern distance, HHI, top-1 share, and composition share.
- Scaling: each raw predictor is standardized using the ten unique environment
  rows within its task; the scale is held fixed across bootstrap replicates.
- Outer and inner allocations: exact 24-order Shapley averages.
- Bootstrap: 2,000 complete environment-cluster draws within each task, retaining
  all 12 model rows per selected environment; accepted = 2,000, rejected = 0.

## Top-level independent task-wise shares

Values are percentages of the total NRMSE variance within each independently
fitted task. Every row sums to 100%.

| Task | Model fixed effects | Covariate | Target | WaX pattern | Interaction | Residual |
|---|---:|---:|---:|---:|---:|---:|
| Al-UTS | 3.9 | 6.2 | 34.9 | 25.5 | 9.6 | 19.9 |
| HEA-El | 10.1 | 6.7 | 4.2 | 5.1 | 6.3 | 67.6 |
| HEA-UTS | 11.6 | 5.3 | 10.0 | 5.8 | 2.6 | 64.7 |
| Matbench Steel-YS | 4.4 | 3.3 | 60.5 | 7.0 | 15.4 | 9.4 |
| Steel-El | 4.4 | 6.3 | 33.8 | 22.4 | 20.1 | 12.9 |
| Steel-UTS | 4.9 | 4.8 | 44.7 | 29.2 | 5.7 | 10.6 |
| Ti-El | 2.3 | 14.1 | 28.7 | 17.5 | 24.2 | 13.0 |
| Ti-UTS | 6.8 | 6.1 | 22.1 | 21.8 | 6.0 | 37.2 |

No independent task-wise top-level or WaX descriptor allocation is materially
negative. This follows from the monotonicity of nested least-squares R² within
each task; coefficients themselves may still be negative.

## WaX pattern descriptor detail

The right panel of Figure S3 expands the task-wise WaX pattern allocation. The
four descriptor shares below sum to the corresponding WaX pattern value in the
top-level table.

| Task | Pattern distance | HHI | Top-1 share | Composition share | WaX pattern total |
|---|---:|---:|---:|---:|---:|
| Al-UTS | 9.6 | 5.0 | 6.2 | 4.7 | 25.5 |
| HEA-El | 2.0 | 1.3 | 1.1 | 0.8 | 5.1 |
| HEA-UTS | 0.7 | 1.4 | 1.7 | 2.0 | 5.8 |
| Matbench Steel-YS | 1.8 | 2.5 | 2.6 | 0.2 | 7.0 |
| Steel-El | 3.1 | 2.4 | 3.1 | 13.8 | 22.4 |
| Steel-UTS | 10.6 | 7.9 | 5.5 | 5.2 | 29.2 |
| Ti-El | 4.9 | 5.2 | 4.8 | 2.5 | 17.5 |
| Ti-UTS | 7.4 | 4.7 | 5.7 | 4.0 | 21.8 |

## Figure 2d boundary

Figure 2d remains the pooled raw-scale decomposition with `Task + model fixed
effects`. It reports the benchmark-level variance allocation:

| Block | Figure 2d (%) |
|---|---:|
| Task + model | 12.561 |
| Covariate shift | 0.862 |
| Target shift | 36.315 |
| WaX pattern | 1.156 |
| Interaction | 1.107 |
| Residual | 47.999 |

These values are unchanged. They should not be compared as if they were the
sum or weighted average of the independent task-wise S4 percentages, because
the baseline, fit scope, and R² denominator differ. Figure 2d answers the
benchmark-level question; Figure S3 answers the within-task question.

## Interpretation boundary

The S4 bars are predictive variance allocations, not causal effects or feature
importance scores. Non-negative R² allocation does not imply that every fitted
coefficient is positive. Conversely, the previous pooled task-SSE visualization
could contain signed task-level allocations because a pooled coefficient can
improve total SSE while worsening the SSE of one task; that signed estimand is
no longer used for the formal Figure S3.

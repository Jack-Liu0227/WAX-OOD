## Offline acquisition workflow

This package runs a label-safe offline active-learning experiment on the
existing LOCO split artifacts. It does not regenerate splits or write to source
datasets.

For every LOCO fold and partition seed, build_manifest_bundle creates four
mutually exclusive roles:

- t0: the non-held-out LOCO rows after a fixed RandCV test is removed
- acquisition_pool: the selected subset of the held-out cluster
- evaluation: the untouched held-out rows
- randcv_test: the fixed random-CV evaluation rows

The policy feature view contains only the configured X-space columns. A
candidate target is read only after select returns its ID. The only exception
is oracle_error, which is an explicitly marked diagnostic upper bound and is
never part of the primary comparison.

### Run

From the repository root:

    python -B -m scripts.acquisition_analysis.run_acquisition --config configs/acquisition_example.yaml
    python -B -m scripts.acquisition_analysis.run_acquisition --config configs/acquisition_full.yaml

The full command is resumable. A run directory is versioned by run_name; a
different config cannot reuse an existing directory. Use --no-resume to
require a new output directory.

### Policies and geometry

`wax_contribution` is the primary WaX policy. It ranks the current candidate
pool by the uniform-mass target intensity `m * R_l / W_x`, with raw relevance,
share and intensity stored before labels are revealed. `transport_marginal` is
a separately named transport-rematching sensitivity and is not described as
published WaX attribution.

The prediction model and policy space are refitted with current-train-only
preprocessing at every budget. A second preprocessor is fitted once on `t0`
and then frozen. All reported `support_closure_reference` values use this fixed
coordinate system, so changes cannot be caused by round-to-round scaler drift.

Random policies may use multiple `random_acquisition` seeds. Deterministic
policies use the separate `acquisition` seed list only for stable tie breaking.

### Output schema

Each run writes independent long tables:

- acquisition_manifest.csv: role assignment and IDs only; no target column
- acquisition_runs.csv: one row per policy, round, budget, split, seed tuple
- selected_samples.csv: selected IDs and revealed targets after selection
- policy_scores.csv: every candidate score before reveal
- metric_summary.csv: MAE, RMSE, NRMSE, relative OOD MAE, OOD degradation
  ratio/gap/closure, fixed-reference and dynamic support metrics, normalized
  relative-MAE AULC, target-extreme and Ry negative-control metrics
- failure_log.csv: failed or interrupted combinations with traceback

run_config.json, environment.json, schema.json, workflow_summary.json and
checkpoints/<run_id>.json provide the configuration, package/Git environment,
field contract and resume state. Tables are written atomically and upserted by
stable keys.

The primary full configuration contains only WaX contribution, uncertainty and
random. `configs/acquisition_secondary.yaml` runs k-center and the explicitly
label-using oracle diagnostic on a smaller paired design for supplementary
context. All policies use the same immutable manifest and evaluation trajectory.

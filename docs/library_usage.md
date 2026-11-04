# Library usage

This page is a reference for the reusable modules in `src/`. It covers the
common path: compare two data frames, inspect the result, and build set, group,
feature, and sample tables.

## Install the package

```powershell
python -m pip install -e ".[dev]"
```

Install material-representation extras when you need OFM or text embeddings:

```powershell
python -m pip install -e ".[dev,materials-representations]"
```

## Compare two sets

`WaxPipeline.analyze` expects two pandas DataFrames and an explicit feature list.
The frames can have different row counts. Their indexes become the source and
target sample identities.

```python
import pandas as pd

from wax import OTConfig, PreprocessConfig, WaxPipeline

source = pd.DataFrame(
    {"geometry": [0.0, 1.0, 2.0], "process_rate": [1.0, 1.5, 2.0]},
    index=["source-0", "source-1", "source-2"],
)
target = pd.DataFrame(
    {"geometry": [1.0, 2.0, 3.0], "process_rate": [1.5, 2.0, 2.5]},
    index=["target-0", "target-1", "target-2"],
)

pipeline = WaxPipeline(
    preprocess=PreprocessConfig(
        scaler="standard",
        missing="raise",
        fit_scope="joint",
    ),
    ot=OTConfig(solver="exact", p=1.0, q=2.0),
)
result = pipeline.analyze(
    source,
    target,
    feature_cols=["geometry", "process_rate"],
)
```

The default `PreprocessConfig` is safe for general use. Set `fit_scope="train"`
when the source frame is the fitting reference and the target frame must not
affect the scaler or imputer. `OTConfig(solver="sinkhorn", reg=...)` selects
the regularized solver. Exact transport runs on CPU; the pipeline uses the
selected device for iterative transport and attribution work.

Read the primary outputs with `WaxResult`:

```python
print(result.distance)
print(result.to_frame("features"))
print(result.to_frame("source"))
print(result.to_frame("target"))
print(result.to_frame("pairs"))
print(result.to_frame("coupling"))
```

`to_frame("features")` includes relevance and direction columns. The dense
pair and coupling tables can be large. Use the dense-memory budget in
`AttributionConfig` before running on large sets.

## Analyze row groups from one frame

`analyze_groups` selects two values from one grouping column and then runs the
same source-to-target calculation:

```python
combined = pd.concat(
    [source.assign(split="source"), target.assign(split="target")],
    axis=0,
)

result = pipeline.analyze_groups(
    combined,
    group_col="split",
    source_group="source",
    target_group="target",
    feature_cols=["geometry", "process_rate"],
)
```

Pass `weight_col` when each row has a positive mass. The source and target
weight vectors are normalized and validated at the pipeline boundary.

## Analyze named subset pairs

Use `analyze_group_pairs` when the subsets are already available:

```python
group_results = pipeline.analyze_group_pairs(
    {
        "early_rows": (source.iloc[:2], target.iloc[:2]),
        "late_rows": (source.iloc[2:], target.iloc[2:]),
    },
    feature_cols=["geometry", "process_rate"],
)
```

Each mapping value must be a `(source_subset, target_subset)` pair. The group
name stays outside `WaxResult`, so the result object remains dataset-agnostic.

## Build decomposition tables

`WaxResult.decompose` returns a `DecompositionTables` object:

```python
tables = result.decompose(
    feature_groups={
        "geometry": ["geometry"],
        "process": ["process_rate"],
    },
)

tables.set_level       # one row for the full source-to-target distance
tables.group_level     # feature-group aggregates
tables.feature_level   # one row per feature
tables.sample_level    # source and target sample relevance
tables.checks          # conservation residuals
```

All declared feature groups must be nonempty and non-overlapping. Unassigned
features appear in an `unassigned` row. The function raises an error when the
feature or group sums do not conserve the set distance.

Group target samples when you need a second sample-level view:

```python
tables = result.decompose(
    feature_groups={"geometry": ["geometry"], "process": ["process_rate"]},
    sample_groups={
        "near_target": ["target-0", "target-1"],
        "far_target": ["target-2"],
    },
)
```

Merge independent subset results with the helper function:

```python
from wax import merge_group_results

merged = merge_group_results(group_results, set_name="all_subsets")
```

The merged row is the sum of the supplied group distances. The caller must
ensure that the subset pairs are disjoint when the merged row represents a
single additive set.

## U-WaX and learned subspaces

Use `result.uwax` for user-defined orthogonal feature groups:

```python
uwax = result.uwax(
    {
        "geometry": ["geometry"],
        "process": ["process_rate"],
    }
)
print(uwax.subspace_relevance)
```

Use `result.learn_subspaces` to learn transport-relevant subspaces:

```python
learned = result.learn_subspaces(
    n_subspaces=2,
    subspace_dim=1,
    r=3,
)
print(learned.subspace_relevance)
```

U-WaX requires the configuration supported by the implementation. The result
metadata records the solver, preprocessing state, attribution mode, feature
order, and device.

## Regression and Figure 2c/2d calculations

The top-level `regression.py` module is independent of any dataset or figure:

```python
from regression import cluster_bootstrap, fit, shapley, standardize

model = fit(
    frame,
    response="response",
    predictors=["covariate_shift", "target_shift"],
    effects={"task_id": "task"},
)

standardized, scaling = standardize(
    frame,
    ["covariate_shift", "target_shift"],
    environment="environment_id",
)

shares = shapley(
    frame,
    response="response",
    blocks={
        "covariate": ["covariate_shift"],
        "target": ["target_shift"],
    },
    effects={"task_id": "task"},
)
```

`scripts/analysis/paper.py` combines the regression module with WaX-derived
tables for the Figure 2c/2d source data. The reusable calculation is in
`src/regression.py`; paper-specific table contracts stay in `scripts/` and
`configs/paper.yaml`.

## Density confidence from retrieved samples

`DensityConfidenceEstimator` fits preprocessing, KDE, and tier thresholds on
retrieved samples only:

```python
from density_confidence import DensityConfidenceEstimator

estimator = DensityConfidenceEstimator()
scores = estimator.fit_score(retrieved_frame, test_frame)
```

The returned frame contains `log_density`, `density`, `confidence`, and
`confidence_tier`. Use `fit` and `score` separately when you need to score more
than one test batch with the same retrieved reference.

The workflow adapter is `scripts.analysis.confidence.compute_retrieval_confidence`.
Pass `sample_id` when the test frame has an ID column that should become the
result index.

## Training-size OOD

The package `training_size_ood` contains deterministic split and aggregation
primitives migrated from BERT_ML:

```python
from training_size_ood import TrainingSizeOODConfig, iter_training_run_keys

config = TrainingSizeOODConfig(
    proximity_csv="proximity.csv",
    training_fractions=(0.2, 0.5, 1.0),
    repeats=5,
)
print(list(iter_training_run_keys(config)))
```

The package preserves training subset seeds, sample-identity hashes, fixed test
partitions, canonical prediction checks, and degradation-ratio definitions.
Model-specific execution adapters stay under `scripts/` and are not imported
when the package is loaded.

## Configuration

`configs/wax.yaml` contains sections for:

- WaX preprocessing, transport, attribution, and memory limits;
- two-space severity workflow settings used by scripts;
- decomposition group declarations and conservation checks;
- density-confidence bandwidth and tier settings;
- training-size OOD fractions, repeats, and random seeds.

Core Python functions accept explicit objects and do not read configuration
files implicitly. Dataset paths, task names, feature roles, and output roots
belong in `configs/datasets.yaml` or an explicit analysis specification.

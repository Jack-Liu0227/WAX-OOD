# WaX and U-WaX Analysis

Use the `wax` package and `scripts.analysis.run` to quantify dataset shift between a source table and a target table using optimal transport (OT), and decompose that distance across feature groups, individual features, samples, transport pairs, and orthogonal subspaces (`U-WaX`). WaX relevance measures how transport cost distributes in the fitted model and coupling—**do not interpret relevance as causality, predictive confidence, or counterfactual intervention gain**.

## Prerequisites and Installation

Install the core package from the repository root (see [Installation](installation.md)):

```powershell
python -m pip install -e ".[dev]"
```

`wax` is dataset-agnostic: never assume implicit feature roles or alloy families. Supply numeric feature columns explicitly via Python or a YAML specification.

## Quickstart

Run a self-contained WaX analysis and four-level decomposition in Python:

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
    preprocess=PreprocessConfig(scaler="standard", missing="raise", fit_scope="joint"),
    ot=OTConfig(solver="exact", p=1.0, q=2.0),
)
result = pipeline.analyze(source, target, feature_cols=["geometry", "process_rate"])
print("WaX distance:", result.distance)

tables = result.decompose(
    feature_groups={"geometry": ["geometry"], "process": ["process_rate"]}
)
print(tables.group_level)
print(tables.feature_level)
```

## Concepts and Options

### Preprocessing (`PreprocessConfig`)

- `fit_scope`: `"joint"` fits scaling/imputation across combined analysis inputs; `"train"` fits strictly on `source_df` to avoid evaluation leakage.
- `scaler`: `"none"`, `"standard"`, `"robust"`, `"minmax"`, `"custom"` (requires `custom_scaler`), or a scikit-learn-compatible transformer.
- `missing`: `"raise"`, `"drop"`, `"median"`, `"custom"` (requires `custom_imputer`), or a custom imputer.
- `variance_floor_abs` / `variance_floor_rel`: non-negative variance floors preventing division by near-zero spread.

### Optimal transport (`OTConfig`) and attribution (`AttributionConfig`)

| Component | Key options | Notes |
| --- | --- | --- |
| `OTConfig` | `solver="exact"` or `"sinkhorn"`, `p>=1.0`, `q>=1.0`, `reg>0` | `reg` is required when `solver="sinkhorn"` |
| `AttributionConfig` | `mode="gradient"` or `"coupling_conditioned"`, `alpha`, `beta`, `max_dense_bytes` | Raises `DenseMemoryError` if dense pair matrices exceed `max_dense_bytes` (default 1 GiB) |
| `UWaXConfig` | `enabled`, `r>=1.0`, `restarts`, `random_state`, `learning_rate`, `max_iter`, `tol`, `patience` | Controls orthogonal subspace decomposition via `result.uwax(...)` and `result.learn_subspaces(...)` |

## API and CLI Reference

### Python API (`src/wax/`)

Public exports in [src/wax/__init__.py](../../src/wax/__init__.py):

- `WaxPipeline(preprocess=None, ot=None, attribution=None, uwax=None, device="auto")`
  - `.analyze(source_df, target_df, *, feature_cols, source_weights=None, target_weights=None, coupling=None) -> WaxResult`
  - `.analyze_groups(df, *, group_col, source_group, target_group, feature_cols, weight_col=None, coupling=None) -> WaxResult`
  - `.analyze_group_pairs(groups, *, feature_cols, source_weights=None, target_weights=None) -> dict[str, WaxResult]`
- `WaxResult`
  - `.decompose(*, feature_groups=None, sample_groups=None) -> DecompositionTables` (`.set_level`, `.group_level`, `.feature_level`, `.sample_level`, `.checks`)
  - `.to_frame(kind="features")` (`"features"`, `"source"`, `"target"`, `"pairs"`, `"coupling"`, `"direction"`)
  - `.to_dict(include_dense=False)`
  - `.sample_feature_relevance(side="target")`, `.matched_feature_values(side="target")`
  - `.uwax(feature_groups) -> UWaXResult`, `.learn_subspaces(*, n_subspaces, subspace_dim=1, r=None)`
  - `.plot_feature_relevance(...)`, `.plot_sample_relevance(...)`, `.plot_pair_relevance(...)`
- `merge_group_results(...)` — combines named group results from `analyze_group_pairs` into a unified table.
- `analyze_shift_response(frame, *, target, predictors=(), effects=None, interactions=(), standardize_fields=(), environment_col=None, weights_col=None, blocks=None, nested_blocks=None, cluster=None, strata=None, bootstrap_replicates=0, seed=42, use_fwl=True) -> ShiftResponseResult` — fits any continuous target against WaX/shift descriptors with FWL fixed-effect projection, optional cluster bootstrap, and nested Shapley $R^2$ decomposition (see [Regression models and attribution](regression_models.md)).

### CLI (`scripts.analysis.run`)

```powershell
python -B -m scripts.analysis.run --spec path/to/spec.yaml --settings configs/wax.yaml --output Model_Results/analysis/my-run
```

| Flag | Default | Description |
| --- | --- | --- |
| `--spec` | required | YAML specification declaring `task_id`, `dataset`, `target`, `train`, `test`, and `features` |
| `--settings` | `configs/wax.yaml` | WaX configuration YAML containing the `wax:` section |
| `--output` | `Model_Results/analysis` | Isolated output directory (must not overlap `train`/`test` or protected repo directories) |

## Inputs, Configuration, and Outputs

### Explicit YAML specification (`--spec`)

`train` and `test` paths resolve relative to the spec file's parent directory. Both CSVs must contain a unique non-empty `ID` column, the numeric `target`, and all listed finite numeric feature columns with zero ID overlap between train and test:

```yaml
task_id: toy-shift
dataset: toy-dataset
target: response
train: train.csv
test: test.csv
features:
  geometry: composition
  process_rate: process
```

Default runtime settings live in [configs/wax.yaml](../../configs/wax.yaml) (`fit_scope: train`, `missing: median`, `attribution_mode: coupling_conditioned`, `p: 1.0`, `q: 2.0`, `solver: exact`).

### CLI outputs

Running `scripts.analysis.run` writes atomic outputs into `--output`:
- `sample_contributions.csv` — per-sample relevance and overall `wax_distance`
- `feature_contributions.csv` — per-feature relevance and role breakdown
- `manifest.json` — `schema_version`, input SHA-256 digests, feature roles, preprocessing metadata, and distance
- `cache/` — content-addressed WaX cache artifacts

## End-to-End Workflows

### Compare multiple subsets and run U-WaX subspace attribution

```python
import pandas as pd

from wax import OTConfig, PreprocessConfig, UWaXConfig, WaxPipeline, merge_group_results

df = pd.DataFrame(
    {
        "cohort": ["ref", "ref", "cand_a", "cand_a", "cand_b", "cand_b"],
        "f1": [0.1, 0.2, 1.1, 1.3, 0.2, 0.3],
        "f2": [1.0, 1.1, 1.0, 1.2, 3.0, 3.2],
    },
    index=[f"s{i}" for i in range(6)],
)

pipeline = WaxPipeline(
    preprocess=PreprocessConfig(scaler="standard", fit_scope="train"),
    ot=OTConfig(solver="exact", p=2.0, q=2.0),
    uwax=UWaXConfig(enabled=True, restarts=3, random_state=0),
)
ref = df[df["cohort"] == "ref"]
pair_results = pipeline.analyze_group_pairs(
    {"cand_a": (ref, df[df["cohort"] == "cand_a"]), "cand_b": (ref, df[df["cohort"] == "cand_b"])},
    feature_cols=["f1", "f2"],
)
merged = merge_group_results(pair_results)
uwax_res = pair_results["cand_a"].uwax({"axis_1": ["f1"], "axis_2": ["f2"]})
print(merged)
print(uwax_res)
```

## Troubleshooting

- **`ValueError: External coupling shape must match the input DataFrames before preprocessing`**: Ensure any external `coupling` matrix matches `(len(source_df), len(target_df))` prior to `missing="drop"`.
- **`DenseMemoryError`**: Reduce sample size or increase `AttributionConfig(max_dense_bytes=...)` if pairwise matrices exceed 1 GiB.
- **`ValueError: Train and test sample identities overlap`**: Verify `ID` values in `train.csv` and `test.csv` are strictly disjoint and non-empty.
- **`ValueError: Output overlaps its source tables` / protected directory**: Point `--output` to a dedicated directory under `Model_Results/analysis/` or `output/`, never into `datasets/` or `Model_Results/v1/`.

## Related Documentation

- [Usage index](README.md)
- [Library usage compatibility hub](library.md)
- [Density confidence and OOD severity](confidence_and_severity.md)
- [Reusable modules (`src/README.md`)](../../src/README.md)

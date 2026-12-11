# Regression Models and Attribution

The repository provides two complementary regression toolkits: (1) dataset-agnostic least-squares regression, Frisch–Waugh–Lovell (FWL) orthogonalization, cluster bootstrap, and exact block-level/nested Shapley $R^2$ decomposition in [src/regression/](../../src/regression/__init__.py) (also exposed via `wax.analyze_shift_response` in [src/wax/response.py](../../src/wax/response.py)), and (2) unified predictive regression models under [src/model/](../../src/model/README.md) spanning classical numeric estimators, gradient-boosted trees, TabPFN adapters, LLM-based few-shot in-context regression (`FewShotRegressor`), and `Ry`-calibrated ensembles (`RyWeightedEnsembleRegressor`).

## Prerequisites and Installation

Base numeric models (`rf`, `extra_trees`, `gradient_boosting`, `ridge`, `mlp`, `gp`) and `src/regression/` require only the base install:

```powershell
python -m pip install -e ".[dev]"
```

Install optional extras for additional backends:

```powershell
python -m pip install -e ".[models-boosting]"   # xgboost, lightgbm, catboost, catboost_ensemble
python -m pip install -e ".[models-tabpfn]"     # tabpfn_api_2_5, tabpfn_numeric, tabpfn_text
```

For live LLM inference in `FewShotRegressor` (`mock=False`), export `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`). For remote TabPFN inference (`allow_remote: true`), export `TABPFN_API_KEY` or `PRIORLABS_API_KEY`.

## Quickstart

### Fit a unified predictive model and predict mean/uncertainty

```python
import numpy as np
import pandas as pd

from model import fit_model, load_model

X_train = pd.DataFrame(
    {"f1": [0.1, 0.4, 0.8, 1.2, 1.5, 1.9], "f2": [2.0, 2.1, 2.3, 2.5, 2.7, 2.9]},
    index=[f"tr-{i}" for i in range(6)],
)
y_train = np.array([10.0, 12.0, 15.0, 18.0, 20.0, 23.0])
X_test = pd.DataFrame({"f1": [0.6, 1.7], "f2": [2.2, 2.8]}, index=["te-0", "te-1"])

spec = {"name": "rf", "parameters": {"n_estimators": 50, "min_samples_leaf": 2}}
reg = fit_model(spec, X_train, y_train, sample_ids=list(X_train.index), seed=42)
pred = reg.predict_distribution(X_test)
print("mean:", pred.mean, "std:", pred.require_std())
```

### Run FWL-projected regression and Shapley decomposition (`src/regression/`)

```python
import pandas as pd

from regression import RelationSpec, decompose_variance, fit_relation

df = pd.DataFrame(
    {
        "y": [1.0, 2.1, 2.9, 4.2, 5.0, 6.1],
        "x_cov": [0.1, 0.3, 0.5, 0.7, 0.9, 1.1],
        "x_tgt": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2],
        "env": ["A", "A", "B", "B", "C", "C"],
    }
)
spec = RelationSpec(
    target="y",
    predictors=("x_cov", "x_tgt"),
    effects={"env": "env"},
    blocks={"covariate": ("x_cov",), "target": ("x_tgt",)},
)
model_fit = fit_relation(df, spec, use_fwl=True)
decomp = decompose_variance(df, spec)
print("R2:", model_fit.r2, "SE:", model_fit.standard_errors.to_dict(), "Shares:", decomp.shares)
```

## Concepts and Options

### Registered model backends (`model.create_model` / `model.fit_model`)

| Model key | Family | Uncertainty (`pred.std`) | Notes |
| --- | --- | --- | --- |
| `rf`, `extra_trees` | Tree ensemble | Tree spread (`ddof=0`; RF also supports `tree_std_ddof=1`) | Model dispersion, not calibrated predictive coverage |
| `gp` | Gaussian Process | Predictive std from registered Matérn 5/2 + WhiteKernel | Rejects custom `kernel` parameter |
| `ridge`, `mlp`, `gradient_boosting` | Point regressors | `None` (raises `UncertaintyUnavailableError` on `require_std()`) | Fitted with `StandardScaler` on training rows only |
| `xgboost`, `lightgbm`, `catboost` | Boosting point models | `None` | Requires `models-boosting` extra |
| `catboost_ensemble` | Multi-member CatBoost | Ensemble spread across `members` | Requires `models-boosting` extra |
| `tabpfn_api_2_5`, `tabpfn_numeric`, `tabpfn_text`, `tabpfn_local` | TabPFN adapters | Half-width of central 68% interval `(q84 - q16) / 2` | Remote modes require `allow_remote: true` and API key env var |
| `few_shot` | LLM in-context regressor | Parsed interval / multi-attempt dispersion | Supports `numeric`, `sparse`, `dense`, `reduced`, `hybrid` similarity retrieval and offline `mock: true` |
| `ry_weighted_ensemble` | `Ry`-calibrated ensemble | Weighted member variance (or calibrated `Set-Ry` scale) | Fits member `Ry`-error calibration curves on internal ID/OOD validation splits (`len(x) >= 10`); optional `Set-Ry` isotonic bias correction |
| `llmprop` | T5 pooling regressor | `None` | Network architecture module (`LLMPropRegressor`) |

### `FewShotRegressor` retrieval spaces

Configured via `parameters.similarity.space` (see [configs/models/few_shot.yaml](../../configs/models/few_shot.yaml)):
- `numeric` (`euclidean`, `cosine`, `manhattan`)
- `sparse` (TF-IDF over text representation)
- `reduced` (PCA-reduced numeric space)
- `dense` (dense embedding space via `embedding_model`)
- `hybrid` (weighted combination via `hybrid_weights`)

### `RyWeightedEnsembleRegressor` `Set-Ry` bias correction options

Configured in `parameters` (see [configs/models/ry_weighted_ensemble.yaml](../../configs/models/ry_weighted_ensemble.yaml)):
- `bias_correction`: `"none"` (default), `"isotonic_signed"` (two-sided monotone isotonic correction on signed target severity `(mu - median) / d_y`), or `"isotonic_directional"` (nonnegative `Set-Ry` upward correction on `max(0, mu - median) / d_y`).
- `bias_scope`: `"ensemble"` (post-weighting correction on `ry_only` output) or `"member"` (per-expert correction prior to `Ry` weighting).
- `calibrate_uncertainty`: `false` (default) or `true` to also fit `lambda_y` via K-fold Winkler score and conformal side multipliers `(q_lo, q_hi)` using `bias_fit_fraction`, `calibration_level`, `tuning_folds`, `lambda_grid`, and `sigma_floor_fraction`.

## API and CLI Reference

### `src/regression/`

- `RelationSpec(target, predictors=(), effects=None, interactions=(), standardize_fields=(), environment_col=None, weights_col=None, blocks={}, nested_blocks={})` — declarative dataset-agnostic model specification.
- `prepare_frame(frame, spec) -> tuple[pd.DataFrame, dict, tuple[str, ...]]` — validates inputs, standardizes requested fields, and computes interaction columns.
- `residualize(frame, target, predictors, effects=None, *, weights=None, tol=1e-10, allow_rank_deficient_effects=False) -> ResidualizedSystem` — partials out intercept and fixed effects via FWL orthogonal projection.
- `fit_residualized(system, predictors=None, *, tol=1e-10) -> ResidualizedFit` — fits residualized target on residualized predictors without intercept.
- `fit_relation(frame, spec_or_target, predictors=None, effects=None, *, weights=None, use_fwl=True, allow_rank_deficient_effects=False) -> RelationFit` — OLS/WLS relational fit returning `.coefficients`, `.effect_coefficients`, `.standard_errors`, `.t_values`, `.p_values`, `.r2`, `.adj_r2`, `.rmse`, and `.summary()`.
- `decompose_variance(frame, spec_or_target, blocks=None, effects=None, *, weights=None, nested_blocks=None) -> VarianceDecomposition` — FWL-accelerated exact block-level and optional within-block nested Shapley $R^2$ shares (`.to_frame()`).
- `bootstrap_relation(frame, spec_or_target, predictors=None, effects=None, *, cluster, strata=None, replicates=2000, seed=42, weights=None, use_fwl=True, ci_level=0.95) -> BootstrapResult` — stratified or unstratified cluster bootstrap returning `.draws` and `.summary`.
- `predict_partial_response(fit_result, design_matrix, *, vary_predictor, grid, zero_predictors=(), draws=None, ci_level=0.95) -> pd.DataFrame` — 1D partial response curve with optional bootstrap confidence intervals.
- Backward-compatible helpers: `design`, `fit`, `standardize`, `cluster_bootstrap`, and `shapley`.
- WaX convenience wrapper ([src/wax/response.py](../../src/wax/response.py)): `wax.analyze_shift_response(frame, *, target, predictors=(), ...)` returning `ShiftResponseResult`.

### `src/model/`

- `create_model(specification: dict, *, seed: int) -> RegressionModel` — `specification` must have exact keys `{"name", "parameters"}`.
- `fit_model(specification: dict, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str], seed: int) -> RegressionModel`
- `load_model(path: str | Path) -> RegressionModel` — restores `.joblib` artifact and verifies sidecar `.json` SHA-256 hash and feature schema.

### Benchmark CLI for `ry_weighted_ensemble`

```powershell
python -B -m scripts.analysis.benchmark_ry_ensemble `
  --data path/to/observations.csv `
  --specification configs/models/ry_weighted_ensemble.yaml `
  --target response `
  --id-column specimen `
  --features signal_a signal_b `
  --seeds 1 2 3 `
  [--jobs 10] [--resume]
```

And multi-model OOD benchmark CLI (reproduces `output/benchmarks/matbench_set_ry_comparison` when `models-boosting` is installed):

```powershell
python -B -m scripts.benchmarks.model_comparison.runner `
  --config configs/benchmarks/model_comparison/matbench_benchmark.yaml `
  --jobs 10 [--resume]
```

Regenerate report and 600 dpi figures from completed standalone Ry benchmark tables without refitting models:

```powershell
python -B -m scripts.analysis.report_ry_ensemble --results output/ry_ensemble_benchmark/observations
```

## Inputs, Configuration, and Outputs

- **Feature/target validation**: `X_train` and `X_test` must be DataFrames with matching column order and finite numeric values; `sample_ids` must be unique strings; `seed` must be passed via `fit_model(..., seed=...)` rather than inside `parameters` (`random_state`, `n_jobs`, etc. are rejected).
- **Model persistence**: `model.save("output/my_model/model.joblib")` writes `.joblib` weights plus a `.json` sidecar storing feature order, training IDs, input/target hashes, parameters, seed, and package versions.
- **Configuration templates**:
  - [configs/models/few_shot.yaml](../../configs/models/few_shot.yaml)
  - [configs/models/ry_weighted_ensemble.yaml](../../configs/models/ry_weighted_ensemble.yaml)
  - [configs/benchmarks/model_comparison/matbench_benchmark.yaml](../../configs/benchmarks/model_comparison/matbench_benchmark.yaml) & [matbench_models.yaml](../../configs/benchmarks/model_comparison/matbench_models.yaml)
- **`benchmark_ry_ensemble` outputs** (under `output/ry_ensemble_benchmark/<dataset-stem>/` or empty `--output`): `ID_random_holdout`, `OOD_low_to_high`, and `OOD_high_to_low` evaluation tables, `report_zh.md`, two 600 dpi PNG comparison plots, run manifest, and raw source tables.
- **`model_comparison.runner` outputs** (under configured `output` or `--output`): `checkpoint.sqlite`, `run_status.csv`, `raw_seed_metrics.csv`, `summary_metrics.csv`, `cross_task_summary.csv`, `paired_comparisons.csv`, `approach_b_ry_profile.csv`, `approach_b_weights.csv`, `raw/<task_id>/`, `manifest.json`, and 600 dpi PNG plots under `figures/`.

## End-to-End Workflows

### Save, reload, and run offline Few-Shot regression

```python
import numpy as np
import pandas as pd

from model import fit_model, load_model

X_tr = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0], "f2": [0.5, 0.6, 0.7, 0.8]}, index=["a", "b", "c", "d"])
y_tr = np.array([10.0, 20.0, 30.0, 40.0])
X_te = pd.DataFrame({"f1": [2.5], "f2": [0.65]}, index=["q1"])

spec = {
    "name": "few_shot",
    "parameters": {
        "similarity": {"space": "numeric", "metric": "euclidean", "top_k": 3},
        "llm": {"mock": True},
        "data_roles": {"feature_columns": ["f1", "f2"]},
    },
}
model = fit_model(spec, X_tr, y_tr, sample_ids=list(X_tr.index), seed=7)
print(model.predict_distribution(X_te).mean)
```

## Troubleshooting

- **`UncertaintyUnavailableError`**: Point models (`ridge`, `mlp`, `gradient_boosting`, `xgboost`, `lightgbm`, `catboost`, `llmprop`) set `std=None`. Switch to `rf`, `extra_trees`, `gp`, `catboost_ensemble`, `tabpfn_*`, `few_shot`, or `ry_weighted_ensemble` when an acquisition rule requires `require_std()`.
- **`ValueError: Specify seed through the model API`**: Remove `random_state`, `random_seed`, `seed`, `n_jobs`, or `thread_count` from `specification["parameters"]`.
- **`ValueError: Ry ensemble calibration needs at least 10 development rows`**: Provide at least 10 training samples (with `validation_fraction * n >= 2`) when fitting `ry_weighted_ensemble`.
- **`ValueError: Output directory must be empty` / `Output directory is not empty`**: Pass a new/empty `--output` directory (or `--resume` for checkpointed runs) so previous benchmark artifacts are never overwritten.
- **Skipped boosting models (`lightgbm`, `xgboost`, `ensemble_*`)**: Install the `models-boosting` optional dependency group (`uv sync --extra models-boosting` or `pip install -e ".[models-boosting]"`) or pass `--strict-backends` to fail fast instead of skipping unavailable backends.

## Related Documentation

- [Usage index](README.md)
- [Acquisition strategies and design campaigns](acquisition_strategies_and_campaigns.md)
- [Model module notes (`src/model/README.md`)](../../src/model/README.md)
- [Workflow commands](../development/workflows.md)

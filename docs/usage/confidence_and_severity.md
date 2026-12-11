# Density Confidence and OOD Severity

Use `density_confidence.DensityConfidenceEstimator` and `scripts.analysis.confidence` to assign reference-only density confidence scores and tiers to query/test samples, and use the severity helpers in `campaign.severity`, `campaign.coverage`, and `scripts.analysis.severity` to compute two-axis OOD severity coordinates ($R_x$, $R_y$). Both modules strictly isolate reference/training fitting from evaluated test rows to prevent target or confidence leakage.

## Prerequisites and Installation

Install the core package from the repository root (see [Installation](installation.md)):

```powershell
python -m pip install -e ".[dev]"
```

No optional extras are required for kernel density confidence or $k$-NN / Wasserstein severity metrics.

## Quickstart

Fit a `DensityConfidenceEstimator` exclusively on retrieved reference samples and score held-out test samples:

```python
import pandas as pd

from scripts.analysis.confidence import compute_retrieval_confidence

retrieved = pd.DataFrame(
    {"ID": ["r1", "r2", "r3", "r4"], "f1": [0.0, 0.2, 0.4, 0.5], "f2": [1.0, 1.1, 1.3, 1.4]}
)
test = pd.DataFrame(
    {"ID": ["t1", "t2"], "f1": [0.25, 3.0], "f2": [1.15, 4.5]}
)

scored = compute_retrieval_confidence(
    retrieved,
    test,
    feature_cols=["f1", "f2"],
    sample_id="ID",
)
print(scored[["log_density", "density", "confidence", "confidence_tier"]])
```

## Concepts and Options

### Reference-only density confidence (`DensityConfidenceConfig`)

- Fits an optional `StandardScaler` (`scaler="standard"` or `"none"`) and a `KernelDensity` estimator (`kernel="gaussian"`, Scott bandwidth by default when `bandwidth=None`) **only** on `retrieved`.
- Computes normalized continuous `confidence` in `[0, 1]` relative to the reference min/max log-density span.
- Assigns categorical `confidence_tier` (`High`, `Medium`, `Low`) using reference log-density quantiles (`lower_quantile=1/3`, `upper_quantile=2/3` by default). Test rows never shift thresholds.

### Two-axis OOD severity (`Rx`, `Ry`)

| Axis | Symbol / Functions | Definition & usage rule |
| --- | --- | --- |
| Covariate severity | `r_x`, `campaign.coverage.set_covariate_severity`, `set_covariate_transport` | Mean $k$-NN Euclidean distance in `StandardScaler_{L_t}` space normalized by leave-one-out median training spacing; also supports Wasserstein set-level transport (`Rx`) |
| Target severity | `r_y`, `campaign.severity.target_severity`, `directional_target_severity`, `signed_target_severity`, `set_target_severity` | $W_1$ distance (or signed/directional median deviation) from $\mu(x)$ (or realized $y$) to empirical training labels normalized by training label dispersion $d_y$. **Use $\hat{r}_y$ from $\mu(x)$ during acquisition; evaluate $r_y$ only after revealing true labels** |

## API and CLI Reference

### Density confidence API (`src/density_confidence.py`, `scripts/analysis/confidence.py`)

- `DensityConfidenceConfig(bandwidth=None, kernel="gaussian", scaler="standard", lower_quantile=1/3, upper_quantile=2/3)`
- `DensityConfidenceEstimator(config=None)`
  - `.fit(retrieved, *, feature_cols=None) -> DensityConfidenceEstimator` (requires $\ge 2$ retrieved rows)
  - `.score(samples, *, feature_cols=None) -> pd.DataFrame` (`log_density`, `density`, `confidence`)
  - `.assign_tiers(scores) -> pd.DataFrame` (adds `confidence_tier`)
  - `.fit_score(retrieved, samples, *, feature_cols=None) -> pd.DataFrame`
- `scripts.analysis.confidence.compute_retrieval_confidence(retrieved, test, *, feature_cols, config=None, sample_id=None) -> pd.DataFrame`

### Severity settings (`configs/wax.yaml` and `scripts/analysis/severity.py`)

In [configs/wax.yaml](../../configs/wax.yaml), `density_confidence:` sets default density options and `severity:` configures `WSettings` (`p=1.0`, `q=2.0`, `solver=exact`, `fit_scope=joint`, `y_fit_scope=train`, `attribution_mode=gradient`).

## Inputs, Configuration, and Outputs

- **Inputs**: `retrieved` and `test` DataFrames with matching finite numeric `feature_cols`; `retrieved` must contain at least 2 rows.
- **Metadata attached to `scored.attrs["density_confidence"]`**: `feature_names`, `thresholds` (`(low, high)` log-density cutoffs), and `reference_size`.
- **Outputs**: Copy of `test` indexed by `sample_id` (if given) with `log_density`, `density`, `confidence`, and `confidence_tier` columns appended.

## End-to-End Workflows

### Compute set-level covariate and target severity directly from `campaign`

```python
import numpy as np

from campaign import compute_coverage, set_covariate_severity, set_target_severity

X_train = np.array([[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [0.3, 0.2], [0.4, 0.4], [0.5, 0.5]])
y_train = np.array([1.0, 1.2, 1.3, 1.5, 1.7, 1.8])
X_cand = np.array([[0.25, 0.25], [2.5, 2.5]])
mu_cand = np.array([1.4, 4.0])

cov = compute_coverage(X_train, X_cand, k=3)
rx_set = set_covariate_severity(X_train, X_cand)
ry_set = set_target_severity(y_train, mu_cand)
print("Pointwise covered:", cov.covered, "Set Rx:", rx_set, "Set Ry:", ry_set)
```

## Troubleshooting

- **`ValueError: at least two retrieved samples are required`**: Ensure the retrieved reference set has `len(retrieved) >= 2`.
- **`RuntimeError: fit must be called before score`**: Call `.fit(retrieved, ...)` or use `.fit_score(...)` before `.score(...)`.
- **`KeyError: test sample ID column is missing`**: Confirm the `sample_id` column name passed to `compute_retrieval_confidence` exists in `test`.
- **Degraded `d_y == 0` in target severity**: `target_severity` requires non-constant training targets so dispersion $d_y > 0$.

## Related Documentation

- [Usage index](README.md)
- [WaX and U-WaX analysis](wax_analysis.md)
- [Acquisition strategies and design campaigns](acquisition_strategies_and_campaigns.md)
- [Set-SA-BO strategy theory](../theory/set_sa_bo_nine_strategies.md)

# Attribution-Guided Reverse Design

Use `design` (`src/design/`) to propose constrained next-round material candidates guided by WaX attribution on high-performing subsets and 80% credible-range monotonicity diagnostics, and to audit wet-lab experimental outcomes against the initial hypotheses. This module implements a human-in-the-loop experimental cycle and does not train or deploy autonomous surrogate models.

## Prerequisites and Installation

Install the core package from the repository root (see [Installation](installation.md)):

```powershell
python -m pip install -e ".[dev]"
```

No optional extras are required. Ensure your historical DataFrame contains unique sample identifiers, a numeric target column, and finite numeric feature columns.

## Quickstart

Generate a constrained batch of 2 exploitation and 1 probing candidate from a synthetic materials table, then audit mock wet-lab feedback:

```python
import pandas as pd

from design import (
    DesignConstraints,
    audit_experimental_results,
    ingest_experimental_feedback,
    propose_design_batch,
)

df = pd.DataFrame(
    {
        "ID": [f"alloy-{i}" for i in range(10)],
        "Fe": [70, 72, 68, 65, 63, 60, 58, 55, 52, 50],
        "Cr": [18, 17, 19, 20, 21, 22, 23, 24, 25, 26],
        "Ni": [12, 11, 13, 15, 16, 18, 19, 21, 23, 24],
        "strength": [620, 610, 640, 680, 700, 730, 750, 780, 810, 830],
    }
)

constraints = DesignConstraints(
    composition_elements=["Fe", "Cr", "Ni"],
    balance_element="Fe",
    simplex_sum=100.0,
    bounds={"Cr": (10.0, 30.0), "Ni": (5.0, 30.0)},
    max_relative_step=0.20,
)

batch = propose_design_batch(
    df,
    target_col="strength",
    feature_cols=["Fe", "Cr", "Ni"],
    constraints=constraints,
    top_fraction=0.30,
    n_exploitation=2,
    n_probing=1,
)
for cand in batch.candidates:
    print(cand.candidate_id, cand.slot_type, cand.target_feature, cand.features)
```

## Concepts and Options

### Dual-track candidate batch (`propose_design_batch`)

1. **Top-subset WaX attribution** (`compute_top_subset_attribution`): compares the top `top_fraction` (default `0.10`) performers against the remaining population to identify `key_features`.
2. **Monotonicity & support evaluation** (`evaluate_feature_behavior`): classifies each key feature direction (`MonotonicityDirection`: `POSITIVE`, `NEGATIVE`, or uncertain) within an 80% credible support range.
3. **Exploitation track** (`n_exploitation` slots, `SlotType.EXPLOITATION`): perturbs top parent alloys along supported beneficial feature directions.
4. **Active probing track** (`n_probing` slots, `SlotType.EXPLORATION`): probes orthogonal or uncertain axes to resolve local cliffs or turning points.
5. **Physical constraints** (`DesignConstraints`): clips trust-region steps (`max_relative_step=0.20`), enforces explicit box `bounds`, and projects compositions onto the simplex (`simplex_sum`, `balance_element`).

## API and CLI Reference

Public exports in [src/design/__init__.py](../../src/design/__init__.py):

- `propose_design_batch(df, *, target_col, feature_cols, constraints=None, top_fraction=0.10, maximize=True, n_exploitation=2, n_probing=1, id_column="ID", batch_id=None) -> DesignBatch`
- `DesignConstraints(composition_elements=..., balance_element=None, simplex_sum=100.0, bounds=..., max_relative_step=0.20)`
- `compute_top_subset_attribution(...) -> AttributionProfile`
- `evaluate_feature_behavior(...) -> dict[str, FeatureBehavior]`
- `audit_experimental_results(batch, measured_results, parent_lookup=None, maximize=True) -> list[HypothesisAudit]`
- `ingest_experimental_feedback(current_df, batch, measured_results, *, target_col, id_column="ID") -> pd.DataFrame`

## Inputs, Configuration, and Outputs

- **Input DataFrame**: requires `id_column` (unique IDs), `target_col` (numeric), and all `feature_cols` (finite numeric after dropping incomplete rows).
- **`DesignBatch` fields**: `batch_id`, `candidates` (each holding `candidate_id`, `parent_id`, `slot_type`, `target_feature`, `features`), `attribution_profile`, `feature_behaviors`, and `metadata`.
- **`HypothesisAudit` fields**: `candidate_id`, `slot_type`, `target_feature`, `parent_target`, `measured_target`, `delta_target`, `hypothesis_confirmed`, and human-readable `conclusion`.

## End-to-End Workflows

### Closed-loop feedback auditing and dataset update

```python
# Continuing from `batch` in Quickstart:
parent_lookup = dict(zip(df["ID"], df["strength"]))
measured = {batch.candidates[0].candidate_id: 855.0, batch.candidates[-1].candidate_id: 840.0}

audits = audit_experimental_results(batch, measured, parent_lookup=parent_lookup, maximize=True)
for item in audits:
    print(item.candidate_id, item.hypothesis_confirmed, item.conclusion)

updated_df = ingest_experimental_feedback(df, batch, measured, target_col="strength", id_column="ID")
print("Updated dataset rows:", len(updated_df))
```

## Troubleshooting

- **Balance element driven negative by large bounds**: `DesignConstraints.apply` rescales non-balance composition elements to `0.95 * simplex_sum` and clamps the balance element at `0.0` if other elements exceed `simplex_sum`. Tighten `bounds` or `max_relative_step` if physically unrealistic ratios appear.
- **Empty `audits` list**: Keys in `measured_results` must match `candidate.candidate_id` values emitted in `batch.candidates`.
- **Small datasets (`len(df) < 10`)**: Raise `top_fraction` (for example `0.30`) so at least two top-performing parent rows are selected.

## Related Documentation

- [Usage index](README.md)
- [WaX and U-WaX analysis](wax_analysis.md)
- [Acquisition strategies and design campaigns](acquisition_strategies_and_campaigns.md)
- [Reusable modules (`src/README.md`)](../../src/README.md)

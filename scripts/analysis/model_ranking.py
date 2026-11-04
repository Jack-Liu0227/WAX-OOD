from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from scripts._shared.contracts import validate_table


def model_comparisons(
    predictions: pd.DataFrame,
    *,
    family_candidates: Mapping[str, Sequence[str]],
    fixed_methods: Mapping[str, str],
) -> pd.DataFrame:
    keys = ["task", "protocol", "split_type", "subset"]
    validate_table(
        predictions,
        required=[*keys, "model", "fold", "sample_id"],
        numeric=["true_value", "predicted_value"],
        keys=[*keys, "model", "fold", "sample_id"],
    )
    expected = {model for models in family_candidates.values() for model in models} | set(
        fixed_methods
    )
    for condition, group in predictions.groupby(keys, sort=True):
        if set(group.model) != expected:
            raise ValueError(f"Incomplete model coverage for {condition}")
        signatures = []
        labels = []
        for _, part in group.groupby("model", sort=True):
            ordered = part.sort_values(["fold", "sample_id"], kind="stable")
            signatures.append(list(zip(ordered.fold, ordered.sample_id)))
            labels.append(ordered.true_value.to_numpy(float))
        if any(value != signatures[0] for value in signatures[1:]):
            raise ValueError(f"Models have different test identities: {condition}")
        if any(not np.allclose(value, labels[0], rtol=1e-05, atol=0.0002) for value in labels[1:]):
            raise ValueError(f"Models have different test labels: {condition}")
    working = predictions.copy()
    working["absolute_error"] = (working.predicted_value - working.true_value).abs()
    denominator = working.true_value.abs().where(working.true_value.abs() > 1e-12)
    working["relative_error"] = working.absolute_error.div(denominator).mul(100.0)
    summary = working.groupby([*keys, "model"], as_index=False, sort=True).agg(
        mae=("absolute_error", "mean"),
        mean_absolute_relative_error_pct=("relative_error", "mean"),
        n_samples=("absolute_error", "size"),
        n_splits=("fold", "nunique"),
    )
    rows = []
    for condition, comparison in summary.groupby(keys, sort=True):
        common = dict(zip(keys, condition))
        for method, candidates in family_candidates.items():
            selected = (
                comparison[comparison.model.isin(candidates)]
                .sort_values(["mae", "model"], kind="stable")
                .iloc[0]
            )
            rows.append(
                {
                    **common,
                    "method": method,
                    "selected_model": selected.model,
                    **selected[
                        ["mae", "mean_absolute_relative_error_pct", "n_samples", "n_splits"]
                    ].to_dict(),
                }
            )
        for model, method in fixed_methods.items():
            selected = comparison[comparison.model.eq(model)].iloc[0]
            rows.append(
                {
                    **common,
                    "method": method,
                    "selected_model": model,
                    **selected[
                        ["mae", "mean_absolute_relative_error_pct", "n_samples", "n_splits"]
                    ].to_dict(),
                }
            )
    canonical = pd.DataFrame(rows)
    n_methods = len(family_candidates) + len(fixed_methods)
    canonical["complete_case"] = canonical.groupby(keys).method.transform("nunique").eq(n_methods)
    canonical["rank"] = canonical.groupby(keys).mae.rank(method="average", ascending=True)
    minima = canonical.groupby(keys).mae.transform("min")
    canonical["rank1_win"] = np.isclose(canonical.mae, minima, rtol=1e-10, atol=1e-12)
    return canonical

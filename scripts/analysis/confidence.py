"""Workflow adapter for retrieved-sample density confidence."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from density_confidence import DensityConfidenceConfig, DensityConfidenceEstimator


def compute_retrieval_confidence(
    retrieved: pd.DataFrame,
    test: pd.DataFrame,
    *,
    feature_cols: Sequence[str],
    config: DensityConfidenceConfig | None = None,
    sample_id: str | None = None,
) -> pd.DataFrame:
    """Fit on retrieved rows and return test rows with confidence columns."""

    estimator = DensityConfidenceEstimator(config)
    scores = estimator.fit_score(retrieved, test, feature_cols=tuple(feature_cols))
    result = test.copy()
    if sample_id is not None:
        if sample_id not in result.columns:
            raise KeyError(f"test sample ID column is missing: {sample_id}")
        result.index = result[sample_id].astype(str)
    for column in scores.columns:
        result[column] = scores[column].to_numpy()
    result.attrs["density_confidence"] = {
        "feature_names": list(estimator.feature_names),
        "thresholds": list(estimator.thresholds),
        "reference_size": len(retrieved),
    }
    return result


__all__ = ["compute_retrieval_confidence"]

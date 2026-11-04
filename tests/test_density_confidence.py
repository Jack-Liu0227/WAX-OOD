from __future__ import annotations

import numpy as np
import pandas as pd

from density_confidence import DensityConfidenceEstimator


def test_density_confidence_uses_retrieved_rows_only() -> None:
    retrieved = pd.DataFrame({"a": [0.0, 0.1, -0.1, 0.2], "b": [0.0, 0.1, -0.1, 0.2]})
    test = pd.DataFrame({"a": [0.0, 5.0], "b": [0.0, 5.0]}, index=["near", "far"])
    estimator = DensityConfidenceEstimator()
    scores = estimator.fit_score(retrieved, test)
    assert list(scores.index) == ["near", "far"]
    assert scores.loc["near", "confidence"] > scores.loc["far", "confidence"]
    assert set(scores["confidence_tier"].astype(str)) <= {"High", "Medium", "Low"}
    assert estimator.thresholds[0] <= estimator.thresholds[1]
    assert np.isfinite(scores["log_density"]).all()

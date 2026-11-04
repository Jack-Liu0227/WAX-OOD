from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wax import AttributionConfig, PreprocessConfig
from wax.attribution import compute_attribution
from wax.preprocessing import prepare_inputs


def test_train_reference_statistics_ignore_extreme_test_values() -> None:
    train = pd.DataFrame({"x": [0.0, 2.0], "constant": [1.0, 1.0]})
    test = pd.DataFrame({"x": [1000.0], "constant": [5.0]})
    with pytest.warns(UserWarning, match="excluded"):
        prepared = prepare_inputs(
            train,
            test,
            feature_cols=["x", "constant"],
            config=PreprocessConfig(scaler="standard", fit_scope="train", variance_floor_abs=0.0),
        )
    assert prepared.preprocess_metadata["fit_scope"] == "train"
    assert prepared.preprocess_metadata["effective_dimension"] == 1
    np.testing.assert_allclose(
        prepared.preprocess_metadata["feature_statistics"][0]["training_mean"], 1.0
    )
    assert prepared.target[0, 0] > 900.0
    assert prepared.preprocess_metadata["excluded_features"][0]["feature"] == "constant"


def test_coupling_conditioned_attribution_conserves_feature_and_sample_mass() -> None:
    result = compute_attribution(
        np.array([[0.0, 0.0]]),
        np.array([[3.0, 4.0]]),
        np.array([[1.0]]),
        p=1.0,
        q=2.0,
        config=AttributionConfig(mode="coupling_conditioned"),
    )
    assert result.distance == pytest.approx(5.0)
    assert result.feature_relevance.sum() == pytest.approx(result.distance)
    assert result.source_relevance.sum() == pytest.approx(result.distance)
    assert result.target_relevance.sum() == pytest.approx(result.distance)

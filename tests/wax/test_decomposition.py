from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wax import AttributionConfig, OTConfig, PreprocessConfig, WaxPipeline


@pytest.mark.parametrize("p,q", [(1.0, 2.0), (1.0, 1.0), (2.0, 2.0)])
def test_sample_feature_relevance_is_additive(p: float, q: float) -> None:
    source = pd.DataFrame({"a": [0.0, 1.0, 2.0], "b": [1.0, 0.5, 2.0]}, index=["s0", "s1", "s2"])
    target = pd.DataFrame({"a": [1.5, 3.0], "b": [1.5, 0.0]}, index=["t0", "t1"])
    result = WaxPipeline(
        preprocess=PreprocessConfig(scaler="standard"), ot=OTConfig(p=p, q=q), device="cpu"
    ).analyze(source, target, feature_cols=["a", "b"])
    source_feature = result.sample_feature_relevance("source")
    target_feature = result.sample_feature_relevance("target")
    np.testing.assert_allclose(source_feature.sum(axis=1), result.source_relevance)
    np.testing.assert_allclose(target_feature.sum(axis=1), result.target_relevance)
    np.testing.assert_allclose(source_feature.sum(axis=0), result.feature_relevance)
    np.testing.assert_allclose(target_feature.sum(axis=0), result.feature_relevance)
    assert source_feature.to_numpy().sum() == pytest.approx(result.distance)
    assert target_feature.to_numpy().sum() == pytest.approx(result.distance)


def test_custom_alpha_beta_and_labels_are_preserved() -> None:
    source = pd.DataFrame(
        {"a": [0.0, 2.0], "b": [1.0, 3.0]}, index=pd.Index([10, 11], name="sample")
    )
    target = pd.DataFrame(
        {"a": [1.0, 4.0], "b": [2.0, 0.0]}, index=pd.Index([20, 21], name="sample")
    )
    result = WaxPipeline(
        preprocess=PreprocessConfig(scaler="none"),
        ot=OTConfig(p=1, q=2),
        attribution=AttributionConfig(alpha=2, beta=3),
        device="cpu",
    ).analyze(source, target, feature_cols=["a", "b"])
    relevance = result.sample_feature_relevance("target")
    matched = result.matched_feature_values("target")
    assert relevance.index.tolist() == [20, 21]
    assert matched.index.tolist() == [20, 21]
    assert relevance.columns.tolist() == ["a", "b"]
    np.testing.assert_allclose(relevance.sum(axis=0), result.feature_relevance)


def test_identical_distributions_return_zero_feature_relevance() -> None:
    frame = pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 3.0]}, index=["x", "y"])
    result = WaxPipeline(ot=OTConfig(p=1, q=2), device="cpu").analyze(
        frame, frame.copy(), feature_cols=["a", "b"]
    )
    assert result.identical_distributions
    assert not result.sample_feature_relevance("target").to_numpy().any()


def test_matched_values_follow_coupling_conditionals() -> None:
    source = pd.DataFrame({"a": [0.0, 2.0]}, index=["s0", "s1"])
    target = pd.DataFrame({"a": [1.0, 3.0]}, index=["t0", "t1"])
    coupling = np.array([[0.5, 0.0], [0.0, 0.5]])
    result = WaxPipeline(
        preprocess=PreprocessConfig(scaler="none"), ot=OTConfig(p=1, q=2), device="cpu"
    ).analyze(source, target, feature_cols=["a"], coupling=coupling)
    np.testing.assert_allclose(result.matched_feature_values("target")["a"], [0.0, 2.0])
    np.testing.assert_allclose(result.matched_feature_values("source")["a"], [1.0, 3.0])


def test_invalid_side_is_rejected() -> None:
    frame = pd.DataFrame({"a": [0.0, 1.0]})
    result = WaxPipeline(device="cpu").analyze(frame, frame.copy(), feature_cols=["a"])
    with pytest.raises(ValueError, match="side"):
        result.sample_feature_relevance("invalid")

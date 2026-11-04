import numpy as np

from wax.attribution import compute_attribution
from wax.config import AttributionConfig


def test_wax_attribution_matches_a_hand_calculated_one_dimensional_case() -> None:
    source = np.array([[0.0], [2.0]])
    target = np.array([[1.0], [3.0]])
    coupling = np.array([[0.5, 0.0], [0.0, 0.5]])
    result = compute_attribution(
        source, target, coupling, p=2.0, q=2.0, config=AttributionConfig(alpha=2.0, beta=2.0)
    )
    np.testing.assert_allclose(result.distance, 1.0, atol=1e-10)
    np.testing.assert_allclose(result.pair_relevance, [[0.5, 0.0], [0.0, 0.5]], atol=1e-10)
    np.testing.assert_allclose(result.source_relevance, [0.5, 0.5], atol=1e-10)
    np.testing.assert_allclose(result.target_relevance, [0.5, 0.5], atol=1e-10)
    np.testing.assert_allclose(result.feature_relevance, [1.0], atol=1e-10)


def test_general_detach_attribution_conserves_distance() -> None:
    source = np.array([[0.0, 0.0], [2.0, 0.0]])
    target = np.array([[1.0, 1.0], [3.0, 0.0]])
    coupling = np.array([[0.5, 0.0], [0.0, 0.5]])
    result = compute_attribution(
        source, target, coupling, p=2.0, q=2.0, config=AttributionConfig(alpha=1.5, beta=1.25)
    )
    np.testing.assert_allclose(result.pair_relevance.sum(), result.distance, rtol=1e-09)
    np.testing.assert_allclose(result.feature_relevance.sum(), result.distance, rtol=1e-09)
    assert np.all(result.feature_relevance >= -1e-12)


def test_identical_distributions_return_zero_relevance() -> None:
    source = np.array([[1.0, 2.0], [3.0, 4.0]])
    coupling = np.diag([0.5, 0.5])
    result = compute_attribution(
        source, source.copy(), coupling, p=2.0, q=2.0, config=AttributionConfig()
    )
    assert result.identical_distributions
    assert result.distance == 0.0
    assert not result.pair_relevance.any()
    assert not result.feature_relevance.any()

from __future__ import annotations

import numpy as np

from wax.attribution import compute_attribution, estimate_dense_bytes
from wax.config import AttributionConfig


def test_coupling_conditioned_blocking_matches_direct_formula() -> None:
    rng = np.random.default_rng(17)
    source = rng.normal(size=(7, 100))
    target = rng.normal(size=(200, 100))
    coupling = np.full((len(source), len(target)), 1.0 / (len(source) * len(target)))
    result = compute_attribution(
        source,
        target,
        coupling,
        p=1.0,
        q=2.0,
        config=AttributionConfig(mode="coupling_conditioned", max_dense_bytes=2 << 20),
    )
    squared = np.square(source[:, None, :] - target[None, :, :])
    totals = squared.sum(axis=2)
    pair = coupling * np.sqrt(totals)
    expected = np.sum(pair[:, :, None] * squared / totals[:, :, None], axis=(0, 1))
    np.testing.assert_allclose(result.pair_relevance, pair)
    np.testing.assert_allclose(result.feature_relevance, expected)
    np.testing.assert_allclose(result.feature_relevance.sum(), result.distance)


def test_coupling_conditioned_memory_estimate_is_lower_than_gradient() -> None:
    conditioned = estimate_dense_bytes(8790, 2197, 1024, mode="coupling_conditioned")
    gradient = estimate_dense_bytes(8790, 2197, 1024, mode="gradient")
    assert conditioned < 1 << 30
    assert gradient > 1 << 30

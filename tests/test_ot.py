import numpy as np

from wax.config import OTConfig
from wax.ot import TransportConvergenceError, TransportResult, solve_transport


def test_exact_transport_returns_expected_coupling_and_wasserstein_distance() -> None:
    source = np.array([[0.0], [2.0]])
    target = np.array([[1.0], [3.0]])
    result = solve_transport(
        source,
        target,
        np.array([0.5, 0.5]),
        np.array([0.5, 0.5]),
        OTConfig(solver="exact", p=2.0, q=2.0),
    )
    assert isinstance(result, TransportResult)
    np.testing.assert_allclose(result.distance, 1.0, atol=1e-10)
    np.testing.assert_allclose(result.coupling, [[0.5, 0.0], [0.0, 0.5]], atol=1e-10)
    np.testing.assert_allclose(result.coupling.sum(axis=1), [0.5, 0.5], atol=1e-10)
    np.testing.assert_allclose(result.coupling.sum(axis=0), [0.5, 0.5], atol=1e-10)


def test_sinkhorn_transport_preserves_marginals() -> None:
    source = np.array([[0.0], [2.0]])
    target = np.array([[1.0], [3.0]])
    result = solve_transport(
        source,
        target,
        np.array([0.5, 0.5]),
        np.array([0.5, 0.5]),
        OTConfig(solver="sinkhorn", p=2.0, q=2.0, reg=0.1, max_iter=10000),
    )
    assert np.isfinite(result.distance)
    np.testing.assert_allclose(result.coupling.sum(axis=1), [0.5, 0.5], atol=1e-06)
    np.testing.assert_allclose(result.coupling.sum(axis=0), [0.5, 0.5], atol=1e-06)


def test_sinkhorn_internal_nonconvergence_is_an_error() -> None:
    source = np.array([[0.0], [100.0], [200.0]])
    target = np.array([[50.0], [150.0], [250.0]])
    with np.testing.assert_raises(TransportConvergenceError):
        solve_transport(
            source,
            target,
            np.ones(3) / 3,
            np.ones(3) / 3,
            OTConfig(solver="sinkhorn", reg=0.001, max_iter=1, tol=1e-12),
        )


def test_exact_iteration_limit_is_an_error() -> None:
    rng = np.random.default_rng(17)
    source = rng.normal(size=(20, 2))
    target = rng.normal(size=(20, 2))
    with np.testing.assert_raises(TransportConvergenceError):
        solve_transport(
            source,
            target,
            np.ones(20) / 20,
            np.ones(20) / 20,
            OTConfig(solver="exact", p=1.0, q=2.0, max_iter=1),
        )

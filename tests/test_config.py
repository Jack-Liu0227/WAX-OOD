from dataclasses import FrozenInstanceError

import pytest

from wax import AttributionConfig, OTConfig, PreprocessConfig, UWaXConfig


def test_configuration_defaults_are_scientific_and_immutable() -> None:
    preprocess = PreprocessConfig()
    ot = OTConfig()
    attribution = AttributionConfig()
    uwax = UWaXConfig()
    assert preprocess.scaler == "standard"
    assert preprocess.missing == "raise"
    assert ot.solver == "exact"
    assert ot.p == 2.0
    assert ot.q == 2.0
    assert attribution.max_dense_bytes == 1 << 30
    assert uwax.r == 3.0
    assert uwax.restarts == 5
    assert uwax.random_state == 0
    with pytest.raises(FrozenInstanceError):
        ot.p = 1.0


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_distance_and_attribution_orders_must_be_finite(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        OTConfig(p=value)
    with pytest.raises(ValueError, match="finite"):
        AttributionConfig(alpha=value)


def test_sinkhorn_regularization_and_tolerance_must_be_finite() -> None:
    with pytest.raises(ValueError, match="finite"):
        OTConfig(solver="sinkhorn", reg=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        OTConfig(tol=float("inf"))

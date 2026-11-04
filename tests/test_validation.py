import numpy as np
import pandas as pd
import pytest

from wax import AttributionConfig, OTConfig, WaxPipeline
from wax.attribution import DenseMemoryError
from wax.ot import validate_coupling


def test_invalid_couplings_and_weights_fail_with_actionable_errors() -> None:
    with pytest.raises(ValueError, match="total mass"):
        validate_coupling(np.array([[0.5, 0.0], [0.0, 0.25]]))
    with pytest.raises(ValueError, match="non-negative"):
        validate_coupling(np.array([[1.1, -0.1], [0.0, 0.0]]))
    source = pd.DataFrame({"x": [0.0, 1.0]})
    target = pd.DataFrame({"x": [2.0, 3.0]})
    with pytest.raises(ValueError, match="non-negative"):
        WaxPipeline().analyze(source, target, feature_cols=["x"], source_weights=[1.0, -1.0])


def test_dense_memory_budget_is_checked_before_ot_allocation() -> None:
    source = pd.DataFrame({"x": np.arange(4, dtype=float)})
    target = pd.DataFrame({"x": np.arange(4, dtype=float) + 10})
    pipeline = WaxPipeline(
        attribution=AttributionConfig(max_dense_bytes=1), ot=OTConfig(), device="cpu"
    )
    with pytest.raises(DenseMemoryError, match="dense WaX working set") as error:
        pipeline.analyze(source, target, feature_cols=["x"])
    assert "reduce the sample count" in str(error.value)

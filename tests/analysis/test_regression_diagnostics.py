from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.analysis.regression_diagnostics import bootstrap_rank_audit, decompose, fit


def _synthetic() -> pd.DataFrame:
    rng = np.random.default_rng(19)
    x, y = rng.normal(size=(2, 60))
    frame = pd.DataFrame({"input_a": x, "input_b": y, "product": x * y})
    frame["category"] = ["ceramic", "polymer"] * 30
    frame["nrmse"] = 4 + x + 0.6 * y + 0.4 * x * y + rng.normal(0, 0.1, 60)
    return frame


def test_recenter_preserves_full_fit_but_not_unrestricted_term_shares() -> None:
    frame = _synthetic()
    predictors = ("input_a", "input_b", "product")
    controls = ("category",)
    blocks = {"first": ("input_a",), "second": ("input_b",), "product": ("product",)}
    shifted = frame.copy()
    shifted.input_a += 2
    shifted.input_b += 2
    shifted["product"] = shifted.input_a * shifted.input_b
    original = decompose(frame, blocks, controls)
    changed = decompose(shifted, blocks, controls)
    np.testing.assert_allclose(
        fit(frame, predictors, controls)[1], fit(shifted, predictors, controls)[1]
    )
    assert abs(original["product"] - changed["product"]) > 0.001
    assert abs(original["full_r2"] - changed["full_r2"]) < 1e-12


def test_bootstrap_records_singular_resamples_instead_of_assuming_identification() -> None:
    frame = _synthetic().iloc[:5].copy()
    frame["environment_id"] = [f"batch_{i}" for i in range(5)]
    panel = pd.concat([frame.assign(model_id="A"), frame.assign(model_id="B")])
    ranks, coefficients = bootstrap_rank_audit(panel, ("input_a", "input_b", "product"), 100, 7)
    assert len(ranks) == len(coefficients) == 100
    assert ranks["rank"].lt(ranks["columns"]).any()
    assert ranks.unique_environments.le(5).all()
    assert np.isfinite(coefficients.to_numpy()).all()

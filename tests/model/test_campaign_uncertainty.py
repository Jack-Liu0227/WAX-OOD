"""Observable uncertainty contracts required by numeric campaign surrogates."""

import numpy as np
import pandas as pd
import pytest

from model import RyWeightedEnsembleRegressor, fit_model, load_model
from model.base import Prediction


def test_gp_distribution_and_checkpoint_use_original_target_units(tmp_path):
    x = pd.DataFrame({"ceramic_porosity": np.linspace(-1, 1, 24)})
    y = 200 + 30 * np.sin(x.ceramic_porosity.to_numpy())
    model = fit_model(
        {"name": "gp", "parameters": {"optimizer": None}},
        x, y, sample_ids=[f"piece-{i}" for i in range(len(x))], seed=11,
    )
    query = pd.DataFrame({"ceramic_porosity": [0.0, 6.0]})
    result = model.predict_distribution(query)
    assert result.mean[0] == pytest.approx(200, abs=0.1)
    assert result.require_std()[1] > result.require_std()[0]
    model.save(tmp_path / "gp.joblib")
    restored = load_model(tmp_path / "gp.joblib").predict_distribution(query)
    np.testing.assert_allclose(restored.mean, result.mean)
    np.testing.assert_allclose(restored.std, result.std)


def test_ensemble_total_variance_includes_native_variance_and_family_disagreement():
    class ConstantDistribution:
        def __init__(self, mean, std):
            self.mean, self.std = mean, std

        def predict_distribution(self, x):
            return Prediction(np.full(len(x), self.mean), np.full(len(x), self.std), "fixture")

    model = RyWeightedEnsembleRegressor(
        "ry_weighted_ensemble",
        {"members": [{"name": "rf", "parameters": {}},
                     {"name": "ridge", "parameters": {}}]}, seed=2,
    )
    model.feature_names = ("grain_size",)
    model.target_scale = 10.0
    model.members = [ConstantDistribution(2.0, 3.0), ConstantDistribution(6.0, 4.0)]
    result = model.predict_weighted(pd.DataFrame({"grain_size": [1.0]}), mode="equal")
    np.testing.assert_allclose(result.mean, [4.0])
    np.testing.assert_allclose(result.require_std(), [np.sqrt(16.5)])

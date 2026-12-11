from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from model import UncertaintyUnavailableError, create_model, fit_model, load_model
from model.llmprop import T5Predictor
from model.tabpfn import TabPFNRegressor


@pytest.fixture
def training():
    x = pd.DataFrame({"pore_radius": np.arange(20.0), "firing_time": np.sin(np.arange(20.0))})
    return x, x["pore_radius"].to_numpy() ** 2, [f"ceramic-{i}" for i in range(len(x))]


def test_rf_roundtrip_and_train_only_scaling(training, tmp_path):
    x, y, ids = training
    model = fit_model(
        {"name": "rf", "parameters": {"n_estimators": 12}}, x, y, sample_ids=ids, seed=7
    )
    prediction = model.predict_distribution(x)
    assert prediction.std.shape == y.shape
    assert np.any(prediction.std > 0)
    np.testing.assert_allclose(model.scaler.mean_, x.mean())
    model.predict(x * 10000)
    np.testing.assert_allclose(model.scaler.mean_, x.mean())
    path = tmp_path / "model.joblib"
    model.save(path)
    restored = load_model(path)
    np.testing.assert_array_equal(prediction.mean, restored.predict(x))
    np.testing.assert_array_equal(prediction.std, restored.predict_distribution(x).std)
    assert restored.training_metadata["sample_ids"] == ids
    assert restored.feature_names == tuple(x.columns)
    with pytest.raises(ValueError, match="feature order"):
        restored.predict(x[x.columns[::-1]])
    path.write_bytes(path.read_bytes() + b"corruption")
    with pytest.raises(ValueError, match="hash"):
        load_model(path)


def test_point_model_does_not_invent_uncertainty(training):
    x, y, ids = training
    model = fit_model({"name": "ridge", "parameters": {}}, x, y, sample_ids=ids, seed=2)
    assert np.isfinite(model.predict(x)).all()
    with pytest.raises(UncertaintyUnavailableError):
        model.predict_distribution(x).require_std()


def test_reject_misaligned_targets_ids_and_nonfinite_features(training):
    x, y, ids = training
    model = create_model({"name": "rf", "parameters": {}}, seed=1)
    with pytest.raises(ValueError, match="unique"):
        model.fit(x, y, sample_ids=["same"] * len(x))
    with pytest.raises(ValueError, match="indices"):
        model.fit(x, pd.Series(y, index=x.index[::-1]), sample_ids=ids)
    with pytest.raises(ValueError, match="finite"):
        model.fit(x.assign(pore_radius=np.inf), y, sample_ids=ids)


@pytest.mark.parametrize(
    "name,parameters,dependency",
    [
        ("extra_trees", {"n_estimators": 4}, "sklearn"),
        ("gradient_boosting", {"n_estimators": 4}, "sklearn"),
        ("xgboost", {"n_estimators": 4, "max_depth": 2}, "xgboost"),
        ("lightgbm", {"n_estimators": 4, "min_child_samples": 2}, "lightgbm"),
        ("catboost", {"iterations": 4, "depth": 2}, "catboost"),
    ],
)
def test_numeric_backends(training, name, parameters, dependency):
    pytest.importorskip(dependency)
    x, y, ids = training
    model = fit_model({"name": name, "parameters": parameters}, x, y, sample_ids=ids, seed=3)
    assert np.isfinite(model.predict(x)).all()


def test_llmprop_masked_pooling_ignores_padding():
    class Encoder(torch.nn.Module):
        def forward(self, input_ids, attention_mask):
            return SimpleNamespace(
                last_hidden_state=input_ids.float().unsqueeze(-1).repeat(1, 1, 3)
            )

    model = T5Predictor(Encoder(), base_model_output_size=3, pooling="mean", drop_rate=0)
    embedding, prediction = model(torch.tensor([[2, 4, 900]]), torch.tensor([[1, 1, 0]]))
    torch.testing.assert_close(embedding, torch.full((1, 3), 3.0))
    assert prediction.shape == (1, 1)


def test_tabpfn_requires_explicit_remote_opt_in(training):
    x, y, ids = training
    model = TabPFNRegressor("tabpfn_api_2_5", {}, 1)
    with pytest.raises(ValueError, match="allow_remote"):
        model.fit(x, y, sample_ids=ids)


def test_tabpfn_interval_contract_without_network(training):
    class ApiDouble:
        def predict(self, values, *, output_type, quantiles=None):
            return (
                np.ones(len(values))
                if output_type == "mean"
                else [np.zeros(len(values)), np.full(len(values), 4.0)]
            )

    x, y, ids = training
    model = TabPFNRegressor("tabpfn_api_2_5", {"allow_remote": True}, 1)
    model._training(x, y, ids)
    model.estimator = ApiDouble()
    np.testing.assert_allclose(model.predict_distribution(x).std, 2.0)

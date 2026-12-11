"""Exercise both TabPFN modes through the model factory without remote calls."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from model import create_model


@pytest.fixture
def api(monkeypatch):
    calls = []

    class Estimator:
        model_path = "v2.5_default"

        @classmethod
        def create_default_for_version(cls, version, **kwargs):
            calls.append((version, kwargs))
            return cls()

        def fit(self, x, y):
            self.x = x.copy()
            self.y = y.copy()

        def predict(self, x, *, output_type, quantiles=None):
            return np.ones(len(x)) if output_type == "mean" else [
                np.zeros(len(x)), np.full(len(x), 4.0)
            ]

    client = ModuleType("tabpfn_client")
    client.TabPFNRegressor = Estimator
    client.set_access_token = lambda token: None
    constants = ModuleType("tabpfn_client.constants")
    constants.ModelVersion = SimpleNamespace(V2_5="requested-model")
    monkeypatch.setitem(sys.modules, "tabpfn_client", client)
    monkeypatch.setitem(sys.modules, "tabpfn_client.constants", constants)
    monkeypatch.setenv("TABPFN_API_KEY", "test-placeholder")
    return calls


@pytest.mark.parametrize("mode", ["numeric", "text"])
def test_modes_preserve_input_contract_and_fit_scaler_on_training_only(api, mode):
    x = pd.DataFrame({"porosity": [1.0, 3, 5], "grain_size": [4.0, 4, 4]})
    params = {"allow_remote": True, "standardize": True}
    if mode == "text":
        x["thermal_history"] = ["slow cooling", "rapid cooling", "air cooling"]
        params["text_columns"] = ["thermal_history"]
    model = create_model({"name": f"tabpfn_{mode}", "parameters": params}, seed=11)
    model.fit(x, np.array([1.0, 3, 4]), sample_ids=["c1", "c2", "c3"])
    assert api == [("requested-model", {"random_state": 11})]
    np.testing.assert_allclose(model.scaler.mean_, [3.0, 4])
    if mode == "text":
        pd.testing.assert_series_equal(model.estimator.x.thermal_history, x.thermal_history)
        assert model.estimator.x.porosity.dtype.kind == "f"
    candidates = x.copy()
    candidates["porosity"] *= 1000
    result = model.predict_distribution(candidates)
    np.testing.assert_array_equal(result.mean, [1.0, 1, 1])
    np.testing.assert_array_equal(result.std, [2.0, 2, 2])
    np.testing.assert_allclose(model.scaler.mean_, [3.0, 4])
    with pytest.raises(ValueError, match="feature order"):
        model.predict(candidates[candidates.columns[::-1]])


def test_text_requires_declared_nonempty_strings(api):
    with pytest.raises(ValueError, match="text_columns"):
        create_model({"name": "tabpfn_text", "parameters": {}}, seed=1)
    model = create_model({"name": "tabpfn_text", "parameters": {
        "allow_remote": True, "text_columns": ["history"],
    }}, seed=1)
    x = pd.DataFrame({"density": [1.0, 2], "history": ["slow cooling", ""]})
    with pytest.raises(ValueError, match="nonempty"):
        model.fit(x, np.array([1.0, 2]), sample_ids=["a", "b"])
    with pytest.raises(ValueError, match="configured text"):
        model.fit(x.drop(columns="history"), np.array([1.0, 2]), sample_ids=["a", "b"])


def test_text_preserves_pandas_string_columns_for_api_text_processing(api):
    model = create_model({"name": "tabpfn_text", "parameters": {
        "allow_remote": True, "text_columns": ["history"],
    }}, seed=1)
    x = pd.DataFrame({"density": [1.0, 2], "history": pd.Series(
        ["slow cooling", "air cooling"], dtype="string",
    )})
    model.fit(x, np.array([1.0, 2]), sample_ids=["a", "b"])
    assert model.estimator.x.history.dtype == object
    assert model.estimator.x.history.tolist() == ["slow cooling", "air cooling"]


@pytest.mark.parametrize("quantiles", [
    [np.array([0.0]), np.array([1.0])],
    [np.array([0.0, np.nan]), np.ones(2)],
    [np.ones(2), np.zeros(2)],
    np.ones((3, 2)),
])
def test_invalid_quantiles_are_rejected(api, quantiles):
    model = create_model({"name": "tabpfn_numeric", "parameters": {"allow_remote": True}}, seed=1)
    x = pd.DataFrame({"density": [1.0, 2]})
    model.fit(x, np.array([1.0, 2]), sample_ids=["a", "b"])
    model.estimator.predict = lambda values, output_type, quantiles=None: (
        np.ones(len(values)) if output_type == "mean" else invalid
    )
    invalid = quantiles
    with pytest.raises(ValueError, match="TabPFN"):
        model.predict_distribution(x)


@pytest.mark.parametrize("name,mode", [("tabpfn_numeric", "text"), ("tabpfn_text", "numeric")])
def test_factory_name_cannot_contradict_feature_mode(name, mode):
    with pytest.raises(ValueError, match="cannot be configured"):
        create_model({"name": name, "parameters": {"feature_mode": mode}}, seed=1)


def test_quantile_major_array_output_is_supported(api):
    model = create_model({"name": "tabpfn_numeric", "parameters": {"allow_remote": True}}, seed=1)
    x = pd.DataFrame({"density": [1.0, 2, 3]})
    model.fit(x, np.array([1.0, 2, 3]), sample_ids=["a", "b", "c"])
    model.estimator.predict = lambda values, output_type, quantiles=None: (
        np.ones(len(values)) if output_type == "mean" else np.array([[0., 1, 2], [2., 3, 4]])
    )
    np.testing.assert_array_equal(model.predict_distribution(x).std, [1., 1, 1])

"""Offline tests for LLMPropRegressor, TabPFNLocalRegressor, and .env loading."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from model import LLMPropRegressor, create_model, fit_model, load_model
from model.tabpfn import TabPFNLocalRegressor, TabPFNRegressor


class _FakeTokenizer:
    def __call__(self, texts, *, padding, truncation, max_length, return_tensors):
        del padding, truncation, max_length, return_tensors
        rows = []
        masks = []
        for text in texts:
            length = max(2, min(6, len(text.split())))
            ids = list(range(1, length + 1)) + [0] * (6 - length)
            mask = [1] * length + [0] * (6 - length)
            rows.append(ids)
            masks.append(mask)
        return {
            "input_ids": torch.tensor(rows, dtype=torch.long),
            "attention_mask": torch.tensor(masks, dtype=torch.long),
        }


class _FakeEncoder(nn.Module):
    def __init__(self, hidden_size: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(64, hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        del attention_mask
        return SimpleNamespace(last_hidden_state=self.embed(input_ids))


def test_llmprop_regressor_uses_only_text_columns_and_roundtrips(tmp_path, monkeypatch):
    x = pd.DataFrame(
        {
            "Processing_Description": [
                f"annealed at {100 + 20 * i} C for {i + 1} hours"
                for i in range(16)
            ]
        }
    )
    y = np.linspace(200.0, 500.0, 16)
    ids = [f"rec-{i}" for i in range(16)]

    monkeypatch.setattr(
        LLMPropRegressor,
        "_build_backbone",
        lambda self: (_FakeTokenizer(), _FakeEncoder(8), 8),
    )

    spec = {
        "name": "llmprop",
        "parameters": {
            "text_columns": ["Processing_Description"],
            "epochs": 2,
            "batch_size": 4,
            "device": "cpu",
        },
    }
    model = fit_model(spec, x, y, sample_ids=ids, seed=17)
    assert isinstance(model, LLMPropRegressor)
    pred = model.predict_distribution(x)
    assert pred.mean.shape == (16,)
    assert np.isfinite(pred.mean).all()
    assert pred.std is None

    checkpoint = tmp_path / "llmprop.joblib"
    model.save(checkpoint)
    restored = load_model(checkpoint)
    np.testing.assert_allclose(pred.mean, restored.predict(x), atol=1e-5)


def test_llmprop_rejects_empty_text_columns():
    with pytest.raises(ValueError, match="non-empty unique text_columns"):
        create_model({"name": "llmprop", "parameters": {"text_columns": []}}, seed=1)


def test_tabpfn_local_fits_predicts_and_returns_interval(monkeypatch):
    fake_tabpfn = ModuleType("tabpfn")

    class FakeLocalTabPFN:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def fit(self, values, targets):
            self.mean_val = float(np.mean(targets))
            self.n_features = values.shape[1]

        def predict(self, values, *, output_type, quantiles=None):
            n = len(values)
            if output_type == "mean":
                return np.full(n, self.mean_val)
            assert quantiles == [0.16, 0.84]
            return np.vstack([np.full(n, self.mean_val - 3.0), np.full(n, self.mean_val + 3.0)])

    fake_tabpfn.TabPFNRegressor = FakeLocalTabPFN
    monkeypatch.setitem(sys.modules, "tabpfn", fake_tabpfn)

    x = pd.DataFrame({"c1": np.linspace(0.0, 1.0, 12), "c2": np.linspace(1.0, 2.0, 12)})
    y = np.linspace(10.0, 30.0, 12)
    model = fit_model(
        {"name": "tabpfn_local", "parameters": {"standardize": True, "n_estimators": 4}},
        x,
        y,
        sample_ids=[f"s-{i}" for i in range(12)],
        seed=9,
    )
    assert isinstance(model, TabPFNLocalRegressor)
    pred = model.predict_distribution(x.iloc[:4])
    np.testing.assert_allclose(pred.mean, np.full(4, 20.0))
    np.testing.assert_allclose(pred.require_std(), np.full(4, 3.0))


def test_tabpfn_remote_loads_dotenv_for_api_key(tmp_path, monkeypatch):
    monkeypatch.delenv("TABPFN_API_KEY", raising=False)
    monkeypatch.delenv("PRIORLABS_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("TABPFN_API_KEY=test-secret-token\n", encoding="utf-8")
    try:
        fake_client = ModuleType("tabpfn_client")
        fake_constants = ModuleType("tabpfn_client.constants")
        fake_constants.ModelVersion = SimpleNamespace(V2_5="v2.5")
        tokens: list[str] = []

        class FakeApi:
            model_path = "v2.5_default"

            @classmethod
            def create_default_for_version(cls, version, random_state):
                del version, random_state
                return cls()

            def fit(self, values, targets):
                del values, targets

        fake_client.TabPFNRegressor = FakeApi
        fake_client.set_access_token = tokens.append
        monkeypatch.setitem(sys.modules, "tabpfn_client", fake_client)
        monkeypatch.setitem(sys.modules, "tabpfn_client.constants", fake_constants)

        x = pd.DataFrame({"f1": [1.0, 2.0, 3.0]})
        y = np.array([10.0, 20.0, 30.0])
        model = TabPFNRegressor("tabpfn_numeric", {"allow_remote": True}, seed=1)
        model.fit(x, y, sample_ids=["a", "b", "c"])
        assert tokens == ["test-secret-token"]
    finally:
        monkeypatch.delenv("TABPFN_API_KEY", raising=False)

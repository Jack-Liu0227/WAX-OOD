"""A small training entry point; dataset splits stay with the calling workflow."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .base import RegressionModel
from .numeric import NUMERIC_MODELS, NumericRegressor


def create_model(specification: dict[str, Any], *, seed: int) -> RegressionModel:
    if set(specification) != {"name", "parameters"}:
        raise ValueError("Model specification requires exactly name and parameters")
    name, parameters = specification["name"], specification["parameters"]
    if name in NUMERIC_MODELS:
        return NumericRegressor(name, parameters, seed)
    if name == "tabpfn_api_2_5":
        from .tabpfn import TabPFNRegressor

        return TabPFNRegressor(name, parameters, seed)
    if name in {"tabpfn_numeric", "tabpfn_text"}:
        from .tabpfn import TabPFNNumericRegressor, TabPFNTextRegressor

        adapter = TabPFNNumericRegressor if name == "tabpfn_numeric" else TabPFNTextRegressor
        return adapter(name, parameters, seed)
    if name == "tabpfn_local":
        from .tabpfn import TabPFNLocalRegressor

        return TabPFNLocalRegressor(name, parameters, seed)
    if name == "llmprop":
        from .llmprop import LLMPropRegressor

        return LLMPropRegressor(name, parameters, seed)
    if name == "few_shot":
        from .few_shot import FewShotRegressor

        return FewShotRegressor(name, parameters, seed)
    if name == "ry_weighted_ensemble":
        from .ry_ensemble import RyWeightedEnsembleRegressor

        return RyWeightedEnsembleRegressor(name, parameters, seed)
    raise ValueError(f"Unknown registered model: {name}")


def fit_model(
    specification: dict[str, Any],
    x: pd.DataFrame,
    y: np.ndarray,
    *,
    sample_ids: list[str],
    seed: int,
) -> RegressionModel:
    return create_model(specification, seed=seed).fit(x, y, sample_ids=sample_ids)

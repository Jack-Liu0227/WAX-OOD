"""Adapter utilizing internal numeric models as lightweight baseline priors."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ...numeric import NumericRegressor
from .base import BasePriorEstimator


class LocalModelPrior(BasePriorEstimator):
    """Fits a lightweight numeric regressor (e.g. Ridge, RF) on the support set."""

    def __init__(
        self,
        model_name: str = "ridge",
        parameters: dict[str, Any] | None = None,
    ) -> None:
        self.model_name = model_name
        self.parameters = dict(parameters or {})
        self.fitted_models: dict[str, NumericRegressor] = {}
        self.target_columns: tuple[str, ...] = ()

    def fit(
        self,
        x: pd.DataFrame,
        y: np.ndarray,
        target_columns: Sequence[str],
        sample_ids: Sequence[str],
        seed: int = 42,
    ) -> LocalModelPrior:
        self.target_columns = tuple(str(c) for c in target_columns)
        numeric_x = x.select_dtypes(include=[np.number])
        if numeric_x.empty:
            return self

        y_arr = np.asarray(y, dtype=float)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)

        for i, col in enumerate(self.target_columns):
            sub_y = y_arr[:, i]
            reg = NumericRegressor(self.model_name, self.parameters, seed=seed)
            reg.fit(numeric_x, sub_y, sample_ids=list(sample_ids))
            self.fitted_models[col] = reg
        return self

    def estimate(self, x: pd.DataFrame) -> dict[str, np.ndarray]:
        numeric_x = x.select_dtypes(include=[np.number])
        results: dict[str, np.ndarray] = {}
        for col, reg in self.fitted_models.items():
            if numeric_x.empty:
                results[col] = np.full(len(x), np.nan)
            else:
                results[col] = reg.predict(numeric_x)
        return results

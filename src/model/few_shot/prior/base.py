"""Abstract interface for baseline prior estimators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import pandas as pd


class BasePriorEstimator(ABC):
    """Abstract base estimator providing initial guesses for target properties."""

    @abstractmethod
    def fit(
        self,
        x: pd.DataFrame,
        y: np.ndarray,
        target_columns: Sequence[str],
        sample_ids: Sequence[str],
        seed: int = 42,
    ) -> BasePriorEstimator:
        """Fit prior estimator on support pool data."""

    @abstractmethod
    def estimate(self, x: pd.DataFrame) -> dict[str, np.ndarray]:
        """Return dictionary mapping property names to predicted initial guess arrays."""

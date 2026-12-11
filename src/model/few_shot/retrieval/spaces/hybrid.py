"""Hybrid convex combination of multiple similarity spaces."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import BaseSimilaritySpace


class HybridSimilaritySpace(BaseSimilaritySpace):
    """Combines predictions from multiple spaces with normalized weights."""

    def __init__(
        self,
        spaces: dict[str, BaseSimilaritySpace],
        weights: dict[str, float] | None = None,
    ) -> None:
        if not spaces:
            raise ValueError("HybridSimilaritySpace requires at least one constituent space")
        self.spaces = dict(spaces)
        raw_weights = weights or {k: 1.0 for k in self.spaces}
        total = sum(raw_weights.values())
        if total <= 0:
            raise ValueError("Total weight for hybrid similarity spaces must be positive")
        self.weights = {k: raw_weights.get(k, 0.0) / total for k in self.spaces}

    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> HybridSimilaritySpace:
        for space in self.spaces.values():
            space.fit(x, texts, sample_ids)
        return self

    def compute_similarity(self, query_row: pd.Series, query_text: str) -> np.ndarray:
        combined: np.ndarray | None = None
        for name, space in self.spaces.items():
            score = space.compute_similarity(query_row, query_text)
            weight = self.weights[name]
            if combined is None:
                combined = weight * score
            else:
                combined += weight * score
        return np.nan_to_num(combined if combined is not None else np.array([]), nan=0.0)

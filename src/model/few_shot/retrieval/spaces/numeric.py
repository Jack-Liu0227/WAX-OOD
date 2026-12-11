"""Continuous numeric feature distance similarity space."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from ..base import BaseSimilaritySpace


class NumericSimilaritySpace(BaseSimilaritySpace):
    """Computes similarity based on continuous feature space distances."""

    def __init__(self, metric: str = "euclidean") -> None:
        if metric not in {"euclidean", "cosine", "manhattan"}:
            raise ValueError(f"Unsupported metric for numeric space: {metric}")
        self.metric = metric
        self.scaler = StandardScaler()
        self.support_scaled: np.ndarray | None = None
        self.feature_names: tuple[str, ...] = ()

    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> NumericSimilaritySpace:
        numeric_df = x.select_dtypes(include=[np.number])
        if numeric_df.empty:
            raise ValueError("NumericSimilaritySpace requires at least one numeric feature column")
        self.feature_names = tuple(numeric_df.columns)
        self.support_scaled = self.scaler.fit_transform(numeric_df.to_numpy(dtype=float))
        return self

    def compute_similarity(self, query_row: pd.Series, query_text: str) -> np.ndarray:
        if self.support_scaled is None:
            raise RuntimeError("NumericSimilaritySpace must be fitted before computing similarity")
        query_vals = query_row[list(self.feature_names)].to_numpy(dtype=float).reshape(1, -1)
        query_scaled = self.scaler.transform(query_vals)
        distances = pairwise_distances(query_scaled, self.support_scaled, metric=self.metric)[0]

        if self.metric == "cosine":
            # Cosine distance is in [0, 2]; map to [0, 1] similarity
            similarities = np.clip(1.0 - distances / 2.0, 0.0, 1.0)
        else:
            # Euclidean or Manhattan distance: monotonically decreasing similarity
            similarities = 1.0 / (1.0 + distances)
        return np.nan_to_num(similarities, nan=0.0)

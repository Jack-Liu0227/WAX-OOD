"""Dimension-reduced similarity space using PCA projections."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler

from ..base import BaseSimilaritySpace


class ReducedSimilaritySpace(BaseSimilaritySpace):
    """Standardizes numeric features, applies PCA projection, and calculates metric distance."""

    def __init__(
        self,
        metric: str = "euclidean",
        n_components: float | None = None,
    ) -> None:
        self.metric = metric
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.pca: PCA | None = None
        self.support_projected: np.ndarray | None = None
        self.feature_names: tuple[str, ...] = ()

    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> ReducedSimilaritySpace:
        numeric_df = x.select_dtypes(include=[np.number])
        if numeric_df.empty:
            raise ValueError("ReducedSimilaritySpace requires numeric feature columns")
        self.feature_names = tuple(numeric_df.columns)
        scaled = self.scaler.fit_transform(numeric_df.to_numpy(dtype=float))

        max_components = min(scaled.shape[0], scaled.shape[1])
        components = self.n_components
        if components is None or (isinstance(components, int) and components > max_components):
            components = min(5, max_components)
        self.pca = PCA(n_components=components, random_state=42)
        self.support_projected = self.pca.fit_transform(scaled)
        return self

    def compute_similarity(self, query_row: pd.Series, query_text: str) -> np.ndarray:
        if self.support_projected is None or self.pca is None:
            raise RuntimeError("ReducedSimilaritySpace must be fitted before computing similarity")
        query_vals = query_row[list(self.feature_names)].to_numpy(dtype=float).reshape(1, -1)
        query_scaled = self.scaler.transform(query_vals)
        query_projected = self.pca.transform(query_scaled)
        distances = pairwise_distances(
            query_projected, self.support_projected, metric=self.metric
        )[0]
        if self.metric == "cosine":
            similarities = np.clip(1.0 - distances / 2.0, 0.0, 1.0)
        else:
            similarities = 1.0 / (1.0 + distances)
        return np.nan_to_num(similarities, nan=0.0)

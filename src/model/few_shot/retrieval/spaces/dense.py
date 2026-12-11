"""Dense semantic embedding similarity space."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from ..base import BaseSimilaritySpace


class DenseSimilaritySpace(BaseSimilaritySpace):
    """Computes similarity via dense semantic embedding cosine similarity."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or "all-MiniLM-L6-v2"
        self.model = None
        self.support_embeddings: np.ndarray | None = None

    def _ensure_model(self) -> None:
        if self.model is None:
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(self.model_name)
            except ImportError as exc:
                raise ImportError(
                    "sentence-transformers is required for DenseSimilaritySpace. "
                    "Install it or use sparse/numeric similarity spaces."
                ) from exc

    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> DenseSimilaritySpace:
        self._ensure_model()
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        self.support_embeddings = np.asarray(embeddings, dtype=float)
        return self

    def compute_similarity(self, query_row: pd.Series, query_text: str) -> np.ndarray:
        self._ensure_model()
        if self.support_embeddings is None:
            raise RuntimeError("DenseSimilaritySpace must be fitted before computing similarity")
        query_emb = self.model.encode([query_text], convert_to_numpy=True, show_progress_bar=False)
        sims = cosine_similarity(query_emb, self.support_embeddings)[0]
        return np.nan_to_num(sims, nan=0.0)

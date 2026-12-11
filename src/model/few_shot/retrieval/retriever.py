"""High-level sample retriever coordinating similarity scoring and top-k selection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SimilarityConfig
from .base import BaseRetriever, BaseSimilaritySpace, RetrievalResult
from .registry import create_similarity_space


class SampleRetriever(BaseRetriever):
    """Indexes support set samples and performs top-k similarity retrieval."""

    def __init__(
        self,
        config: SimilarityConfig | None = None,
        similarity_space: BaseSimilaritySpace | None = None,
    ) -> None:
        self.config = config or SimilarityConfig()
        self.space = similarity_space or create_similarity_space(self.config)
        self.sample_ids: list[str] = []
        self.sample_texts: list[str] = []
        self.support_df: pd.DataFrame | None = None

    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> SampleRetriever:
        if len(x) != len(texts) or len(x) != len(sample_ids):
            raise ValueError("x, texts, and sample_ids must have identical lengths")
        self.support_df = x.copy()
        self.sample_texts = list(texts)
        self.sample_ids = [str(sid) for sid in sample_ids]
        self.space.fit(self.support_df, self.sample_texts, self.sample_ids)
        return self

    def retrieve(
        self,
        query_row: pd.Series,
        query_text: str,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        if not self.sample_ids:
            raise RuntimeError("Retriever has not been fitted with support samples")
        k = top_k if top_k is not None else self.config.top_k
        k = min(k, len(self.sample_ids))

        scores = self.space.compute_similarity(query_row, query_text)
        # Stable sort: descending score, then ascending index
        order = np.lexsort((np.arange(len(scores)), -scores))[:k]
        return [
            RetrievalResult(
                index=int(idx),
                score=float(scores[idx]),
                sample_id=self.sample_ids[idx],
            )
            for idx in order
        ]

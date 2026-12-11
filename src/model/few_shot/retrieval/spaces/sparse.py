"""Lexical sparse similarity space based on TF-IDF cosine similarity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..base import BaseSimilaritySpace


class SparseSimilaritySpace(BaseSimilaritySpace):
    """Computes similarity using TF-IDF token representations of sample texts."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        self.support_tfidf = None

    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> SparseSimilaritySpace:
        if not texts or all(not t.strip() for t in texts):
            raise ValueError("SparseSimilaritySpace requires nonempty sample texts")
        self.support_tfidf = self.vectorizer.fit_transform(texts)
        return self

    def compute_similarity(self, query_row: pd.Series, query_text: str) -> np.ndarray:
        if self.support_tfidf is None:
            raise RuntimeError("SparseSimilaritySpace must be fitted before computing similarity")
        query_tfidf = self.vectorizer.transform([query_text])
        sims = cosine_similarity(query_tfidf, self.support_tfidf)[0]
        return np.nan_to_num(sims, nan=0.0)

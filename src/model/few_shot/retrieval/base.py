"""Abstract base classes and protocols for sample retrieval and similarity spaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RetrievalResult:
    """Individual retrieved sample reference with index, score, and ID."""

    index: int
    score: float
    sample_id: str


class BaseSimilaritySpace(ABC):
    """Abstract protocol for calculating similarity scores against support pool samples."""

    @abstractmethod
    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> BaseSimilaritySpace:
        """Fit internal representations (e.g. scalers, vectorizers, projectors)."""

    @abstractmethod
    def compute_similarity(self, query_row: pd.Series, query_text: str) -> np.ndarray:
        """Return a 1D finite array of similarity scores for the query against support samples."""


class BaseRetriever(ABC):
    """Abstract retriever contract."""

    @abstractmethod
    def fit(
        self,
        x: pd.DataFrame,
        texts: list[str],
        sample_ids: list[str],
    ) -> BaseRetriever:
        """Index the support set."""

    @abstractmethod
    def retrieve(
        self,
        query_row: pd.Series,
        query_text: str,
        top_k: int,
    ) -> list[RetrievalResult]:
        """Retrieve top-k most similar samples from the indexed support set."""

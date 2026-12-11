"""Sample retrieval subsystem supporting multiple continuous and discrete similarity spaces."""

from .base import BaseRetriever, BaseSimilaritySpace, RetrievalResult
from .registry import SIMILARITY_REGISTRY, create_similarity_space
from .retriever import SampleRetriever

__all__ = [
    "SIMILARITY_REGISTRY",
    "BaseRetriever",
    "BaseSimilaritySpace",
    "RetrievalResult",
    "SampleRetriever",
    "create_similarity_space",
]

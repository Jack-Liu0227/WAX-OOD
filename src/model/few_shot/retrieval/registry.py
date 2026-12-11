"""Registry and factory for similarity space instances."""

from __future__ import annotations

from collections.abc import Callable

from ..config import SimilarityConfig
from .base import BaseSimilaritySpace
from .spaces.dense import DenseSimilaritySpace
from .spaces.hybrid import HybridSimilaritySpace
from .spaces.numeric import NumericSimilaritySpace
from .spaces.reduced import ReducedSimilaritySpace
from .spaces.sparse import SparseSimilaritySpace

SIMILARITY_REGISTRY: dict[str, Callable[[SimilarityConfig], BaseSimilaritySpace]] = {
    "numeric": lambda cfg: NumericSimilaritySpace(metric=cfg.metric),
    "sparse": lambda cfg: SparseSimilaritySpace(),
    "reduced": lambda cfg: ReducedSimilaritySpace(
        metric=cfg.metric, n_components=cfg.pca_components
    ),
    "dense": lambda cfg: DenseSimilaritySpace(model_name=cfg.embedding_model),
    "hybrid": lambda cfg: HybridSimilaritySpace(
        spaces={
            "numeric": NumericSimilaritySpace(metric=cfg.metric),
            "sparse": SparseSimilaritySpace(),
        },
        weights=cfg.hybrid_weights,
    ),
}


def create_similarity_space(config: SimilarityConfig) -> BaseSimilaritySpace:
    """Instantiate a configured similarity space from registry."""
    if config.space not in SIMILARITY_REGISTRY:
        raise ValueError(
            f"Unknown similarity space '{config.space}'. "
            f"Available spaces: {list(SIMILARITY_REGISTRY.keys())}"
        )
    return SIMILARITY_REGISTRY[config.space](config)

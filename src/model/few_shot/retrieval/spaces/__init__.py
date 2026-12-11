"""Built-in similarity spaces."""

from .dense import DenseSimilaritySpace
from .hybrid import HybridSimilaritySpace
from .numeric import NumericSimilaritySpace
from .reduced import ReducedSimilaritySpace
from .sparse import SparseSimilaritySpace

__all__ = [
    "DenseSimilaritySpace",
    "HybridSimilaritySpace",
    "NumericSimilaritySpace",
    "ReducedSimilaritySpace",
    "SparseSimilaritySpace",
]

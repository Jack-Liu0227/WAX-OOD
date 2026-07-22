"""Explainable Wasserstein analysis for arbitrary alloy feature tables."""

from .config import AttributionConfig, OTConfig, PreprocessConfig, UWaXConfig
from .pipeline import WaxPipeline
from .result import WaxResult
from .subspaces import UWaXResult

__version__ = "0.1.0"

__all__ = [
    "AttributionConfig",
    "OTConfig",
    "PreprocessConfig",
    "UWaXConfig",
    "WaxPipeline",
    "WaxResult",
    "UWaXResult",
    "__version__",
]

"""Explainable Wasserstein analysis for arbitrary alloy feature tables."""

from .config import AttributionConfig, OTConfig, PreprocessConfig, UWaXConfig
from .decomposition import DecompositionTables, decompose, merge_group_results
from .pipeline import WaxPipeline
from .response import ShiftResponseResult, analyze_shift_response
from .result import WaxResult
from .subspaces import UWaXResult

__version__ = "0.1.0"

__all__ = [
    "AttributionConfig",
    "DecompositionTables",
    "OTConfig",
    "PreprocessConfig",
    "ShiftResponseResult",
    "UWaXConfig",
    "UWaXResult",
    "WaxPipeline",
    "WaxResult",
    "__version__",
    "analyze_shift_response",
    "decompose",
    "merge_group_results",
]

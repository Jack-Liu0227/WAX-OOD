"""Leakage-safe CatBoost Random-CV versus extrapolation-severity analysis."""

from .core import (
    DEFAULT_TASKS,
    AnalysisConfig,
    AnalysisResult,
    build_correlation_table,
    run_analysis,
)

__all__ = [
    "DEFAULT_TASKS",
    "AnalysisConfig",
    "AnalysisResult",
    "build_correlation_table",
    "run_analysis",
]

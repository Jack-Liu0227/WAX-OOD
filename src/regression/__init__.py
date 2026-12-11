"""Dataset-agnostic regression, FWL orthogonalization, and variance decomposition primitives."""

from __future__ import annotations

from .bootstrap import BootstrapResult, bootstrap_relation, cluster_bootstrap
from .fwl import (
    ResidualizedFit,
    ResidualizedSystem,
    build_baseline_design,
    fit_residualized,
    residualize,
    resolve_weights,
)
from .ols import Fit, RelationFit, design, fit, fit_relation
from .partial import predict_partial_response
from .shapley import VarianceDecomposition, decompose_variance, shapley
from .spec import RelationSpec, normalize_interactions, prepare_frame, standardize

__all__ = [
    "BootstrapResult",
    "Fit",
    "RelationFit",
    "RelationSpec",
    "ResidualizedFit",
    "ResidualizedSystem",
    "VarianceDecomposition",
    "bootstrap_relation",
    "build_baseline_design",
    "cluster_bootstrap",
    "decompose_variance",
    "design",
    "fit",
    "fit_relation",
    "fit_residualized",
    "normalize_interactions",
    "predict_partial_response",
    "prepare_frame",
    "residualize",
    "resolve_weights",
    "shapley",
    "standardize",
]

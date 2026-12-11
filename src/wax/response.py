"""High-level dataset-agnostic response fitting for WaX/shift descriptor tables."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import pandas as pd

from regression import (
    BootstrapResult,
    RelationFit,
    RelationSpec,
    VarianceDecomposition,
    bootstrap_relation,
    decompose_variance,
    fit_relation,
    prepare_frame,
)


@dataclass(frozen=True)
class ShiftResponseResult:
    """Bundled fit, optional FWL Shapley decomposition, and optional bootstrap summary."""

    fit: RelationFit
    decomposition: VarianceDecomposition | None
    bootstrap: BootstrapResult | None
    prepared_frame: pd.DataFrame
    scaling: dict[str, dict[str, float]]
    predictors: tuple[str, ...]

    def summary_table(self) -> pd.DataFrame:
        """Return bootstrap summary when available, otherwise OLS/FWL parameter inference."""

        if self.bootstrap is not None:
            return self.bootstrap.summary.copy()
        return self.fit.summary()

    def variance_table(self) -> pd.DataFrame:
        """Return flattened Shapley R2 decomposition table."""

        if self.decomposition is None:
            raise ValueError("variance decomposition was not requested; supply blocks=...")
        return self.decomposition.to_frame()


def analyze_shift_response(
    frame: pd.DataFrame,
    *,
    target: str,
    predictors: Sequence[str] = (),
    effects: Mapping[str, str] | None = None,
    interactions: Mapping[str, tuple[str, str]] | Sequence[tuple[str, str]] = (),
    standardize_fields: Sequence[str] = (),
    environment_col: str | None = None,
    weights_col: str | None = None,
    blocks: Mapping[str, Sequence[str]] | None = None,
    nested_blocks: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    cluster: str | None = None,
    strata: str | None = None,
    bootstrap_replicates: int = 0,
    seed: int = 42,
    use_fwl: bool = True,
    ci_level: float = 0.95,
    allow_rank_deficient_effects: bool = False,
) -> ShiftResponseResult:
    """Fit target ~ predictors (+ controls/interactions) with FWL projection and decomposition."""

    normalized_blocks = (
        {str(k): tuple(str(col) for col in v) for k, v in blocks.items()}
        if blocks is not None
        else {}
    )
    normalized_nested = (
        {
            str(parent): {str(child): tuple(str(col) for col in cols) for child, cols in children.items()}
            for parent, children in nested_blocks.items()
        }
        if nested_blocks is not None
        else {}
    )
    spec = RelationSpec(
        target=target,
        predictors=tuple(str(col) for col in predictors),
        effects=effects,
        interactions=interactions if isinstance(interactions, Mapping) else tuple(interactions),
        standardize_fields=tuple(str(col) for col in standardize_fields),
        environment_col=environment_col,
        weights_col=weights_col,
        blocks=normalized_blocks,
        nested_blocks=normalized_nested,
    )
    prepared, scaling, resolved_predictors = prepare_frame(frame, spec)
    fit_spec = RelationSpec(
        target=spec.target,
        predictors=resolved_predictors,
        effects=spec.effects,
        weights_col=spec.weights_col,
        blocks=spec.blocks,
        nested_blocks=spec.nested_blocks,
    )
    fit_result = fit_relation(
        prepared,
        fit_spec,
        use_fwl=use_fwl,
        allow_rank_deficient_effects=allow_rank_deficient_effects,
    )

    decomposition: VarianceDecomposition | None = None
    if normalized_blocks:
        decomposition = decompose_variance(
            prepared,
            fit_spec,
            allow_rank_deficient_effects=allow_rank_deficient_effects,
        )

    bootstrap_result: BootstrapResult | None = None
    if int(bootstrap_replicates) > 0:
        if cluster is None:
            raise ValueError("cluster must be provided when bootstrap_replicates > 0")
        bootstrap_result = bootstrap_relation(
            prepared,
            fit_spec,
            cluster=cluster,
            strata=strata,
            replicates=bootstrap_replicates,
            seed=seed,
            use_fwl=use_fwl,
            ci_level=ci_level,
            allow_rank_deficient_effects=allow_rank_deficient_effects,
        )

    return ShiftResponseResult(
        fit=fit_result,
        decomposition=decomposition,
        bootstrap=bootstrap_result,
        prepared_frame=prepared,
        scaling=scaling,
        predictors=resolved_predictors,
    )


__all__ = [
    "ShiftResponseResult",
    "analyze_shift_response",
]

"""Cluster bootstrap resampling for full and FWL-projected regressions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ols import design, fit_relation
from .spec import RelationSpec, _numeric, _require_columns, prepare_frame


@dataclass(frozen=True)
class BootstrapResult:
    """Cluster bootstrap draws and percentile summary statistics."""

    draws: pd.DataFrame
    summary: pd.DataFrame


def cluster_bootstrap(
    frame: pd.DataFrame,
    response: str,
    predictors: Sequence[str],
    effects: Mapping[str, str] | None = None,
    *,
    cluster: str,
    strata: str,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Resample complete clusters within each stratum and refit the model."""

    if int(replicates) <= 0:
        raise ValueError("replicates must be positive")
    _numeric(frame, [response, *predictors])
    _require_columns(frame, [cluster, strata])
    if frame.groupby(cluster, dropna=False)[strata].nunique().gt(1).any():
        raise ValueError("each cluster must belong to exactly one stratum")
    matrix = design(frame, predictors, effects)
    x = matrix.to_numpy(float)
    y = frame[response].to_numpy(float)
    groups = [
        part[cluster].drop_duplicates().to_numpy()
        for _, part in frame.groupby(strata, sort=True)
    ]
    indices = {
        key: np.flatnonzero(frame[cluster].eq(key).to_numpy())
        for key in frame[cluster].drop_duplicates()
    }
    rng = np.random.default_rng(int(seed))
    draws: list[np.ndarray] = []
    for _ in range(int(replicates)):
        rows = np.concatenate(
            [indices[key] for group in groups for key in rng.choice(group, len(group), replace=True)]
        )
        draws.append(np.linalg.lstsq(x[rows], y[rows], rcond=None)[0])
    return pd.DataFrame(draws, columns=matrix.columns)


def bootstrap_relation(
    frame: pd.DataFrame,
    spec_or_target: RelationSpec | str,
    predictors: Sequence[str] | None = None,
    effects: Mapping[str, str] | None = None,
    *,
    cluster: str,
    strata: str | None = None,
    replicates: int = 2000,
    seed: int = 42,
    weights: str | Sequence[float] | np.ndarray | None = None,
    use_fwl: bool = True,
    ci_level: float = 0.95,
    allow_rank_deficient_effects: bool = False,
) -> BootstrapResult:
    """Run stratified or unstratified cluster bootstrap using RelationSpec and optional FWL."""

    if int(replicates) <= 0:
        raise ValueError("replicates must be positive")
    if not 0.0 < float(ci_level) < 1.0:
        raise ValueError("ci_level must be strictly between 0 and 1")

    if isinstance(spec_or_target, RelationSpec):
        spec = spec_or_target
        prepared, _, resolved_predictors = prepare_frame(frame, spec)
        target = spec.target
        eff = spec.effects
        weight_arg = spec.weights_col if weights is None else weights
    else:
        target = str(spec_or_target)
        prepared = frame
        resolved_predictors = tuple(str(col) for col in (predictors or ()))
        eff = effects
        weight_arg = weights

    _numeric(prepared, [target, *resolved_predictors])
    required = [cluster] + ([strata] if strata is not None else [])
    _require_columns(prepared, required)
    if strata is not None:
        if prepared.groupby(cluster, dropna=False)[strata].nunique().gt(1).any():
            raise ValueError("each cluster must belong to exactly one stratum")
        groups = [
            part[cluster].drop_duplicates().to_numpy()
            for _, part in prepared.groupby(strata, sort=True)
        ]
    else:
        groups = [prepared[cluster].drop_duplicates().to_numpy()]

    indices = {
        key: np.flatnonzero(prepared[cluster].eq(key).to_numpy())
        for key in prepared[cluster].drop_duplicates()
    }

    point_fit = fit_relation(
        prepared,
        target,
        resolved_predictors,
        eff,
        weights=weight_arg,
        use_fwl=use_fwl,
        allow_rank_deficient_effects=allow_rank_deficient_effects,
    )

    weight_series: np.ndarray | None = None
    if weight_arg is not None and not isinstance(weight_arg, str):
        weight_series = np.asarray(weight_arg, dtype=float)

    rng = np.random.default_rng(int(seed))
    draw_rows: list[np.ndarray] = []
    for _ in range(int(replicates)):
        rows = np.concatenate(
            [indices[key] for group in groups for key in rng.choice(group, len(group), replace=True)]
        )
        sampled = prepared.iloc[rows].reset_index(drop=True)
        sampled_weights = (
            weight_series[rows] if weight_series is not None else weight_arg
        )
        rep_fit = fit_relation(
            sampled,
            target,
            resolved_predictors,
            eff,
            weights=sampled_weights,
            use_fwl=use_fwl,
            allow_rank_deficient_effects=allow_rank_deficient_effects,
        )
        draw_rows.append(rep_fit.coefficients.to_numpy(dtype=float))

    draws = pd.DataFrame(draw_rows, columns=list(resolved_predictors))
    alpha = (1.0 - float(ci_level)) / 2.0
    summary_rows = []
    for col in resolved_predictors:
        values = draws[col].to_numpy(dtype=float)
        summary_rows.append(
            {
                "predictor": col,
                "estimate": float(point_fit.coefficients[col]),
                "std_error": float(np.std(values, ddof=1)) if len(values) > 1 else float("nan"),
                "ci_low": float(np.quantile(values, alpha)),
                "ci_high": float(np.quantile(values, 1.0 - alpha)),
                "bootstrap_p": float(
                    2.0 * min(float(np.mean(values <= 0.0)), float(np.mean(values >= 0.0)))
                ),
            }
        )
    return BootstrapResult(draws=draws, summary=pd.DataFrame(summary_rows))


__all__ = [
    "BootstrapResult",
    "bootstrap_relation",
    "cluster_bootstrap",
]

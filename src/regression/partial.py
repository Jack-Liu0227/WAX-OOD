"""Partial response curve evaluation across arbitrary predictor grids."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from .ols import Fit, RelationFit


def predict_partial_response(
    fit_result: Fit | RelationFit | pd.Series,
    design_matrix: pd.DataFrame,
    *,
    vary_predictor: str,
    grid: Sequence[float] | np.ndarray,
    zero_predictors: Sequence[str] = (),
    draws: pd.DataFrame | None = None,
    ci_level: float = 0.95,
) -> pd.DataFrame:
    """Evaluate partial response and optional bootstrap intervals along a 1D predictor grid."""

    if not 0.0 < float(ci_level) < 1.0:
        raise ValueError("ci_level must be strictly between 0 and 1")
    if isinstance(fit_result, pd.Series):
        coef = fit_result
    elif isinstance(fit_result, RelationFit):
        coef = fit_result.all_coefficients
    else:
        coef = fit_result.coefficients

    if vary_predictor not in design_matrix.columns:
        raise KeyError(f"vary_predictor {vary_predictor!r} not in design_matrix")
    for col in zero_predictors:
        if col not in design_matrix.columns:
            raise KeyError(f"zero_predictor {col!r} not in design_matrix")

    missing_coef = [col for col in design_matrix.columns if col not in coef.index]
    if missing_coef:
        raise KeyError(f"coefficients missing design_matrix columns: {missing_coef}")

    aligned_coef = coef.reindex(design_matrix.columns).to_numpy(dtype=float)
    base_vector = design_matrix.mean(axis=0).astype(float)
    for col in zero_predictors:
        base_vector[col] = 0.0

    aligned_draws: np.ndarray | None = None
    if draws is not None:
        missing_draw_cols = [col for col in design_matrix.columns if col not in draws.columns]
        if missing_draw_cols:
            raise KeyError(f"draws missing design_matrix columns: {missing_draw_cols}")
        aligned_draws = draws[design_matrix.columns].to_numpy(dtype=float)

    alpha = (1.0 - float(ci_level)) / 2.0
    rows: list[dict[str, float]] = []
    for value in grid:
        vec = base_vector.copy()
        vec[vary_predictor] = float(value)
        vec_np = vec.to_numpy(dtype=float)
        row: dict[str, float] = {
            vary_predictor: float(value),
            "estimate": float(vec_np @ aligned_coef),
        }
        if aligned_draws is not None:
            preds = aligned_draws @ vec_np
            row["ci_low"] = float(np.quantile(preds, alpha))
            row["ci_high"] = float(np.quantile(preds, 1.0 - alpha))
        rows.append(row)
    return pd.DataFrame(rows)


__all__ = ["predict_partial_response"]

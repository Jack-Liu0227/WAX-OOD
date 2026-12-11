"""Frisch-Waugh-Lovell orthogonalization and residual-space OLS primitives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .spec import _numeric, _require_columns


@dataclass(frozen=True)
class ResidualizedSystem:
    """Outcome and predictors projected onto the orthogonal complement of controls."""

    target_residual: np.ndarray
    predictor_residuals: np.ndarray
    predictor_names: tuple[str, ...]
    baseline_matrix: np.ndarray
    baseline_columns: tuple[str, ...]
    weighted_target: np.ndarray
    weighted_predictors: np.ndarray
    baseline_sse: float
    total_ss: float
    n_obs: int
    baseline_rank: int
    weights: np.ndarray | None = None

    def select(self, predictors: Sequence[str]) -> np.ndarray:
        """Slice residualized predictor columns by name in caller order."""

        names = tuple(str(name) for name in predictors)
        if not names:
            return np.empty((self.n_obs, 0), dtype=float)
        index_by_name = {name: idx for idx, name in enumerate(self.predictor_names)}
        missing = [name for name in names if name not in index_by_name]
        if missing:
            raise KeyError(f"unknown predictor(s) in ResidualizedSystem: {missing}")
        indices = [index_by_name[name] for name in names]
        return self.predictor_residuals[:, indices]


@dataclass(frozen=True)
class ResidualizedFit:
    """Least-squares fit on already residualized target and predictor matrices."""

    coefficients: np.ndarray
    standard_errors: np.ndarray
    fitted_residualized: np.ndarray
    residuals_weighted: np.ndarray
    sse: float
    r2: float
    rank: int
    df_residual: int


def build_baseline_design(
    frame: pd.DataFrame,
    effects: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build intercept plus optional fixed-effect indicator columns."""

    effects = dict(effects or {})
    _require_columns(frame, tuple(effects))
    pieces = [pd.DataFrame({"Intercept": np.ones(len(frame), dtype=float)}, index=frame.index)]
    for column, prefix in effects.items():
        if frame[column].isna().any():
            raise ValueError(f"fixed-effect identity contains missing values: {column}")
        pieces.append(pd.get_dummies(frame[column], prefix=prefix, drop_first=True, dtype=float))
    matrix = pd.concat(pieces, axis=1)
    if matrix.columns.duplicated().any():
        duplicated = matrix.columns[matrix.columns.duplicated()].tolist()
        raise ValueError(f"design matrix contains duplicate columns: {duplicated}")
    return matrix


def resolve_weights(
    frame: pd.DataFrame,
    weights: str | Sequence[float] | np.ndarray | None,
) -> np.ndarray | None:
    """Validate optional positive observation weights."""

    if weights is None:
        return None
    if isinstance(weights, str):
        _numeric(frame, [weights])
        arr = frame[weights].to_numpy(dtype=float)
    else:
        arr = np.asarray(weights, dtype=float)
        if arr.ndim != 1 or len(arr) != len(frame):
            raise ValueError("weights must be a 1D array matching frame length")
    if not np.isfinite(arr).all() or np.any(arr <= 0.0):
        raise ValueError("weights must be finite and strictly positive")
    return arr


def residualize(
    frame: pd.DataFrame,
    target: str,
    predictors: Sequence[str],
    effects: Mapping[str, str] | None = None,
    *,
    weights: str | Sequence[float] | np.ndarray | None = None,
    tol: float = 1e-10,
    allow_rank_deficient_effects: bool = False,
) -> ResidualizedSystem:
    """Partial out intercept and fixed effects from target and predictors via FWL."""

    if len(frame) == 0:
        raise ValueError("cannot fit regression on an empty DataFrame")
    predictors = tuple(dict.fromkeys(str(col) for col in predictors))
    _numeric(frame, [target, *predictors])
    weight_arr = resolve_weights(frame, weights)

    baseline_df = build_baseline_design(frame, effects)
    baseline_raw = baseline_df.to_numpy(dtype=float)
    y_raw = frame[target].to_numpy(dtype=float)
    x_raw = (
        frame.loc[:, list(predictors)].to_numpy(dtype=float)
        if predictors
        else np.empty((len(frame), 0), dtype=float)
    )

    if weight_arr is not None:
        sqrt_w = np.sqrt(weight_arr)
        weighted_mean = float(np.sum(weight_arr * y_raw) / np.sum(weight_arr))
        total_ss = float(np.sum(weight_arr * (y_raw - weighted_mean) ** 2))
        b_work = baseline_raw * sqrt_w[:, None]
        y_work = y_raw * sqrt_w
        x_work = x_raw * sqrt_w[:, None]
    else:
        total_ss = float(np.sum((y_raw - y_raw.mean()) ** 2))
        b_work = baseline_raw
        y_work = y_raw
        x_work = x_raw

    if not np.isfinite(total_ss) or total_ss <= 0.0:
        raise ValueError("regression response must be nonconstant")

    u, singular, _ = np.linalg.svd(b_work, full_matrices=False)
    if singular.size == 0 or singular[0] <= 0.0:
        raise ValueError("baseline fixed-effects matrix has zero norm")
    effective_tol = max(float(tol), max(b_work.shape) * np.finfo(float).eps)
    baseline_rank = int(np.sum(singular > effective_tol * singular[0]))
    if not allow_rank_deficient_effects and baseline_rank < b_work.shape[1]:
        raise ValueError("rank-deficient fixed-effects design matrix")

    basis = u[:, :baseline_rank]
    y_residual = y_work - basis @ (basis.T @ y_work)
    x_residual = x_work - basis @ (basis.T @ x_work) if x_work.shape[1] else x_work.copy()
    baseline_sse = float(y_residual @ y_residual)

    return ResidualizedSystem(
        target_residual=y_residual,
        predictor_residuals=x_residual,
        predictor_names=predictors,
        baseline_matrix=b_work,
        baseline_columns=tuple(baseline_df.columns),
        weighted_target=y_work,
        weighted_predictors=x_work,
        baseline_sse=baseline_sse,
        total_ss=total_ss,
        n_obs=len(frame),
        baseline_rank=baseline_rank,
        weights=weight_arr,
    )


def fit_residualized(
    system: ResidualizedSystem,
    predictors: Sequence[str] | None = None,
    *,
    tol: float = 1e-10,
) -> ResidualizedFit:
    """Fit target_residual against selected predictor_residuals without intercept."""

    selected = system.predictor_names if predictors is None else tuple(str(p) for p in predictors)
    if not selected:
        df_res = system.n_obs - system.baseline_rank
        return ResidualizedFit(
            coefficients=np.empty(0, dtype=float),
            standard_errors=np.empty(0, dtype=float),
            fitted_residualized=np.zeros(system.n_obs, dtype=float),
            residuals_weighted=system.target_residual.copy(),
            sse=system.baseline_sse,
            r2=1.0 - system.baseline_sse / system.total_ss,
            rank=0,
            df_residual=df_res,
        )

    x_res = system.select(selected)
    coef, _, rank, singular = np.linalg.lstsq(x_res, system.target_residual, rcond=None)
    fitted_res = x_res @ coef
    residuals_w = system.target_residual - fitted_res
    sse = float(residuals_w @ residuals_w)
    r2 = 1.0 - sse / system.total_ss
    df_res = system.n_obs - system.baseline_rank - int(rank)

    se = np.full(len(selected), np.nan, dtype=float)
    if df_res > 0 and int(rank) == len(selected) and singular.size > 0 and singular[0] > 0.0:
        _, s_vals, vt = np.linalg.svd(x_res, full_matrices=False)
        cutoff = max(float(tol), max(x_res.shape) * np.finfo(float).eps) * s_vals[0]
        keep = s_vals > cutoff
        if int(np.sum(keep)) == len(selected):
            sigma2 = sse / df_res
            inv_xtx_diag = np.sum((vt[keep].T / s_vals[keep]) ** 2, axis=1)
            se = np.sqrt(np.maximum(sigma2 * inv_xtx_diag, 0.0))

    return ResidualizedFit(
        coefficients=coef,
        standard_errors=se,
        fitted_residualized=fitted_res,
        residuals_weighted=residuals_w,
        sse=sse,
        r2=float(r2),
        rank=int(rank),
        df_residual=df_res,
    )


__all__ = [
    "ResidualizedFit",
    "ResidualizedSystem",
    "build_baseline_design",
    "fit_residualized",
    "residualize",
    "resolve_weights",
]

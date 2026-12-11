"""Least-squares relational regression supporting full OLS and FWL acceleration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .fwl import build_baseline_design, fit_residualized, residualize, resolve_weights
from .spec import RelationSpec, _numeric, _require_columns, prepare_frame


@dataclass(frozen=True)
class Fit:
    """Backward-compatible least-squares fit with labeled coefficients and fitted values."""

    coefficients: pd.Series
    fitted: np.ndarray
    r2: float
    rank: int


@dataclass(frozen=True)
class RelationFit:
    """Comprehensive least-squares fit for predictors, optional controls, and inference."""

    coefficients: pd.Series
    effect_coefficients: pd.Series
    all_coefficients: pd.Series
    standard_errors: pd.Series
    t_values: pd.Series
    p_values: pd.Series
    fitted: np.ndarray
    residuals: np.ndarray
    r2: float
    adj_r2: float
    rmse: float
    rank: int
    baseline_rank: int
    df_residual: int
    n_obs: int
    used_fwl: bool

    def summary(self) -> pd.DataFrame:
        """Return a tidy parameter table for the fitted predictors."""

        return pd.DataFrame(
            {
                "predictor": list(self.coefficients.index),
                "estimate": self.coefficients.to_numpy(dtype=float),
                "std_error": self.standard_errors.to_numpy(dtype=float),
                "t_value": self.t_values.to_numpy(dtype=float),
                "p_value": self.p_values.to_numpy(dtype=float),
            }
        )


def design(
    frame: pd.DataFrame,
    predictors: Sequence[str],
    effects: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Build an intercept, numeric predictors, and optional fixed effects."""

    predictors = tuple(str(column) for column in predictors)
    effects = dict(effects or {})
    _numeric(frame, predictors)
    _require_columns(frame, tuple(effects))
    baseline = build_baseline_design(frame, effects)
    pieces = [baseline[["Intercept"]]]
    if predictors:
        pieces.append(frame.loc[:, list(predictors)].astype(float))
    effect_cols = [col for col in baseline.columns if col != "Intercept"]
    if effect_cols:
        pieces.append(baseline[effect_cols])
    matrix = pd.concat(pieces, axis=1)
    if matrix.columns.duplicated().any():
        duplicated = matrix.columns[matrix.columns.duplicated()].tolist()
        raise ValueError(f"design matrix contains duplicate columns: {duplicated}")
    return matrix


def fit(
    frame: pd.DataFrame,
    response: str,
    predictors: Sequence[str],
    effects: Mapping[str, str] | None = None,
) -> Fit:
    """Fit a deterministic least-squares regression."""

    _numeric(frame, [response])
    matrix = design(frame, predictors, effects)
    x = matrix.to_numpy(float)
    y = frame[response].to_numpy(float)
    total = float(np.sum((y - y.mean()) ** 2))
    if total <= 0.0:
        raise ValueError("regression response must be nonconstant")
    coefficients, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ coefficients
    r2 = 1.0 - float(np.sum((y - fitted) ** 2)) / total
    return Fit(
        coefficients=pd.Series(coefficients, index=matrix.columns, dtype=float),
        fitted=fitted,
        r2=float(r2),
        rank=int(rank),
    )


def _inference_stats(
    coefficients: np.ndarray,
    standard_errors: np.ndarray,
    df_residual: int,
) -> tuple[np.ndarray, np.ndarray]:
    t_vals = np.full_like(coefficients, np.nan, dtype=float)
    p_vals = np.full_like(coefficients, np.nan, dtype=float)
    valid = np.isfinite(standard_errors) & (standard_errors > 0.0) & (df_residual > 0)
    if np.any(valid):
        t_vals[valid] = coefficients[valid] / standard_errors[valid]
        p_vals[valid] = 2.0 * stats.t.sf(np.abs(t_vals[valid]), df=df_residual)
    return t_vals, p_vals


def fit_relation(
    frame: pd.DataFrame,
    spec_or_target: RelationSpec | str,
    predictors: Sequence[str] | None = None,
    effects: Mapping[str, str] | None = None,
    *,
    weights: str | Sequence[float] | np.ndarray | None = None,
    use_fwl: bool = True,
    allow_rank_deficient_effects: bool = False,
) -> RelationFit:
    """Fit a dataset-agnostic relational OLS/WLS model with optional FWL projection."""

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

    if use_fwl:
        system = residualize(
            prepared,
            target,
            resolved_predictors,
            eff,
            weights=weight_arg,
            allow_rank_deficient_effects=allow_rank_deficient_effects,
        )
        res_fit = fit_residualized(system, resolved_predictors)
        pred_coef = res_fit.coefficients
        y_remaining = (
            system.weighted_target - system.weighted_predictors @ pred_coef
            if len(resolved_predictors)
            else system.weighted_target
        )
        eff_coef, *_ = np.linalg.lstsq(system.baseline_matrix, y_remaining, rcond=None)
        if system.weights is not None:
            sqrt_w = np.sqrt(system.weights)
            residuals = res_fit.residuals_weighted / sqrt_w
        else:
            residuals = res_fit.residuals_weighted
        y_raw = prepared[target].to_numpy(dtype=float)
        fitted = y_raw - residuals

        pred_series = pd.Series(pred_coef, index=resolved_predictors, dtype=float)
        eff_series = pd.Series(eff_coef, index=system.baseline_columns, dtype=float)
        all_series = pd.concat(
            [
                eff_series.loc[["Intercept"]],
                pred_series,
                eff_series.drop(index="Intercept"),
            ]
        )
        se_series = pd.Series(res_fit.standard_errors, index=resolved_predictors, dtype=float)
        t_vals, p_vals = _inference_stats(
            pred_coef, res_fit.standard_errors, res_fit.df_residual
        )
        total_rank = system.baseline_rank + res_fit.rank
        adj_r2 = (
            1.0 - (1.0 - res_fit.r2) * (system.n_obs - 1) / res_fit.df_residual
            if res_fit.df_residual > 0
            else float("nan")
        )
        rmse = float(np.sqrt(res_fit.sse / system.n_obs))
        return RelationFit(
            coefficients=pred_series,
            effect_coefficients=eff_series,
            all_coefficients=all_series,
            standard_errors=se_series,
            t_values=pd.Series(t_vals, index=resolved_predictors, dtype=float),
            p_values=pd.Series(p_vals, index=resolved_predictors, dtype=float),
            fitted=fitted,
            residuals=residuals,
            r2=res_fit.r2,
            adj_r2=float(adj_r2),
            rmse=rmse,
            rank=total_rank,
            baseline_rank=system.baseline_rank,
            df_residual=res_fit.df_residual,
            n_obs=system.n_obs,
            used_fwl=True,
        )

    _numeric(prepared, [target])
    weight_arr = resolve_weights(prepared, weight_arg)
    matrix = design(prepared, resolved_predictors, eff)
    x_raw = matrix.to_numpy(dtype=float)
    y_raw = prepared[target].to_numpy(dtype=float)
    baseline_cols = [col for col in matrix.columns if col not in resolved_predictors]
    b_raw = matrix[baseline_cols].to_numpy(dtype=float)

    if weight_arr is not None:
        sqrt_w = np.sqrt(weight_arr)
        weighted_mean = float(np.sum(weight_arr * y_raw) / np.sum(weight_arr))
        total_ss = float(np.sum(weight_arr * (y_raw - weighted_mean) ** 2))
        x_work = x_raw * sqrt_w[:, None]
        y_work = y_raw * sqrt_w
        b_work = b_raw * sqrt_w[:, None]
    else:
        total_ss = float(np.sum((y_raw - y_raw.mean()) ** 2))
        x_work = x_raw
        y_work = y_raw
        b_work = b_raw

    if not np.isfinite(total_ss) or total_ss <= 0.0:
        raise ValueError("regression response must be nonconstant")

    _, s_base, _ = np.linalg.svd(b_work, full_matrices=False)
    cutoff_base = max(1e-10, max(b_work.shape) * np.finfo(float).eps) * s_base[0]
    baseline_rank = int(np.sum(s_base > cutoff_base))
    if not allow_rank_deficient_effects and baseline_rank < b_work.shape[1]:
        raise ValueError("rank-deficient fixed-effects design matrix")

    all_coef, _, rank, s_all = np.linalg.lstsq(x_work, y_work, rcond=None)
    fitted = x_raw @ all_coef
    residuals = y_raw - fitted
    residuals_w = y_work - x_work @ all_coef
    sse = float(residuals_w @ residuals_w)
    r2 = 1.0 - sse / total_ss
    n_obs = len(prepared)
    df_residual = n_obs - int(rank)
    adj_r2 = (
        1.0 - (1.0 - r2) * (n_obs - 1) / df_residual if df_residual > 0 else float("nan")
    )
    rmse = float(np.sqrt(sse / n_obs))

    all_series = pd.Series(all_coef, index=matrix.columns, dtype=float)
    pred_series = all_series.loc[list(resolved_predictors)]
    eff_series = all_series.loc[baseline_cols]

    se_pred = np.full(len(resolved_predictors), np.nan, dtype=float)
    if df_residual > 0 and int(rank) == x_work.shape[1] and s_all.size > 0 and s_all[0] > 0.0:
        _, s_vals, vt = np.linalg.svd(x_work, full_matrices=False)
        cutoff = max(1e-10, max(x_work.shape) * np.finfo(float).eps) * s_vals[0]
        keep = s_vals > cutoff
        if int(np.sum(keep)) == x_work.shape[1]:
            sigma2 = sse / df_residual
            inv_diag = np.sum((vt[keep].T / s_vals[keep]) ** 2, axis=1)
            se_all = np.sqrt(np.maximum(sigma2 * inv_diag, 0.0))
            pred_idx = [matrix.columns.get_loc(col) for col in resolved_predictors]
            se_pred = se_all[pred_idx]

    t_vals, p_vals = _inference_stats(
        pred_series.to_numpy(dtype=float), se_pred, df_residual
    )
    return RelationFit(
        coefficients=pred_series,
        effect_coefficients=eff_series,
        all_coefficients=all_series,
        standard_errors=pd.Series(se_pred, index=resolved_predictors, dtype=float),
        t_values=pd.Series(t_vals, index=resolved_predictors, dtype=float),
        p_values=pd.Series(p_vals, index=resolved_predictors, dtype=float),
        fitted=fitted,
        residuals=residuals,
        r2=float(r2),
        adj_r2=float(adj_r2),
        rmse=rmse,
        rank=int(rank),
        baseline_rank=baseline_rank,
        df_residual=df_residual,
        n_obs=n_obs,
        used_fwl=False,
    )


__all__ = [
    "Fit",
    "RelationFit",
    "design",
    "fit",
    "fit_relation",
]

"""Cross-fitted orthogonal dose-response estimation within empirical support."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold
from sklearn.preprocessing import SplineTransformer

from .config import EstimatorSpec
from .treatments import EncodedTreatment


RESPONSE_CURVE_COLUMNS = (
    "task_id",
    "target_column",
    "feature_name",
    "role",
    "treatment_type",
    "candidate_source",
    "encoded_grid_value",
    "grid_value",
    "baseline_value",
    "effect_from_baseline",
    "effect_ci_low",
    "effect_ci_high",
    "local_derivative",
    "derivative_ci_low",
    "derivative_ci_high",
    "direction_stability",
    "source_direction_stability",
    "support_n",
    "source_n",
    "support_bandwidth",
    "response_status",
    "effect_unit",
    "source_validation",
)

RESPONSE_SUMMARY_COLUMNS = (
    "task_id",
    "target_column",
    "feature_name",
    "role",
    "candidate_source",
    "treatment_type",
    "n",
    "unique",
    "support_low",
    "support_high",
    "identified_grid_points",
    "median_direction_stability",
    "median_source_stability",
    "source_validation",
    "status",
    "adjustment_columns",
)


@dataclass(frozen=True)
class ResponseResult:
    curve: pd.DataFrame
    summary: pd.DataFrame
    bootstrap: pd.DataFrame
    source_sensitivity: pd.DataFrame
    fold_assignments: pd.DataFrame
    replay_state: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class JointResponseResult:
    surface: pd.DataFrame
    summary: pd.DataFrame
    bootstrap: pd.DataFrame
    replay_state: dict[str, Any] = field(default_factory=dict)


def _split_indices(
    n: int,
    folds: int,
    seed: int,
    groups: np.ndarray | None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    indices = np.arange(n)
    if groups is None:
        splitter = KFold(n_splits=min(folds, n), shuffle=True, random_state=seed)
        return [(indices[train], indices[test]) for train, test in splitter.split(indices)]
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < 2:
        return _split_indices(n, folds, seed, None)
    n_folds = min(folds, len(unique))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    fold_sizes = np.zeros(n_folds, dtype=int)
    fold_groups: list[list[object]] = [[] for _ in range(n_folds)]
    for offset in order[np.argsort(-counts[order], kind="stable")]:
        destination = int(np.argmin(fold_sizes))
        fold_groups[destination].append(unique[offset])
        fold_sizes[destination] += int(counts[offset])
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for held_groups in fold_groups:
        test_mask = np.isin(groups, held_groups)
        result.append((indices[~test_mask], indices[test_mask]))
    return result


def _basis(values: np.ndarray, knots: int, binary: bool) -> tuple[np.ndarray, object | None]:
    if binary:
        return values.reshape(-1, 1), None
    unique = np.unique(values)
    n_knots = min(knots, max(2, len(unique)))
    transformer = SplineTransformer(
        n_knots=n_knots,
        degree=min(3, n_knots - 1),
        include_bias=False,
        knots="quantile",
    )
    return transformer.fit_transform(values.reshape(-1, 1)), transformer


def _transform_basis(values: np.ndarray, transformer: object | None) -> np.ndarray:
    if transformer is None:
        return values.reshape(-1, 1)
    return np.asarray(transformer.transform(values.reshape(-1, 1)), dtype=float)


def _crossfit(
    y: np.ndarray,
    basis: np.ndarray,
    controls: np.ndarray,
    groups: np.ndarray | None,
    folds: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_hat = np.full(len(y), np.nan, dtype=float)
    basis_hat = np.full_like(basis, np.nan, dtype=float)
    fold_ids = np.full(len(y), -1, dtype=int)
    for fold_id, (train, test) in enumerate(_split_indices(len(y), folds, seed, groups)):
        fold_ids[test] = fold_id
        if controls.shape[1] == 0:
            y_hat[test] = float(np.mean(y[train]))
            basis_hat[test] = np.mean(basis[train], axis=0)
            continue
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x_train = imputer.fit_transform(controls[train])
        x_test = imputer.transform(controls[test])
        outcome_model = HistGradientBoostingRegressor(
            max_iter=150,
            learning_rate=0.05,
            max_leaf_nodes=15,
            l2_regularization=1.0,
            random_state=seed,
        )
        treatment_model = RandomForestRegressor(
            n_estimators=120,
            max_depth=6,
            min_samples_leaf=5,
            max_features=0.8,
            n_jobs=1,
            random_state=seed + 7919,
        )
        outcome_model.fit(x_train, y[train])
        treatment_target = basis[train]
        if treatment_target.shape[1] == 1:
            treatment_target = treatment_target.ravel()
        treatment_model.fit(x_train, treatment_target)
        y_hat[test] = outcome_model.predict(x_test)
        predicted_basis = np.asarray(treatment_model.predict(x_test), dtype=float)
        if predicted_basis.ndim == 1:
            predicted_basis = predicted_basis[:, None]
        basis_hat[test] = predicted_basis
    return y - y_hat, basis - basis_hat, fold_ids


def _ridge(x: np.ndarray, y: np.ndarray, alphas: tuple[float, ...]) -> RidgeCV:
    model = RidgeCV(alphas=alphas, fit_intercept=False)
    model.fit(x, y)
    return model


def _bootstrap_indices(
    n: int, rng: np.random.Generator, groups: np.ndarray | None
) -> np.ndarray:
    if groups is None:
        return rng.integers(0, n, size=n)
    unique = np.unique(groups)
    selected = rng.choice(unique, size=len(unique), replace=True)
    parts = [np.flatnonzero(groups == group) for group in selected]
    return np.concatenate(parts) if parts else np.arange(n)


def _support_counts(
    raw_values: np.ndarray,
    raw_grid: np.ndarray,
    sources: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, float]:
    span = float(np.quantile(raw_values, 0.75) - np.quantile(raw_values, 0.25))
    delta = float(np.median(np.diff(np.unique(raw_grid)))) if len(np.unique(raw_grid)) > 1 else 1.0
    bandwidth = max(span / 4.0, abs(delta) * 2.0, 1e-12)
    support = np.asarray([np.sum(np.abs(raw_values - point) <= bandwidth) for point in raw_grid], dtype=int)
    if sources is None:
        source_n = np.full(len(raw_grid), np.nan)
    else:
        source_n = np.asarray(
            [len(np.unique(sources[np.abs(raw_values - point) <= bandwidth])) for point in raw_grid],
            dtype=float,
        )
    return support, source_n, bandwidth


def fit_dose_response(
    frame: pd.DataFrame,
    *,
    task_id: str,
    target_column: str,
    treatment: EncodedTreatment,
    control_columns: tuple[str, ...],
    source_available: bool,
    estimator: EstimatorSpec,
    candidate_source: str,
) -> ResponseResult:
    """Estimate a causal-compatible response curve using orthogonal spline DML."""
    mask = treatment.analysis_mask & pd.to_numeric(frame[target_column], errors="coerce").notna()
    data = frame.loc[mask].copy()
    encoded = treatment.encoded.loc[mask].to_numpy(dtype=float)
    raw = treatment.raw.loc[mask].to_numpy(dtype=float)
    y = pd.to_numeric(data[target_column], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(encoded) & np.isfinite(raw) & np.isfinite(y)
    data, encoded, raw, y = data.loc[valid], encoded[valid], raw[valid], y[valid]
    if len(y) < estimator.minimum_local_support or len(np.unique(encoded)) < 2:
        support_low = float(np.min(raw)) if len(raw) else np.nan
        support_high = float(np.max(raw)) if len(raw) else np.nan
        summary = pd.DataFrame(
            [{
                "task_id": task_id,
                "target_column": target_column,
                "feature_name": treatment.feature,
                "role": treatment.role,
                "candidate_source": candidate_source,
                "treatment_type": treatment.type,
                "n": len(y),
                "unique": len(np.unique(encoded)),
                "support_low": support_low,
                "support_high": support_high,
                "identified_grid_points": 0,
                "median_direction_stability": np.nan,
                "median_source_stability": np.nan,
                "source_validation": "available" if source_available else "unavailable",
                "status": "insufficient_data",
                "adjustment_columns": ",".join(control_columns),
            }]
        ).loc[:, RESPONSE_SUMMARY_COLUMNS]
        replay_state = {
            "task_id": task_id,
            "target_column": target_column,
            "feature_name": treatment.feature,
            "role": treatment.role,
            "treatment_type": treatment.type,
            "effect_unit": treatment.effect_unit,
            "control_order": tuple(control_columns),
            "n": len(y),
            "unique": len(np.unique(encoded)),
            "status": "insufficient_data",
        }
        return ResponseResult(
            pd.DataFrame(columns=RESPONSE_CURVE_COLUMNS),
            summary,
            pd.DataFrame(),
            pd.DataFrame(),
            pd.DataFrame(),
            replay_state,
        )
    controls = (
        data.loc[:, list(control_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if control_columns
        else np.empty((len(data), 0), dtype=float)
    )
    groups = data["__source_id__"].astype(str).to_numpy() if source_available else None
    binary = treatment.type == "binary"
    basis, transformer = _basis(encoded, estimator.spline_knots, binary)
    lower, upper = np.quantile(encoded, estimator.support_quantiles)
    encoded_grid = np.asarray([0.0, 1.0]) if binary else np.linspace(lower, upper, estimator.grid_points)
    grid_basis = _transform_basis(encoded_grid, transformer)
    baseline = 0.0 if binary else float(np.median(encoded))
    baseline_basis = _transform_basis(np.asarray([baseline]), transformer)[0]
    seed_curves: list[np.ndarray] = []
    seed_coefficients: list[np.ndarray] = []
    residual_y_all: list[np.ndarray] = []
    residual_basis_all: list[np.ndarray] = []
    fold_assignment_rows: list[pd.DataFrame] = []
    for seed in estimator.seeds:
        residual_y, residual_basis, fold_ids = _crossfit(
            y, basis, controls, groups, estimator.folds, seed
        )
        model = _ridge(residual_basis, residual_y, estimator.ridge_alphas)
        coefficients = np.asarray(model.coef_, dtype=float)
        seed_coefficients.append(coefficients)
        seed_curves.append((grid_basis - baseline_basis) @ coefficients)
        residual_y_all.append(residual_y)
        residual_basis_all.append(residual_basis)
        sample_ids = (
            data["__sample_id__"].astype(str).to_numpy()
            if "__sample_id__" in data
            else data.index.astype(str).to_numpy()
        )
        fold_assignment_rows.append(
            pd.DataFrame(
                {
                    "task_id": task_id,
                    "feature_name": treatment.feature,
                    "seed": seed,
                    "sample_id": sample_ids,
                    "source_id": data["__source_id__"].astype(str).to_numpy(),
                    "fold_id": fold_ids,
                }
            )
        )
    curves = np.stack(seed_curves)
    curve = np.median(curves, axis=0)
    residual_y = np.mean(np.stack(residual_y_all), axis=0)
    residual_basis = np.mean(np.stack(residual_basis_all), axis=0)
    rng = np.random.default_rng(estimator.seeds[0] + 10007)
    bootstrap_curves = np.empty((estimator.bootstrap_replicates, len(encoded_grid)), dtype=float)
    bootstrap_coefficients = np.empty((estimator.bootstrap_replicates, basis.shape[1]), dtype=float)
    for replicate in range(estimator.bootstrap_replicates):
        sample = _bootstrap_indices(len(y), rng, groups)
        model = _ridge(residual_basis[sample], residual_y[sample], estimator.ridge_alphas)
        coef = np.asarray(model.coef_, dtype=float)
        bootstrap_coefficients[replicate] = coef
        bootstrap_curves[replicate] = (grid_basis - baseline_basis) @ coef
    curve_low, curve_high = np.quantile(bootstrap_curves, [0.025, 0.975], axis=0)
    raw_grid = treatment.raw_grid(encoded_grid)
    if binary:
        derivatives = np.column_stack([curves[:, 1] - curves[:, 0]] * 2)
        bootstrap_derivatives = np.column_stack(
            [bootstrap_curves[:, 1] - bootstrap_curves[:, 0]] * 2
        )
        derivative = np.full(2, curve[1] - curve[0])
    else:
        derivatives = np.asarray([np.gradient(item, raw_grid) for item in curves])
        bootstrap_derivatives = np.asarray(
            [np.gradient(item, raw_grid) for item in bootstrap_curves]
        )
        derivative = np.median(derivatives, axis=0)
    derivative_low, derivative_high = np.quantile(
        bootstrap_derivatives, [0.025, 0.975], axis=0
    )
    direction_stability = np.mean(
        np.sign(derivatives) == np.sign(derivative)[None, :], axis=0
    )
    support_n, source_n, bandwidth = _support_counts(raw, raw_grid, groups)
    supported = support_n >= estimator.minimum_local_support
    if source_available:
        supported &= source_n >= estimator.minimum_source_support
    directions = np.where(
        derivative_low > 0,
        "increasing",
        np.where(derivative_high < 0, "decreasing", "uncertain"),
    )
    response_status = np.where(
        ~supported,
        "out_of_support",
        np.where(
            direction_stability < estimator.minimum_direction_stability,
            "unstable",
            directions,
        ),
    )
    loo_rows: list[dict[str, object]] = []
    loo_derivatives: list[np.ndarray] = []
    loo_coefficients: list[np.ndarray] = []
    loo_sources: list[str] = []
    if groups is not None:
        counts = pd.Series(groups).value_counts()
        for source in counts[counts >= 5].index:
            keep = groups != source
            if keep.sum() < estimator.minimum_local_support:
                continue
            model = _ridge(residual_basis[keep], residual_y[keep], estimator.ridge_alphas)
            current_coefficients = np.asarray(model.coef_, dtype=float)
            current_curve = (grid_basis - baseline_basis) @ current_coefficients
            current_derivative = (
                np.full(2, current_curve[1] - current_curve[0])
                if binary
                else np.gradient(current_curve, raw_grid)
            )
            loo_derivatives.append(current_derivative)
            loo_coefficients.append(current_coefficients)
            loo_sources.append(str(source))
            loo_rows.append(
                {
                    "task_id": task_id,
                    "feature_name": treatment.feature,
                    "omitted_source": str(source),
                    "omitted_n": int(counts[source]),
                    "median_derivative": float(np.median(current_derivative)),
                    "direction": "increasing" if np.median(current_derivative) > 0 else "decreasing",
                }
            )
    if loo_derivatives:
        loo = np.stack(loo_derivatives)
        source_stability = np.mean(np.sign(loo) == np.sign(derivative)[None, :], axis=0)
    else:
        source_stability = np.full(len(raw_grid), np.nan)
    curve_frame = pd.DataFrame(
        {
            "task_id": task_id,
            "target_column": target_column,
            "feature_name": treatment.feature,
            "role": treatment.role,
            "treatment_type": treatment.type,
            "candidate_source": candidate_source,
            "encoded_grid_value": encoded_grid,
            "grid_value": raw_grid,
            "baseline_value": treatment.raw_grid(np.asarray([baseline]))[0],
            "effect_from_baseline": curve,
            "effect_ci_low": curve_low,
            "effect_ci_high": curve_high,
            "local_derivative": derivative,
            "derivative_ci_low": derivative_low,
            "derivative_ci_high": derivative_high,
            "direction_stability": direction_stability,
            "source_direction_stability": source_stability,
            "support_n": support_n,
            "source_n": source_n,
            "support_bandwidth": bandwidth,
            "response_status": response_status,
            "effect_unit": treatment.effect_unit,
            "source_validation": "available" if source_available else "unavailable",
        }
    )
    supported_directions = curve_frame[
        curve_frame["response_status"].isin(["increasing", "decreasing"])
    ]
    source_stability_values = pd.to_numeric(
        supported_directions.get("source_direction_stability", pd.Series(dtype=float)),
        errors="coerce",
    ).to_numpy(dtype=float)
    finite_source_stability = source_stability_values[np.isfinite(source_stability_values)]
    summary = pd.DataFrame(
        [{
            "task_id": task_id,
            "target_column": target_column,
            "feature_name": treatment.feature,
            "role": treatment.role,
            "candidate_source": candidate_source,
            "treatment_type": treatment.type,
            "n": len(y),
            "unique": len(np.unique(raw)),
            "support_low": float(np.min(raw_grid)),
            "support_high": float(np.max(raw_grid)),
            "identified_grid_points": len(supported_directions),
            "median_direction_stability": float(supported_directions["direction_stability"].median()) if not supported_directions.empty else np.nan,
            "median_source_stability": float(np.median(finite_source_stability)) if finite_source_stability.size else np.nan,
            "source_validation": "available" if source_available else "unavailable",
            "status": "supported" if not supported_directions.empty else "no_stable_response",
            "adjustment_columns": ",".join(control_columns),
        }]
    ).loc[:, RESPONSE_SUMMARY_COLUMNS]
    bootstrap_frame = pd.DataFrame(bootstrap_coefficients)
    bootstrap_frame.insert(0, "replicate", np.arange(len(bootstrap_frame)))
    bootstrap_frame.insert(0, "feature_name", treatment.feature)
    bootstrap_frame.insert(0, "task_id", task_id)
    residual_y_by_seed = np.stack(residual_y_all)
    residual_basis_by_seed = np.stack(residual_basis_all)
    fold_ids_by_seed = np.stack(
        [frame["fold_id"].to_numpy(dtype=int) for frame in fold_assignment_rows]
    )
    replay_state = {
        "task_id": task_id,
        "target_column": target_column,
        "feature_name": treatment.feature,
        "role": treatment.role,
        "treatment_type": treatment.type,
        "effect_unit": treatment.effect_unit,
        "control_order": tuple(control_columns),
        "sample_ids": tuple(
            data["__sample_id__"].astype(str)
            if "__sample_id__" in data
            else data.index.astype(str)
        ),
        "source_ids": tuple(data["__source_id__"].astype(str)),
        "encoded_values": encoded,
        "raw_values": raw,
        "encoded_grid": encoded_grid,
        "raw_grid": raw_grid,
        "baseline_encoded": baseline,
        "baseline_raw": treatment.raw_grid(np.asarray([baseline]))[0],
        "grid_basis_minus_baseline": grid_basis - baseline_basis,
        "seed_ids": np.asarray(estimator.seeds, dtype=int),
        "seed_coefficients": np.stack(seed_coefficients),
        "bootstrap_coefficients": bootstrap_coefficients,
        "fold_ids_by_seed": fold_ids_by_seed,
        "residual_outcomes_by_seed": residual_y_by_seed,
        "residual_treatment_basis_by_seed": residual_basis_by_seed,
        "oof_outcome_predictions_by_seed": y[None, :] - residual_y_by_seed,
        "oof_treatment_basis_predictions_by_seed": basis[None, :, :] - residual_basis_by_seed,
        "source_omission_ids": tuple(loo_sources),
        "source_omission_coefficients": (
            np.stack(loo_coefficients)
            if loo_coefficients
            else np.empty((0, basis.shape[1]), dtype=float)
        ),
    }
    return ResponseResult(
        curve_frame,
        summary,
        bootstrap_frame,
        pd.DataFrame(loo_rows),
        pd.concat(fold_assignment_rows, ignore_index=True),
        replay_state,
    )


def fit_joint_response(
    frame: pd.DataFrame,
    *,
    task_id: str,
    target_column: str,
    treatment_x: EncodedTreatment,
    treatment_y: EncodedTreatment,
    control_columns: tuple[str, ...],
    source_available: bool,
    estimator: EstimatorSpec,
) -> JointResponseResult:
    """Estimate a support-restricted two-treatment orthogonal response surface."""
    mask = treatment_x.analysis_mask & treatment_y.analysis_mask
    mask &= pd.to_numeric(frame[target_column], errors="coerce").notna()
    data = frame.loc[mask].copy()
    tx = treatment_x.encoded.loc[mask].to_numpy(dtype=float)
    ty = treatment_y.encoded.loc[mask].to_numpy(dtype=float)
    raw_x = treatment_x.raw.loc[mask].to_numpy(dtype=float)
    raw_y = treatment_y.raw.loc[mask].to_numpy(dtype=float)
    outcome = pd.to_numeric(data[target_column], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(tx) & np.isfinite(ty) & np.isfinite(raw_x) & np.isfinite(raw_y) & np.isfinite(outcome)
    data, tx, ty, raw_x, raw_y, outcome = data.loc[valid], tx[valid], ty[valid], raw_x[valid], raw_y[valid], outcome[valid]
    if (
        len(outcome) < estimator.minimum_local_support
        or len(np.unique(tx)) < 4
        or len(np.unique(ty)) < 4
    ):
        return JointResponseResult(
            pd.DataFrame(),
            pd.DataFrame(
                [{
                    "task_id": task_id,
                    "feature_x": treatment_x.feature,
                    "feature_y": treatment_y.feature,
                    "n": len(outcome),
                    "status": "insufficient_data",
                }]
            ),
            pd.DataFrame(),
        )
    basis_x, transformer_x = _basis(tx, estimator.spline_knots, False)
    basis_y, transformer_y = _basis(ty, estimator.spline_knots, False)
    tensor_basis = np.einsum("ij,ik->ijk", basis_x, basis_y).reshape(len(outcome), -1)
    controls = (
        data.loc[:, list(control_columns)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        if control_columns
        else np.empty((len(data), 0), dtype=float)
    )
    groups = data["__source_id__"].astype(str).to_numpy() if source_available else None
    side = max(12, int(np.ceil(np.sqrt(estimator.grid_points * 4))))
    x_low, x_high = np.quantile(tx, estimator.support_quantiles)
    y_low, y_high = np.quantile(ty, estimator.support_quantiles)
    x_grid = np.linspace(x_low, x_high, side)
    y_grid = np.linspace(y_low, y_high, side)
    mesh_x, mesh_y = np.meshgrid(x_grid, y_grid)
    points_x, points_y = mesh_x.ravel(), mesh_y.ravel()
    bx = _transform_basis(points_x, transformer_x)
    by = _transform_basis(points_y, transformer_y)
    grid_basis = np.einsum("ij,ik->ijk", bx, by).reshape(len(points_x), -1)
    baseline_x, baseline_y = float(np.median(tx)), float(np.median(ty))
    baseline_bx = _transform_basis(np.asarray([baseline_x]), transformer_x)
    baseline_by = _transform_basis(np.asarray([baseline_y]), transformer_y)
    baseline_basis = np.einsum("ij,ik->ijk", baseline_bx, baseline_by).reshape(1, -1)[0]
    seed_surfaces: list[np.ndarray] = []
    seed_coefficients: list[np.ndarray] = []
    residual_outcomes: list[np.ndarray] = []
    residual_bases: list[np.ndarray] = []
    fold_ids_all: list[np.ndarray] = []
    for seed in estimator.seeds:
        residual_outcome, residual_basis, fold_ids = _crossfit(
            outcome, tensor_basis, controls, groups, estimator.folds, seed
        )
        model = _ridge(residual_basis, residual_outcome, estimator.ridge_alphas)
        coefficients = np.asarray(model.coef_, dtype=float)
        seed_coefficients.append(coefficients)
        seed_surfaces.append((grid_basis - baseline_basis) @ coefficients)
        residual_outcomes.append(residual_outcome)
        residual_bases.append(residual_basis)
        fold_ids_all.append(fold_ids)
    surfaces = np.stack(seed_surfaces)
    surface = np.median(surfaces, axis=0)
    residual_outcome = np.mean(np.stack(residual_outcomes), axis=0)
    residual_basis = np.mean(np.stack(residual_bases), axis=0)
    rng = np.random.default_rng(estimator.seeds[0] + 21001)
    bootstrap_surfaces = np.empty((estimator.bootstrap_replicates, len(points_x)), dtype=float)
    bootstrap_coefficients = np.empty(
        (estimator.bootstrap_replicates, tensor_basis.shape[1]), dtype=float
    )
    for replicate in range(estimator.bootstrap_replicates):
        sample = _bootstrap_indices(len(outcome), rng, groups)
        model = _ridge(residual_basis[sample], residual_outcome[sample], estimator.ridge_alphas)
        coefficients = np.asarray(model.coef_, dtype=float)
        bootstrap_coefficients[replicate] = coefficients
        bootstrap_surfaces[replicate] = (grid_basis - baseline_basis) @ coefficients
    raw_x_grid = treatment_x.raw_grid(x_grid)
    raw_y_grid = treatment_y.raw_grid(y_grid)
    raw_mesh_x, raw_mesh_y = np.meshgrid(raw_x_grid, raw_y_grid)

    def gradients(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        matrix = values.reshape(side, side)
        derivative_y, derivative_x = np.gradient(matrix, raw_y_grid, raw_x_grid)
        return derivative_x.ravel(), derivative_y.ravel()

    seed_gradients = [gradients(values) for values in surfaces]
    derivative_x = np.median(np.stack([item[0] for item in seed_gradients]), axis=0)
    derivative_y = np.median(np.stack([item[1] for item in seed_gradients]), axis=0)
    bootstrap_gradients = [gradients(values) for values in bootstrap_surfaces]
    bootstrap_dx = np.stack([item[0] for item in bootstrap_gradients])
    bootstrap_dy = np.stack([item[1] for item in bootstrap_gradients])
    dx_low, dx_high = np.quantile(bootstrap_dx, [0.025, 0.975], axis=0)
    dy_low, dy_high = np.quantile(bootstrap_dy, [0.025, 0.975], axis=0)
    scale_x = max(float(np.std(raw_x)), 1e-12)
    scale_y = max(float(np.std(raw_y)), 1e-12)
    distances = np.sqrt(
        ((raw_mesh_x.ravel()[:, None] - raw_x[None, :]) / scale_x) ** 2
        + ((raw_mesh_y.ravel()[:, None] - raw_y[None, :]) / scale_y) ** 2
    )
    support_n = (distances <= 0.5).sum(axis=1)
    if groups is None:
        source_n = np.full(len(points_x), np.nan)
    else:
        source_n = np.asarray(
            [len(np.unique(groups[distances[index] <= 0.5])) for index in range(len(points_x))],
            dtype=float,
        )
    supported = support_n >= estimator.minimum_local_support
    if source_available:
        supported &= source_n >= estimator.minimum_source_support
    status_x = np.where(dx_low > 0, "increasing", np.where(dx_high < 0, "decreasing", "uncertain"))
    status_y = np.where(dy_low > 0, "increasing", np.where(dy_high < 0, "decreasing", "uncertain"))
    surface_frame = pd.DataFrame(
        {
            "task_id": task_id,
            "target_column": target_column,
            "feature_x": treatment_x.feature,
            "feature_y": treatment_y.feature,
            "grid_x": raw_mesh_x.ravel(),
            "grid_y": raw_mesh_y.ravel(),
            "effect_from_baseline": surface,
            "derivative_x": derivative_x,
            "derivative_y": derivative_y,
            "derivative_x_ci_low": dx_low,
            "derivative_x_ci_high": dx_high,
            "derivative_y_ci_low": dy_low,
            "derivative_y_ci_high": dy_high,
            "direction_x": status_x,
            "direction_y": status_y,
            "support_n": support_n,
            "source_n": source_n,
            "support_status": np.where(supported, "supported", "out_of_support"),
            "source_validation": "available" if source_available else "unavailable",
        }
    )
    summary = pd.DataFrame(
        [{
            "task_id": task_id,
            "feature_x": treatment_x.feature,
            "feature_y": treatment_y.feature,
            "n": len(outcome),
            "supported_grid_points": int(supported.sum()),
            "source_validation": "available" if source_available else "unavailable",
            "status": "supported" if supported.any() else "out_of_support",
            "adjustment_columns": ",".join(control_columns),
        }]
    )
    bootstrap_summary = pd.DataFrame(
        {
            "task_id": task_id,
            "feature_x": treatment_x.feature,
            "feature_y": treatment_y.feature,
            "grid_x": raw_mesh_x.ravel(),
            "grid_y": raw_mesh_y.ravel(),
            "derivative_x_ci_low": dx_low,
            "derivative_x_ci_high": dx_high,
            "derivative_y_ci_low": dy_low,
            "derivative_y_ci_high": dy_high,
        }
    )
    residual_outcomes_by_seed = np.stack(residual_outcomes)
    residual_bases_by_seed = np.stack(residual_bases)
    replay_state = {
        "task_id": task_id,
        "target_column": target_column,
        "feature_x": treatment_x.feature,
        "feature_y": treatment_y.feature,
        "control_order": tuple(control_columns),
        "sample_ids": tuple(
            data["__sample_id__"].astype(str)
            if "__sample_id__" in data
            else data.index.astype(str)
        ),
        "source_ids": tuple(data["__source_id__"].astype(str)),
        "encoded_x": tx,
        "encoded_y": ty,
        "raw_x": raw_x,
        "raw_y": raw_y,
        "encoded_grid_x": x_grid,
        "encoded_grid_y": y_grid,
        "raw_grid_x": raw_x_grid,
        "raw_grid_y": raw_y_grid,
        "baseline_encoded_x": baseline_x,
        "baseline_encoded_y": baseline_y,
        "grid_basis_minus_baseline": grid_basis - baseline_basis,
        "seed_ids": np.asarray(estimator.seeds, dtype=int),
        "seed_coefficients": np.stack(seed_coefficients),
        "bootstrap_coefficients": bootstrap_coefficients,
        "fold_ids_by_seed": np.stack(fold_ids_all),
        "residual_outcomes_by_seed": residual_outcomes_by_seed,
        "residual_treatment_basis_by_seed": residual_bases_by_seed,
        "oof_outcome_predictions_by_seed": outcome[None, :] - residual_outcomes_by_seed,
        "oof_treatment_basis_predictions_by_seed": (
            tensor_basis[None, :, :] - residual_bases_by_seed
        ),
    }
    return JointResponseResult(surface_frame, summary, bootstrap_summary, replay_state)

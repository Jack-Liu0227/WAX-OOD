"""Internal extrapolation observations and empirical severity calibration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.optimize import least_squares, minimize_scalar
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from model import fit_model

from .coverage import compute_coverage
from .severity import directional_target_severity, signed_target_severity, target_severity

_DEFAULT_FIT_MODEL = fit_model

SPLIT_AUDIT_COLUMNS = (
    "split_type", "split_id", "n_internal_train", "n_internal_held_out",
    "n_internal_train_target_unique", "split_skip_reason",
)


def _split_audit(observations: pd.DataFrame, skipped: pd.DataFrame) -> dict[str, Any]:
    columns = [name for name in SPLIT_AUDIT_COLUMNS if name in skipped]
    count = (len(observations[["split_type", "split_id"]].drop_duplicates())
             if {"split_type", "split_id"}.issubset(observations) else None)
    return {
        "internal_split_audit_version": 1,
        "n_internal_splits_used": count,
        "n_internal_splits_skipped": len(skipped),
        "internal_split_exclusions": skipped[columns].to_json(orient="records"),
    }


SCALE_FIT_MODES = ("oof_huber", "oof_winkler_continuous", "grid_cv")


@dataclass(frozen=True)
class CalibrationSettings:
    frontier_fractions: tuple[float, ...] = (0.1, 0.2, 0.3)
    cluster_count: int = 5
    random_folds: int = 5
    level: float = 0.90
    beta_y_prior: float = 0.30
    prior_strength: float = 5.0
    fit_fraction: float = 0.5
    sigma_floor_fraction: float = 1e-6
    min_fit_samples: int = 9
    quantile_unit: str = "sample_max"
    lambda_grid: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
    tuning_folds: int = 3
    scale_fit_mode: str = "oof_huber"
    lambda_max: float = 10.0
    lambda_prior_strength: float = 1e-4

    def __post_init__(self) -> None:
        if not self.frontier_fractions or any(
            not 0 < fraction < 1 for fraction in self.frontier_fractions
        ):
            raise ValueError("frontier_fractions must be nonempty fractions in (0, 1)")
        for value in (self.cluster_count, self.random_folds, self.min_fit_samples, self.tuning_folds):
            if not isinstance(value, int) or isinstance(value, bool) or value < 2:
                raise ValueError("Calibration counts must be integers >= 2")
        if not 0 < self.level < 1 or not 0 < self.fit_fraction < 1:
            raise ValueError("level and fit_fraction must lie in (0, 1)")
        if not np.isfinite(self.beta_y_prior):
            raise ValueError("beta_y_prior must be finite")
        if not np.isfinite(self.prior_strength) or self.prior_strength < 0:
            raise ValueError("prior_strength must be finite and nonnegative")
        if not np.isfinite(self.sigma_floor_fraction) or self.sigma_floor_fraction <= 0:
            raise ValueError("sigma_floor_fraction must be finite and positive")
        if self.quantile_unit not in {"sample_max", "observation"}:
            raise ValueError("quantile_unit must be sample_max or observation")
        if (not self.lambda_grid or len(set(self.lambda_grid)) != len(self.lambda_grid)
                or any(not np.isfinite(value) or value < 0 for value in self.lambda_grid)):
            raise ValueError("lambda_grid must contain distinct finite nonnegative values")
        if self.scale_fit_mode not in SCALE_FIT_MODES:
            raise ValueError(f"scale_fit_mode must be one of {SCALE_FIT_MODES}")
        if not np.isfinite(self.lambda_max) or self.lambda_max <= 0:
            raise ValueError("lambda_max must be finite and positive")
        if not np.isfinite(self.lambda_prior_strength) or self.lambda_prior_strength < 0:
            raise ValueError("lambda_prior_strength must be finite and nonnegative")


def conformal_quantile(scores: np.ndarray, level: float = 0.9) -> float:
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Conformal scores must be a nonempty finite vector")
    if (values < 0).any() or not 0 < level < 1:
        raise ValueError("Scores must be nonnegative and coverage level in (0, 1)")
    order = int(np.ceil((len(values) + 1) * level - 1e-12))
    if order > len(values):
        raise ValueError("Too few calibration samples for a finite conformal quantile")
    return float(np.sort(values)[order - 1])


def fit_labelled_clusters(
    features: pd.DataFrame, cluster_count: int, seed: int,
) -> tuple[StandardScaler, KMeans]:
    scaler = StandardScaler().fit(features)
    clusters = KMeans(n_clusters=cluster_count, n_init=10, random_state=seed)
    clusters.fit(scaler.transform(features))
    return scaler, clusters


def internal_splits(
    features: pd.DataFrame, targets: np.ndarray, ids: np.ndarray,
    settings: CalibrationSettings, *, seed: int, neighbors: int,
) -> list[tuple[str, str, np.ndarray, np.ndarray, str]]:
    """Build splits inside the supplied labelled set; never receives the outer pool."""
    indices = np.arange(len(targets))
    if len(features) != len(targets) or len(ids) != len(targets):
        raise ValueError("Internal split inputs must align")
    splits = []
    ranked = np.lexsort((ids, -targets))
    for fraction in settings.frontier_fractions:
        held = ranked[:int(np.ceil(fraction * len(indices))) ]
        splits.append(("frontier", str(fraction), np.setdiff1d(indices, held), held, ""))
    _, model = fit_labelled_clusters(features, settings.cluster_count, seed)
    labels = model.labels_
    if len(np.unique(labels)) != settings.cluster_count:
        raise ValueError("Internal clustering has fewer distinct clusters than configured")
    for cluster in sorted(np.unique(labels)):
        held = indices[labels == cluster]
        splits.append(("cluster", str(cluster), indices[labels != cluster], held, ""))
    for fold, (train, held) in enumerate(KFold(
        settings.random_folds, shuffle=True, random_state=seed
    ).split(indices)):
        splits.append(("random", str(fold), train, held, ""))
    viable = []
    for kind, split_id, train, held, _ in splits:
        if len(train) <= neighbors:
            reason = f"train_count_{len(train)}_not_greater_than_neighbors_{neighbors}"
        elif not len(held):
            reason = "empty_held_out_partition"
        elif np.ptp(targets[train]) == 0:
            reason = "constant_internal_training_target"
        else:
            reason = ""
        viable.append((kind, split_id, train, held, reason))
    usable = [split for split in viable if not split[4]]
    usable_kinds = {split[0] for split in usable}
    if "random" not in usable_kinds or not usable_kinds.intersection({"frontier", "cluster"}):
        counts = ", ".join(
            f"{split[0]}:{split[1]}={split[4]}" for split in viable if split[4]
        )
        raise ValueError(
            "No usable internal calibration split for random plus frontier/cluster evidence; "
            + counts
        )
    observed_ids = np.unique(np.concatenate([ids[split[3]] for split in usable]))
    if int(len(observed_ids) * settings.fit_fraction) < settings.min_fit_samples:
        raise ValueError("Too few distinct labelled samples remain after internal split exclusions")
    return viable


def _evaluate_internal_split(
    split_number: int,
    kind: str,
    split_id: str,
    train: np.ndarray,
    held: np.ndarray,
    skip_reason: str,
    features: pd.DataFrame,
    targets: np.ndarray,
    ids: np.ndarray,
    model_spec: dict[str, Any],
    seed: int,
    neighbors: int,
) -> pd.DataFrame:
    if skip_reason:
        return pd.DataFrame({
            "split_type": [kind], "split_id": [split_id], "sample_id": [pd.NA],
            "train_ids": [json.dumps(ids[train].tolist(), ensure_ascii=False)],
            "held_out_ids": [json.dumps(ids[held].tolist(), ensure_ascii=False)],
            "n_internal_train": [len(train)], "n_internal_held_out": [len(held)],
            "n_internal_train_target_unique": [int(np.unique(targets[train]).size)],
            "split_status": ["skipped"], "split_skip_reason": [skip_reason],
        })
    model = fit_model(model_spec, features.iloc[train], targets[train],
                      sample_ids=ids[train].tolist(), seed=seed + split_number)
    predictions = model.predict_distribution(features.iloc[held])
    severity = target_severity(predictions.mean, targets[train])
    realized = target_severity(targets[held], targets[train])
    dir_severity = directional_target_severity(predictions.mean, targets[train])
    sign_severity = signed_target_severity(predictions.mean, targets[train])
    coverage = compute_coverage(features.iloc[train], features.iloc[held], neighbors)
    return pd.DataFrame({
        "split_type": kind, "split_id": split_id, "sample_id": ids[held],
        "train_ids": json.dumps(ids[train].tolist(), ensure_ascii=False),
        "held_out_ids": json.dumps(ids[held].tolist(), ensure_ascii=False),
        "n_internal_train": len(train), "n_internal_held_out": len(held),
        "n_internal_train_target_unique": int(np.unique(targets[train]).size),
        "split_status": "used", "split_skip_reason": "", "mu": predictions.mean,
        "sigma_raw": predictions.require_std(), "actual_y": targets[held],
        "absolute_error": np.abs(targets[held] - predictions.mean),
        "r_y_hat": severity.ratios, "realized_r_y": realized.ratios,
        "r_y_dir": dir_severity.ratios,
        "r_y_signed": sign_severity.ratios,
        "r_x": coverage.ratios, "target_denominator": severity.denominator,
        "uncertainty_kind": predictions.uncertainty_kind,
    })


def collect_observations(
    features: pd.DataFrame, targets: np.ndarray, ids: np.ndarray,
    model_spec: dict[str, Any], settings: CalibrationSettings, *, seed: int, neighbors: int,
    jobs: int = 1,
) -> pd.DataFrame:
    splits = internal_splits(
        features, targets, ids, settings, seed=seed, neighbors=neighbors
    )
    effective_jobs = 1 if fit_model is not _DEFAULT_FIT_MODEL else max(1, int(jobs))
    if effective_jobs == 1 or len(splits) <= 1:
        records = [
            _evaluate_internal_split(
                split_number, kind, split_id, train, held, skip_reason,
                features, targets, ids, model_spec, seed, neighbors,
            )
            for split_number, (kind, split_id, train, held, skip_reason) in enumerate(splits)
        ]
    else:
        with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
            records = Parallel(n_jobs=min(effective_jobs, len(splits)))(
                delayed(_evaluate_internal_split)(
                    split_number, kind, split_id, train, held, skip_reason,
                    features, targets, ids, model_spec, seed, neighbors,
                )
                for split_number, (kind, split_id, train, held, skip_reason) in enumerate(splits)
            )
    return pd.concat(records, ignore_index=True)


@dataclass(frozen=True)
class SeverityCalibration:
    coefficients: np.ndarray
    quantile: float
    global_factor: float
    sigma_floor: float
    normal_quantile: float
    metadata: dict[str, Any]

    def scale(self, sigma: np.ndarray, r_y_hat: np.ndarray, r_x: np.ndarray) -> np.ndarray:
        design = np.column_stack((np.ones(len(sigma)), np.log(np.maximum(r_y_hat, 1e-12)),
                                  np.log(np.maximum(r_x, 1e-12))))
        exponent = design @ self.coefficients
        if np.any(np.abs(exponent) > 700):
            raise ValueError("Severity law extrapolation overflows; inspect calibration fit")
        return np.maximum(sigma, self.sigma_floor) * np.exp(exponent)

    def calibrated_std(
        self, sigma: np.ndarray, r_y_hat: np.ndarray, r_x: np.ndarray,
    ) -> np.ndarray:
        return self.quantile * self.scale(sigma, r_y_hat, r_x) / self.normal_quantile


def fit_calibration(
    observations: pd.DataFrame, settings: CalibrationSettings, *,
    target_scale: float, seed: int,
) -> tuple[SeverityCalibration, pd.DataFrame]:
    """Separate law-fit IDs from quantile IDs; OOF adaptive coverage remains empirical."""
    skipped = (observations.loc[observations.split_status.eq("skipped")].copy()
               if "split_status" in observations else observations.iloc[0:0].copy())
    observations = (observations.loc[observations.split_status.eq("used")].copy()
                    if "split_status" in observations else observations.copy())
    required = ["sigma_raw", "absolute_error", "r_y_hat", "r_x", "realized_r_y"]
    if not np.isfinite(observations[required].to_numpy(dtype=float)).all():
        raise ValueError("Calibration observations must be finite")
    if (observations[required] < 0).any().any() or target_scale <= 0:
        raise ValueError("Calibration magnitudes must be nonnegative; target scale positive")
    ids = np.sort(observations.sample_id.unique())
    shuffled = np.random.default_rng(seed).permutation(ids)
    fit_count = int(np.floor(len(ids) * settings.fit_fraction))
    fit_ids = shuffled[:fit_count]
    annotated = observations.copy()
    annotated["calibration_role"] = np.where(
        annotated.sample_id.isin(fit_ids), "law_fit", "quantile"
    )
    if not skipped.empty:
        skipped["calibration_role"] = "skipped_split"
    fitted = annotated.loc[annotated.calibration_role.eq("law_fit")]
    held = annotated.loc[annotated.calibration_role.eq("quantile")]
    if len(fit_ids) < settings.min_fit_samples:
        raise ValueError("Too few distinct labelled samples to fit the severity law")
    sigma_floor = target_scale * settings.sigma_floor_fraction
    design = np.column_stack((np.ones(len(fitted)),
                              np.log(np.maximum(fitted.r_y_hat, 1e-12)),
                              np.log(np.maximum(fitted.r_x, 1e-12))))
    response = np.log(np.maximum(fitted.absolute_error.to_numpy(), sigma_floor) /
                      np.maximum(fitted.sigma_raw.to_numpy(), sigma_floor))
    counts = fitted.groupby("sample_id").sample_id.transform("size").to_numpy()
    weights = 1.0 / np.sqrt(counts)

    def residual(coefficients: np.ndarray) -> np.ndarray:
        errors = weights * (design @ coefficients - response)
        return np.append(errors, np.sqrt(settings.prior_strength) *
                         (coefficients[1] - settings.beta_y_prior))

    solution = least_squares(residual, [0, settings.beta_y_prior, 0], loss="huber")
    if not solution.success:
        raise RuntimeError(f"Severity regression failed: {solution.message}")
    normal_quantile = float(norm.ppf((1 + settings.level) / 2))
    provisional = SeverityCalibration(solution.x, 1, 1, sigma_floor, normal_quantile, {})
    held = held.copy()
    held["score"] = held.absolute_error / provisional.scale(
        held.sigma_raw.to_numpy(), held.r_y_hat.to_numpy(), held.r_x.to_numpy()
    )
    scores = (held.score.to_numpy() if settings.quantile_unit == "observation"
              else held.groupby("sample_id").score.max().to_numpy())
    quantile = conformal_quantile(scores, settings.level)
    random = observations.loc[observations.split_type.eq("random")]
    global_scores = random.absolute_error / np.maximum(random.sigma_raw, sigma_floor)
    global_factor = conformal_quantile(global_scores.to_numpy(), settings.level) / normal_quantile
    metadata = {
        "alpha": solution.x[0], "beta_y": solution.x[1], "beta_x": solution.x[2],
        "q_hat": quantile, "global_factor": global_factor, "sigma_floor": sigma_floor,
        "n_fit_ids": len(fit_ids), "n_quantile_ids": held.sample_id.nunique(),
        "n_quantile_scores": len(scores),
        "prior_strength": settings.prior_strength,
        "prior_information_fraction": settings.prior_strength / (
            settings.prior_strength + float(np.sum((weights * design[:, 1]) ** 2))
        ),
        "calibration_r_y_hat_max": observations.r_y_hat.max(),
        "calibration_realized_r_y_max": observations.realized_r_y.max(),
        "sigma_floored_count": int((observations.sigma_raw < sigma_floor).sum()),
        "quantile_rule": settings.quantile_unit + "_finite_sample_order_statistic",
        "coverage_guarantee": "none_under_adaptive_OOD_and_overlapping_internal_training",
        **_split_audit(observations, skipped),
    }
    return SeverityCalibration(solution.x, quantile, global_factor, sigma_floor,
                               normal_quantile, metadata), pd.concat(
                                   [annotated, skipped], ignore_index=True, sort=False
                               )


def _predict_severity_interval(
    mu: np.ndarray,
    sigma: np.ndarray,
    r_values: np.ndarray,
    *,
    bias_model: Any,
    lambda_y: float,
    q_lo: float,
    q_hi: float,
    normal_quantile: float,
    sigma_floor: float,
    directional: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return corrected mean, upper-tail equivalent std and lower/upper interval limits."""
    mu_arr = np.asarray(mu, dtype=float)
    sigma_arr = np.maximum(np.asarray(sigma, dtype=float), sigma_floor)
    r_arr = np.asarray(r_values, dtype=float)
    if directional:
        r_input = np.maximum(r_arr, 0.0)
        r_magnitude = r_input
    else:
        r_input = r_arr
        r_magnitude = np.abs(r_input)

    bias = np.asarray(bias_model.predict(r_input), dtype=float)
    if directional:
        bias = np.maximum(bias, 0.0)
    mu_corrected = mu_arr + bias

    scale = sigma_arr * (1.0 + lambda_y * r_magnitude)
    sigma_upper = np.maximum(q_hi, 1e-6) * scale / normal_quantile
    interval_low = mu_corrected - q_lo * scale
    interval_high = mu_corrected + q_hi * scale
    return mu_corrected, sigma_upper, interval_low, interval_high


@dataclass(frozen=True)
class AsymmetricCalibration:
    bias_model: Any
    lambda_y: float
    q_lo: float
    q_hi: float
    normal_quantile: float
    sigma_floor: float
    metadata: dict[str, Any]

    def predict_interval(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        r_y_dir: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return corrected mean, upper-tail equivalent std and lower/upper interval limits."""
        return _predict_severity_interval(
            mu, sigma, r_y_dir,
            bias_model=self.bias_model, lambda_y=self.lambda_y,
            q_lo=self.q_lo, q_hi=self.q_hi,
            normal_quantile=self.normal_quantile, sigma_floor=self.sigma_floor,
            directional=True,
        )


@dataclass(frozen=True)
class BidirectionalCalibration:
    bias_model: Any
    lambda_y: float
    q_lo: float
    q_hi: float
    normal_quantile: float
    sigma_floor: float
    metadata: dict[str, Any]

    def predict_interval(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        r_y_signed: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return signed-bias corrected mean, upper-tail std and asymmetric interval limits."""
        return _predict_severity_interval(
            mu, sigma, r_y_signed,
            bias_model=self.bias_model, lambda_y=self.lambda_y,
            q_lo=self.q_lo, q_hi=self.q_hi,
            normal_quantile=self.normal_quantile, sigma_floor=self.sigma_floor,
            directional=False,
        )


def _fit_isotonic_bias(
    r_values: np.ndarray, residuals: np.ndarray, *, directional: bool,
) -> IsotonicRegression:
    if directional:
        model = IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip")
        target = np.maximum(residuals, 0.0)
    else:
        model = IsotonicRegression(increasing=True, out_of_bounds="clip")
        target = residuals
    model.fit(r_values, target)
    return model


def _predict_isotonic_bias(
    model: IsotonicRegression, r_values: np.ndarray, *, directional: bool,
) -> np.ndarray:
    raw = np.asarray(model.predict(np.asarray(r_values, dtype=float)), dtype=float)
    return np.maximum(raw, 0.0) if directional else raw


def _oof_winkler_score(
    lam: float,
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    r_mag: np.ndarray,
    y_fit: np.ndarray,
    sigma_fit: np.ndarray,
    alpha: float,
) -> float:
    scores: list[float] = []
    for train, held, corrected_train, corrected_held in fold_cache:
        train_scale = sigma_fit[train] * (1.0 + lam * r_mag[train])
        held_scale = sigma_fit[held] * (1.0 + lam * r_mag[held])
        q_lo_try = np.quantile(
            np.maximum(corrected_train - y_fit[train], 0.0) / train_scale,
            1.0 - alpha / 2.0,
            method="higher",
        )
        q_hi_try = np.quantile(
            np.maximum(y_fit[train] - corrected_train, 0.0) / train_scale,
            1.0 - alpha / 2.0,
            method="higher",
        )
        low = corrected_held - q_lo_try * held_scale
        high = corrected_held + q_hi_try * held_scale
        winkler = (
            (high - low)
            + (2.0 / alpha) * np.maximum(low - y_fit[held], 0.0)
            + (2.0 / alpha) * np.maximum(y_fit[held] - high, 0.0)
        )
        scores.extend(winkler.tolist())
    return float(np.mean(scores))


def _fit_scale_slope(
    r_fit: np.ndarray,
    y_fit: np.ndarray,
    mu_fit: np.ndarray,
    sigma_fit: np.ndarray,
    *,
    sigma_floor: float,
    settings: CalibrationSettings,
    seed: int,
    directional: bool,
) -> tuple[float, float, dict[str, Any]]:
    alpha = 1.0 - settings.level
    folds = min(settings.tuning_folds, len(r_fit))
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    mu_oof = np.empty_like(mu_fit)
    for train, held in KFold(folds, shuffle=True, random_state=seed).split(r_fit):
        fold_bias = _fit_isotonic_bias(
            r_fit[train], y_fit[train] - mu_fit[train], directional=directional,
        )
        corrected_train = mu_fit[train] + _predict_isotonic_bias(
            fold_bias, r_fit[train], directional=directional,
        )
        corrected_held = mu_fit[held] + _predict_isotonic_bias(
            fold_bias, r_fit[held], directional=directional,
        )
        mu_oof[held] = corrected_held
        fold_cache.append((train, held, corrected_train, corrected_held))

    r_mag = np.maximum(r_fit, 0.0) if directional else np.abs(r_fit)
    mode = settings.scale_fit_mode
    if mode == "grid_cv":
        cv_scores = {
            float(lam): _oof_winkler_score(
                float(lam), fold_cache, r_mag, y_fit, sigma_fit, alpha,
            )
            for lam in settings.lambda_grid
        }
        best_lambda = min(cv_scores, key=lambda lam: (cv_scores[lam], lam))
        best_winkler = cv_scores[best_lambda]
        return best_lambda, best_winkler, {
            "scale_fit_mode": mode,
            "scale_selection": "held_out_KFold_Winkler_with_bias_refit_inside_fit_split",
            "tuning_folds": folds,
            "lambda_cv_scores": json.dumps(cv_scores, sort_keys=True),
        }

    if mode == "oof_winkler_continuous":
        if np.ptp(r_mag) <= 1e-12:
            best_lambda = 0.0
            best_winkler = _oof_winkler_score(0.0, fold_cache, r_mag, y_fit, sigma_fit, alpha)
            return best_lambda, best_winkler, {
                "scale_fit_mode": mode,
                "scale_selection": "continuous_KFold_Winkler_degenerate_constant_severity",
                "tuning_folds": folds,
                "lambda_max": settings.lambda_max,
                "lambda_cv_scores": json.dumps({"0": best_winkler}),
            }
        coarse = np.unique(np.clip(np.concatenate((
            np.array([0.0]),
            np.geomspace(0.02, settings.lambda_max, 24),
            np.asarray(settings.lambda_grid, dtype=float),
        )), 0.0, settings.lambda_max))
        coarse_scores = [
            _oof_winkler_score(float(lam), fold_cache, r_mag, y_fit, sigma_fit, alpha)
            for lam in coarse
        ]
        best_idx = int(np.argmin(coarse_scores))
        lo = float(coarse[max(0, best_idx - 1)])
        hi = float(coarse[min(len(coarse) - 1, best_idx + 1)])
        best_lambda = float(coarse[best_idx])
        best_winkler = float(coarse_scores[best_idx])
        if hi > lo:
            opt = minimize_scalar(
                lambda lam: _oof_winkler_score(
                    float(lam), fold_cache, r_mag, y_fit, sigma_fit, alpha,
                ),
                bounds=(lo, hi),
                method="bounded",
            )
            if opt.success and float(opt.fun) <= best_winkler:
                best_lambda = float(opt.x)
                best_winkler = float(opt.fun)
        return best_lambda, best_winkler, {
            "scale_fit_mode": mode,
            "scale_selection": "continuous_KFold_Winkler_with_bias_refit_inside_fit_split",
            "tuning_folds": folds,
            "lambda_max": settings.lambda_max,
            "lambda_cv_scores": json.dumps({f"{best_lambda:.6g}": best_winkler}),
        }

    # mode == "oof_huber": continuous log-scale Huber regression on OOF residuals
    fit_alpha = 0.0
    if np.ptp(r_mag) <= 1e-12:
        best_lambda = 0.0
    else:
        log_ratio = np.log(np.maximum(np.abs(y_fit - mu_oof), sigma_floor) / sigma_fit)
        prior_weight = float(np.sqrt(settings.lambda_prior_strength))

        def _scale_residual(params: np.ndarray) -> np.ndarray:
            alpha_scale, lam = float(params[0]), float(params[1])
            residual = alpha_scale + np.log1p(lam * r_mag) - log_ratio
            if prior_weight > 0.0:
                return np.append(residual, prior_weight * lam)
            return residual

        init_alpha = float(np.clip(np.median(log_ratio), -19.0, 19.0))
        solution = least_squares(
            _scale_residual,
            x0=np.array([init_alpha, 0.5], dtype=float),
            bounds=(np.array([-20.0, 0.0]), np.array([20.0, settings.lambda_max])),
            loss="huber",
        )
        if not solution.success:
            raise RuntimeError(f"Continuous severity slope fit failed: {solution.message}")
        fit_alpha, best_lambda = float(solution.x[0]), float(solution.x[1])
        if best_lambda < 1e-12:
            best_lambda = 0.0
    best_winkler = _oof_winkler_score(best_lambda, fold_cache, r_mag, y_fit, sigma_fit, alpha)
    return best_lambda, best_winkler, {
        "scale_fit_mode": mode,
        "scale_selection": "continuous_OOF_Huber_log_scale_with_bias_refit_inside_fit_split",
        "tuning_folds": folds,
        "lambda_max": settings.lambda_max,
        "lambda_prior_strength": settings.lambda_prior_strength,
        "lambda_fit_alpha": fit_alpha,
        "lambda_cv_scores": json.dumps({f"{best_lambda:.6g}": best_winkler}),
    }


def _fit_severity_calibrator(
    observations: pd.DataFrame,
    settings: CalibrationSettings,
    *,
    target_scale: float,
    seed: int,
    directional: bool,
) -> tuple[AsymmetricCalibration | BidirectionalCalibration, pd.DataFrame]:
    severity_col = "r_y_dir" if directional else "r_y_signed"
    skipped = (observations.loc[observations.split_status.eq("skipped")].copy()
               if "split_status" in observations else observations.iloc[0:0].copy())
    observations = (observations.loc[observations.split_status.eq("used")].copy()
                    if "split_status" in observations else observations.copy())
    required = ["sigma_raw", "absolute_error", "actual_y", "mu", severity_col, "sample_id"]
    if missing := set(required) - set(observations):
        kind_label = "asymmetric" if directional else "bidirectional"
        raise ValueError(f"Missing {kind_label} calibration columns: {sorted(missing)}")
    numeric_cols = required[:-1]
    if not np.isfinite(observations[numeric_cols].to_numpy(dtype=float)).all():
        raise ValueError("Calibration observations must be finite")
    nonneg_cols = ["sigma_raw", "absolute_error", "r_y_dir"] if directional else [
        "sigma_raw", "absolute_error",
    ]
    if (observations[nonneg_cols] < 0).any().any():
        raise ValueError("Calibration uncertainty, errors and severity must be nonnegative")
    if (observations.sample_id.isna().any()
            or observations.sample_id.astype(str).str.strip().eq("").any()):
        raise ValueError("Calibration sample IDs must be present")
    if observations.groupby("sample_id").actual_y.nunique().gt(1).any():
        raise ValueError("Repeated observations for a sample must have the same measured target")
    if not np.isfinite(target_scale) or target_scale <= 0:
        raise ValueError("Target scale must be finite and positive")

    sigma_floor = target_scale * settings.sigma_floor_fraction
    normal_quantile = float(norm.ppf((1 + settings.level) / 2))

    annotated = observations.copy()
    unique_ids = np.sort(annotated.sample_id.unique())
    rng = np.random.default_rng(seed)
    shuffled_ids = rng.permutation(unique_ids)
    split_point = int(np.floor(len(shuffled_ids) * settings.fit_fraction))
    fit_ids = set(shuffled_ids[:split_point])
    cal_ids = set(shuffled_ids[split_point:])

    if len(fit_ids) < max(3, settings.min_fit_samples) or len(cal_ids) < 3:
        raise ValueError("Too few distinct labelled samples to fit asymmetric calibration")

    annotated["calibration_role"] = np.where(
        annotated.sample_id.isin(fit_ids), "fit_split", "cal_split"
    )
    if not skipped.empty:
        skipped["calibration_role"] = "skipped_split"
    fit_obs = annotated.loc[annotated.calibration_role.eq("fit_split")]
    cal_obs = annotated.loc[annotated.calibration_role.eq("cal_split")]

    fit_dedup = fit_obs.groupby("sample_id").agg({
        "actual_y": "first", "mu": "mean", "sigma_raw": "mean", severity_col: "mean",
    }).reset_index()
    cal_dedup = cal_obs.groupby("sample_id").agg({
        "actual_y": "first", "mu": "mean", "sigma_raw": "mean", severity_col: "mean",
    }).reset_index()

    r_fit = fit_dedup[severity_col].to_numpy(dtype=float)
    y_fit = fit_dedup.actual_y.to_numpy(dtype=float)
    mu_fit = fit_dedup.mu.to_numpy(dtype=float)
    sigma_fit = np.maximum(fit_dedup.sigma_raw.to_numpy(dtype=float), sigma_floor)

    best_lambda, best_winkler, slope_meta = _fit_scale_slope(
        r_fit, y_fit, mu_fit, sigma_fit,
        sigma_floor=sigma_floor, settings=settings, seed=seed, directional=directional,
    )
    iso = _fit_isotonic_bias(r_fit, y_fit - mu_fit, directional=directional)

    r_cal = cal_dedup[severity_col].to_numpy(dtype=float)
    y_cal = cal_dedup.actual_y.to_numpy(dtype=float)
    mu_cal = cal_dedup.mu.to_numpy(dtype=float)
    sigma_cal = np.maximum(cal_dedup.sigma_raw.to_numpy(dtype=float), sigma_floor)

    bias_cal = _predict_isotonic_bias(iso, r_cal, directional=directional)
    mu_corr_cal = mu_cal + bias_cal
    r_cal_mag = np.maximum(r_cal, 0.0) if directional else np.abs(r_cal)
    scale_cal = sigma_cal * (1.0 + best_lambda * r_cal_mag)

    scores_lo = np.maximum(0.0, (mu_corr_cal - y_cal) / np.maximum(scale_cal, 1e-12))
    scores_hi = np.maximum(0.0, (y_cal - mu_corr_cal) / np.maximum(scale_cal, 1e-12))

    alpha = 1.0 - settings.level
    level_side = 1.0 - (alpha / 2.0)
    finite_sample_quantile = (
        int(np.ceil((len(scores_lo) + 1) * level_side - 1e-12)) <= len(scores_lo)
    )
    if finite_sample_quantile:
        q_lo = conformal_quantile(scores_lo, level_side)
        q_hi = conformal_quantile(scores_hi, level_side)
    else:
        q_lo, q_hi = float(np.max(scores_lo)), float(np.max(scores_hi))

    metadata = {
        "lambda_y": best_lambda,
        "q_lo": q_lo,
        "q_hi": q_hi,
        "normal_quantile": normal_quantile,
        "n_fit_ids": len(fit_ids),
        "n_cal_ids": len(cal_ids),
        "sigma_floor": sigma_floor,
        "fit_winkler_score": best_winkler,
        "bias_mode": "isotonic_directional" if directional else "isotonic_signed",
        **slope_meta,
        "bias_knots": json.dumps({
            "x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist(),
        }),
        "deduplication_rule": "sample_mean_before_bias_scale_and_quantiles",
        "finite_sample_quantile": finite_sample_quantile,
        "quantile_rule": ("sample_mean_finite_sample_one_sided_order_statistic"
                          if finite_sample_quantile else "empirical_max_small_calibration_sample"),
        "coverage_guarantee": "none_under_adaptive_OOD_and_overlapping_internal_training",
        **_split_audit(observations, skipped),
    }
    cls = AsymmetricCalibration if directional else BidirectionalCalibration
    calibrator = cls(iso, best_lambda, q_lo, q_hi, normal_quantile, sigma_floor, metadata)
    return calibrator, pd.concat([annotated, skipped], ignore_index=True, sort=False)


def fit_asymmetric_calibration(
    observations: pd.DataFrame,
    settings: CalibrationSettings,
    *,
    target_scale: float,
    seed: int,
) -> tuple[AsymmetricCalibration, pd.DataFrame]:
    """Fit directional bias/scale on fit IDs and one-sided quantiles on separate calibration IDs."""
    calibrator, frame = _fit_severity_calibrator(
        observations, settings, target_scale=target_scale, seed=seed, directional=True,
    )
    assert isinstance(calibrator, AsymmetricCalibration)
    return calibrator, frame


def fit_bidirectional_calibration(
    observations: pd.DataFrame,
    settings: CalibrationSettings,
    *,
    target_scale: float,
    seed: int,
) -> tuple[BidirectionalCalibration, pd.DataFrame]:
    """Fit bidirectional signed bias/scale on fit IDs and quantiles on separate calibration IDs."""
    calibrator, frame = _fit_severity_calibrator(
        observations, settings, target_scale=target_scale, seed=seed, directional=False,
    )
    assert isinstance(calibrator, BidirectionalCalibration)
    return calibrator, frame


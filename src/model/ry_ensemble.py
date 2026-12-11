"""Set-level Ry-calibrated regression ensemble across random-to-OOD shift degrees."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.stats import norm, spearmanr, wasserstein_distance
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .base import Prediction, RegressionModel
from .pipeline import create_model

_DEFAULT_CREATE_MODEL = create_model

WEIGHTING_MODES = ("equal", "ry_only")
PARTITION_MODES = ("none", "quantile_gradient")
BIAS_CORRECTION_MODES = ("none", "isotonic_signed", "isotonic_directional")
BIAS_SCOPES = ("ensemble", "member")
DEFAULT_TEMPERATURE_GRID = (0.5, 1.0, 2.0, 4.0, 6.0, 8.0)
DEFAULT_LAMBDA_GRID = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0)


@dataclass(frozen=True)
class _BiasCalibrator:
    """Isotonic Set-Ry bias and optional severity-scaled conformal spread calibrator."""

    bias_model: IsotonicRegression
    mode: str
    lambda_y: float
    q_lo: float
    q_hi: float
    normal_quantile: float
    sigma_floor: float
    metadata: dict[str, Any]

    def predict_bias(self, r_y: np.ndarray) -> np.ndarray:
        raw = np.asarray(self.bias_model.predict(np.asarray(r_y, dtype=float)), dtype=float)
        if self.mode == "isotonic_directional":
            return np.maximum(raw, 0.0)
        return raw

    def calibrated_std(self, sigma: np.ndarray, r_y: np.ndarray) -> np.ndarray:
        sigma_arr = np.maximum(np.asarray(sigma, dtype=float), self.sigma_floor)
        scale = sigma_arr * (1.0 + self.lambda_y * np.abs(np.asarray(r_y, dtype=float)))
        return np.maximum(self.q_hi, 1e-6) * scale / self.normal_quantile


class RyWeightedEnsembleRegressor(RegressionModel):
    """Blend models or target-regime subset experts via quantitative ``Ry``-error laws."""

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        super().__init__(name, parameters, seed)
        if "confidence_replicates" in parameters:
            raise ValueError(
                "confidence_replicates has been removed; "
                "RyWeightedEnsembleRegressor calibrates directly via Ry-error curves"
            )
        self.member_specs = _member_specs(parameters)
        self.partition_mode = str(parameters.get("partition_mode", "none"))
        if self.partition_mode not in PARTITION_MODES:
            raise ValueError(f"partition_mode must be one of {PARTITION_MODES}")
        self.subset_fraction = _positive_fraction(parameters, "subset_fraction", 0.10)
        self.include_random_partition = bool(parameters.get("include_random_partition", True))
        self.min_subset_samples = _positive_int(parameters, "min_subset_samples", 4)
        if self.min_subset_samples < 2:
            raise ValueError("min_subset_samples must be at least two")
        self.expert_specs = _build_expert_specs(
            self.member_specs,
            partition_mode=self.partition_mode,
            subset_fraction=self.subset_fraction,
            include_random_partition=self.include_random_partition,
        )

        self.validation_fraction = _positive_fraction(parameters, "validation_fraction", 0.2)
        self.train_fractions = _fractions(parameters.get("train_fractions", [1.0]))
        self.ood_tail_fractions = _tail_fractions(
            parameters.get("ood_tail_fractions", [0.2, 0.4, 0.6, 0.8, 1.0])
        )
        self.repeats = _positive_int(parameters, "repeats", 2)
        self.ry_bin_edges = _bin_edges(parameters.get("ry_bin_edges", [0.0, 1.0, 2.0, 4.0, 8.0]))
        self.weight_floor = _positive_float(parameters, "weight_floor", 1e-8)
        self.weight_cap = _positive_float(parameters, "weight_cap", 10.0)
        raw_temp = parameters.get("temperature")
        self.configured_temperature = (
            None if raw_temp is None else _positive_float(parameters, "temperature", 2.0)
        )
        self.temperature = 2.0 if self.configured_temperature is None else self.configured_temperature
        self.bias_correction = str(parameters.get("bias_correction", "none"))
        if self.bias_correction not in BIAS_CORRECTION_MODES:
            raise ValueError(f"bias_correction must be one of {BIAS_CORRECTION_MODES}")
        self.bias_scope = str(parameters.get("bias_scope", "ensemble"))
        if self.bias_scope not in BIAS_SCOPES:
            raise ValueError(f"bias_scope must be one of {BIAS_SCOPES}")
        self.calibrate_uncertainty = bool(parameters.get("calibrate_uncertainty", False))
        raw_bias_fit_fraction = parameters.get("bias_fit_fraction")
        if raw_bias_fit_fraction is None:
            self.bias_fit_fraction = 0.5 if self.calibrate_uncertainty else 1.0
        else:
            self.bias_fit_fraction = float(raw_bias_fit_fraction)
        if not np.isfinite(self.bias_fit_fraction) or not 0 < self.bias_fit_fraction <= 1.0:
            raise ValueError("bias_fit_fraction must be finite and within (0, 1]")
        if self.calibrate_uncertainty and self.bias_fit_fraction >= 1.0:
            raise ValueError(
                "bias_fit_fraction must be below one when calibrate_uncertainty is enabled"
            )
        self.calibration_level = _positive_fraction(parameters, "calibration_level", 0.90)
        self.sigma_floor_fraction = _positive_float(parameters, "sigma_floor_fraction", 1e-6)
        self.tuning_folds = _positive_int(parameters, "tuning_folds", 3)
        if self.calibrate_uncertainty and self.tuning_folds < 2:
            raise ValueError("tuning_folds must be at least two when calibrate_uncertainty is enabled")
        self.lambda_grid = _nonnegative_grid(parameters.get("lambda_grid", DEFAULT_LAMBDA_GRID))
        self.n_jobs = _positive_int(parameters, "n_jobs", 1)

        self.members: list[RegressionModel] = []
        self.calibration_rows: list[dict[str, Any]] = []
        self.environment_rows: list[dict[str, Any]] = []
        self.ry_error_curves: list[dict[str, Any]] = []
        self.bias_calibrators: dict[str, _BiasCalibrator] = {}
        self.last_batch_weights = np.empty(0, dtype=float)
        self.last_estimated_ry: float = 1.0
        self.last_predicted_nrmse = np.empty(0, dtype=float)
        self.last_bias_correction = np.empty(0, dtype=float)
        self.target_mean = 0.0
        self.target_scale = 0.0
        self.target_median = 0.0
        self.target_d_y = 1.0
        self.train_targets = np.empty(0, dtype=float)
        self.random_wy_reference = 1.0
        self.point_distance_reference = 1.0
        self.min_calibration_ry = 0.5

    def fit(
        self,
        x: pd.DataFrame,
        y: np.ndarray,
        *,
        sample_ids: list[str],
    ) -> RyWeightedEnsembleRegressor:
        self._training(x, y, sample_ids)
        targets = np.asarray(y, dtype=float).reshape(-1)
        if len(x) < 10:
            raise ValueError("Ry ensemble calibration needs at least 10 development rows")
        if self.validation_fraction * len(x) < 2:
            raise ValueError("validation_fraction must leave at least two validation rows")
        self.target_mean = float(np.mean(targets))
        self.target_scale = float(np.std(targets, ddof=1))
        if not np.isfinite(self.target_scale) or self.target_scale <= 0:
            raise ValueError("Training target must have positive finite sample standard deviation")
        self.target_median = float(np.median(targets))
        self.target_d_y = _target_dispersion(targets)
        self.train_targets = targets.copy()
        scaled_targets = (targets - self.target_mean) / self.target_scale
        self.point_distance_reference = max(
            float(np.mean(np.abs(scaled_targets - float(np.median(scaled_targets))))),
            1e-6,
        )

        self.calibration_rows, self.environment_rows, self.random_wy_reference = self._calibrate(
            x, targets, sample_ids
        )
        self._fit_ry_error_models()
        self._fit_bias_calibrators()

        ids_array = np.asarray([str(value) for value in sample_ids], dtype=object)
        partition_map = _partition_indices(
            targets,
            partition_mode=self.partition_mode,
            subset_fraction=self.subset_fraction,
            include_random_partition=self.include_random_partition,
            min_subset_samples=self.min_subset_samples,
            seed=_environment_seed(self.seed, 777, 0, 900),
        )
        effective_jobs = 1 if create_model is not _DEFAULT_CREATE_MODEL else self.n_jobs
        if effective_jobs == 1 or len(self.expert_specs) <= 1:
            self.members = [
                self._fit_expert(
                    x,
                    targets,
                    ids_array,
                    expert_index,
                    partition_map[expert["partition_name"]],
                    stage=900,
                )
                for expert_index, expert in enumerate(self.expert_specs)
            ]
        else:
            with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
                self.members = Parallel(n_jobs=min(effective_jobs, len(self.expert_specs)))(
                    delayed(_fit_expert_with_spec)(
                        expert,
                        x,
                        targets,
                        ids_array,
                        expert_index,
                        partition_map[expert["partition_name"]],
                        base_seed=self.seed,
                        stage=900,
                    )
                    for expert_index, expert in enumerate(self.expert_specs)
                )
        self.training_metadata["calibration"] = {
            "schema_version": 6,
            "environment_count": len({row["environment_id"] for row in self.environment_rows}),
            "out_of_fold_rows": len(self.calibration_rows),
            "members": [spec["name"] for spec in self.member_specs],
            "experts": [spec["expert_label"] for spec in self.expert_specs],
            "partition_mode": self.partition_mode,
            "subset_fraction": float(self.subset_fraction),
            "include_random_partition": bool(self.include_random_partition),
            "weighting_modes": list(WEIGHTING_MODES),
            "ry_estimation_scope": "set_level",
            "weight_rule": "normalized exp(-temperature * log(predicted_nrmse(Ry_hat)^2))",
            "temperature": float(self.temperature),
            "random_wy_reference": float(self.random_wy_reference),
            "train_fractions": list(self.train_fractions),
            "ood_tail_fractions": list(self.ood_tail_fractions),
            "repeats": self.repeats,
            "ry_bin_edges": list(self.ry_bin_edges),
            "ry_error_curves": [dict(curve) for curve in self.ry_error_curves],
            "bias_correction": self.bias_correction,
            "bias_scope": self.bias_scope,
            "calibrate_uncertainty": self.calibrate_uncertainty,
            "bias_fit_fraction": float(self.bias_fit_fraction),
            "target_median": float(self.target_median),
            "target_d_y": float(self.target_d_y),
            "bias_calibration": {
                key: dict(calibrator.metadata)
                for key, calibrator in self.bias_calibrators.items()
            },
            "uncertainty_rule": (
                "set_ry_calibrated_asymmetric_scale"
                if self.bias_correction != "none" and self.calibrate_uncertainty
                else "total_variance_within_native_and_between_model_families"
            ),
        }
        return self

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        return self.predict_weighted(x, mode="ry_only")

    def predict_weighted(self, x: pd.DataFrame, *, mode: str = "ry_only") -> Prediction:
        if mode not in WEIGHTING_MODES:
            raise ValueError(f"mode must be one of {WEIGHTING_MODES}")
        member_means, member_variance = self._member_moments(x)
        applied_member_bias = np.zeros_like(member_means)
        if self.bias_correction != "none" and self.bias_scope == "member" and self.bias_calibrators:
            for idx in range(len(self.members)):
                key = f"member_{idx}"
                if key not in self.bias_calibrators:
                    continue
                calibrator = self.bias_calibrators[key]
                r_member = _compute_target_severity(
                    member_means[idx],
                    median=self.target_median,
                    dispersion=self.target_d_y,
                    mode=self.bias_correction,
                )
                bias_member = calibrator.predict_bias(r_member)
                applied_member_bias[idx] = bias_member
                member_means[idx] = member_means[idx] + bias_member
        if mode == "equal":
            weights_1d = np.full(len(self.members), 1.0 / len(self.members), dtype=float)
            estimated_ry = self.estimate_set_ry(member_means.mean(axis=0))
        else:
            estimated_ry, weights_1d = self._solve_set_ry_and_weights(member_means)
        self.last_estimated_ry = float(estimated_ry)
        self.last_predicted_nrmse = (
            self.predict_member_nrmse(np.asarray([estimated_ry]))[:, 0]
            if self.ry_error_curves
            else np.empty(0, dtype=float)
        )
        weights = np.repeat(weights_1d[:, None], len(x), axis=1)
        self.last_batch_weights = weights
        mean = np.sum(member_means * weights, axis=0)
        variance = np.sum(weights * (member_variance + (member_means - mean) ** 2), axis=0)
        std = np.sqrt(np.maximum(variance, 0.0))
        uncertainty_kind = "mixture_total_variance_not_calibrated"

        if self.bias_correction != "none" and self.bias_calibrators:
            if self.bias_scope == "ensemble":
                if mode == "ry_only" and "ensemble" in self.bias_calibrators:
                    calibrator = self.bias_calibrators["ensemble"]
                    r_y = _compute_target_severity(
                        mean,
                        median=self.target_median,
                        dispersion=self.target_d_y,
                        mode=self.bias_correction,
                    )
                    bias = calibrator.predict_bias(r_y)
                    mean = mean + bias
                    self.last_bias_correction = bias
                    if self.calibrate_uncertainty:
                        std = calibrator.calibrated_std(std, r_y)
                        uncertainty_kind = "set_ry_calibrated_asymmetric_scale"
                else:
                    self.last_bias_correction = np.zeros(len(x), dtype=float)
            else:
                self.last_bias_correction = np.sum(applied_member_bias * weights, axis=0)
        else:
            self.last_bias_correction = np.zeros(len(x), dtype=float)

        return Prediction(mean, std, uncertainty_kind)

    def predict_member_distributions(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        means, variance = self._member_moments(x)
        return means, np.sqrt(np.maximum(variance, 0.0))

    def estimate_set_ry(self, predictions: np.ndarray) -> float:
        """Estimate set-level ``Ry`` of predicted targets relative to training targets."""
        preds = np.asarray(predictions, dtype=float).reshape(-1)
        if len(preds) == 0 or not np.isfinite(preds).all():
            raise ValueError("Predictions must be non-empty and finite to estimate Ry")
        if len(self.train_targets) < 2 or self.target_scale <= 0 or self.random_wy_reference <= 0:
            return 1.0
        if len(preds) == 1:
            train_scaled = (self.train_targets - self.target_mean) / self.target_scale
            pred_scaled = float((preds[0] - self.target_mean) / self.target_scale)
            dist = abs(pred_scaled - float(np.median(train_scaled)))
            return float(max(dist / self.point_distance_reference, 1e-3))
        wy = _y_space_distance(self.train_targets, preds)
        return float(max(wy / self.random_wy_reference, 1e-3))

    def predict_member_nrmse(self, ry_values: np.ndarray) -> np.ndarray:
        """Evaluate fitted quantitative ``NRMSE_m(Ry)`` power-law curves."""
        if not self.ry_error_curves:
            raise RuntimeError("Ry error curves must be fitted before predicting member NRMSE")
        ry = np.maximum(np.asarray(ry_values, dtype=float).reshape(-1), self.min_calibration_ry)
        log_ry = np.log(ry)
        curves = [
            np.exp(curve["alpha"] + curve["gamma"] * log_ry)
            for curve in self.ry_error_curves
        ]
        return np.vstack(curves)

    def weights_for_ry(self, ry_values: np.ndarray, *, mode: str = "ry_only") -> np.ndarray:
        """Return normalized ensemble weights ``(n_experts, len(ry_values))`` across ``Ry``."""
        if mode not in WEIGHTING_MODES:
            raise ValueError(f"mode must be one of {WEIGHTING_MODES}")
        ry = np.asarray(ry_values, dtype=float).reshape(-1)
        if len(ry) == 0 or not np.isfinite(ry).all() or (ry <= 0).any():
            raise ValueError("ry_values must be non-empty, finite, and positive")
        n_experts = len(self.expert_specs)
        if mode == "equal":
            return np.full((n_experts, len(ry)), 1.0 / n_experts, dtype=float)
        nrmse = self.predict_member_nrmse(ry)
        return _softmax_inverse_risk(nrmse, self.temperature, self.weight_floor)

    def ry_error_profile(self) -> pd.DataFrame:
        """Return quantitative per-expert ``Ry``-error scaling parameters and diagnostics."""
        if not self.ry_error_curves:
            raise RuntimeError("Model must be calibrated before exporting ry_error_profile")
        return pd.DataFrame(self.ry_error_curves)

    def ry_bin_summary(self) -> pd.DataFrame:
        """Aggregate observed vs fitted expert error and ensemble weights across ``Ry`` bins."""
        if not self.environment_rows or not self.ry_error_curves:
            raise RuntimeError("Model must be calibrated before exporting ry_bin_summary")
        frame = pd.DataFrame(self.environment_rows).copy()
        edges = [*self.ry_bin_edges, np.inf]
        labels = [
            f"[{edges[i]:g}, {edges[i + 1]:g})" if np.isfinite(edges[i + 1]) else f"[{edges[i]:g}, inf)"
            for i in range(len(edges) - 1)
        ]
        frame["ry_bin"] = pd.cut(frame["Ry"], bins=edges, labels=labels, right=False)
        grouped = (
            frame.groupby(["member_id", "member_name", "ry_bin"], observed=True, sort=False)
            .agg(
                environment_count=("environment_id", "nunique"),
                ry_mean=("Ry", "mean"),
                observed_nrmse_mean=("nrmse", "mean"),
                observed_nrmse_std=("nrmse", "std"),
                observed_nmae_mean=("nmae", "mean"),
            )
            .reset_index()
        )
        if grouped.empty:
            return grouped
        ry_means = grouped["ry_mean"].to_numpy(dtype=float)
        predicted_nrmse = self.predict_member_nrmse(ry_means)
        weights = self.weights_for_ry(ry_means, mode="ry_only")
        member_indices = grouped["member_id"].str.removeprefix("member_").astype(int).to_numpy()
        col_indices = np.arange(len(grouped))
        grouped["predicted_nrmse"] = predicted_nrmse[member_indices, col_indices]
        grouped["ensemble_weight"] = weights[member_indices, col_indices]
        return grouped

    def _solve_set_ry_and_weights(self, member_means: np.ndarray) -> tuple[float, np.ndarray]:
        if len(member_means) == 1:
            ry_hat = self.estimate_set_ry(member_means[0])
            return ry_hat, np.asarray([1.0], dtype=float)
        weights = np.full(len(member_means), 1.0 / len(member_means), dtype=float)
        ry_hat = 1.0
        for _ in range(3):
            proxy = weights @ member_means
            ry_hat = self.estimate_set_ry(proxy)
            weights = self.weights_for_ry(np.asarray([ry_hat]), mode="ry_only")[:, 0]
        return float(ry_hat), weights

    def _member_moments(self, x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        self._inputs(x)
        if not self.members:
            raise RuntimeError("Model must be fitted before prediction")
        means: list[np.ndarray] = []
        variance: list[np.ndarray] = []
        for entry in self.members:
            member = entry[0] if isinstance(entry, (list, tuple)) else entry
            distribution = member.predict_distribution(x)
            means.append(np.asarray(distribution.mean, dtype=float))
            native_var = (
                np.zeros(len(x), dtype=float)
                if distribution.std is None
                else np.asarray(distribution.std, dtype=float) ** 2
            )
            variance.append(native_var)
        return np.vstack(means), np.vstack(variance)

    def _fit_ry_error_models(self) -> None:
        env_frame = self._build_environment_frame()
        ry_values = np.asarray(env_frame["Ry"], dtype=float)
        self.min_calibration_ry = float(max(min(np.min(ry_values), 0.5), 1e-3))

        curves: list[dict[str, Any]] = []
        for expert_index, spec in enumerate(self.expert_specs):
            member_id = f"member_{expert_index}"
            sub = env_frame.loc[env_frame["member_id"].eq(member_id)]
            if sub.empty:
                raise ValueError(f"Calibration produced no rows for {member_id}")
            ry = np.maximum(sub["Ry"].to_numpy(dtype=float), 1e-6)
            nrmse = np.maximum(sub["nrmse"].to_numpy(dtype=float), 1e-8)
            log_ry = np.log(ry)
            log_err = np.log(nrmse)
            alpha, gamma, log_r2 = _fit_monotone_power_law(log_ry, log_err)

            if len(ry) >= 3 and np.std(ry) > 0 and np.std(nrmse) > 0:
                corr = float(spearmanr(ry, nrmse).statistic)
                spearman_val = corr if np.isfinite(corr) else 0.0
            else:
                spearman_val = 0.0

            is_random = sub["split_family"].eq("random")
            nrmse_random = float(sub.loc[is_random, "nrmse"].mean()) if is_random.any() else float(
                np.exp(alpha)
            )
            nrmse_ood = float(sub.loc[~is_random, "nrmse"].mean()) if (~is_random).any() else float(
                nrmse.mean()
            )
            curves.append(
                {
                    "member_id": member_id,
                    "member_name": spec["expert_label"],
                    "base_member_name": spec["name"],
                    "partition_name": spec["partition_name"],
                    "alpha": float(alpha),
                    "baseline_nrmse": float(np.exp(alpha)),
                    "ry_exponent": float(gamma),
                    "gamma": float(gamma),
                    "log_r2": float(log_r2),
                    "spearman_ry_nrmse": float(spearman_val),
                    "nrmse_random_mean": nrmse_random,
                    "nrmse_ood_mean": nrmse_ood,
                    "ood_degradation_ratio": float(nrmse_ood / max(nrmse_random, 1e-8)),
                }
            )
        self.ry_error_curves = curves
        self.temperature = (
            self._tune_temperature(env_frame)
            if self.configured_temperature is None
            else float(self.configured_temperature)
        )
        for curve in self.ry_error_curves:
            curve["temperature"] = float(self.temperature)

    def _build_environment_frame(self) -> pd.DataFrame:
        if self.environment_rows:
            return pd.DataFrame(self.environment_rows)
        if not self.calibration_rows:
            raise RuntimeError("No calibration observations available to fit Ry error curves")
        raw = pd.DataFrame(self.calibration_rows).copy()
        if "environment_id" not in raw:
            raw["environment_id"] = [f"env_{i}" for i in range(len(raw))]
        if "split_family" not in raw:
            raw["split_family"] = np.where(raw["Ry"] <= 1.25, "random", "ood")
        scale = self.target_scale if self.target_scale > 0 else 1.0
        grouped = (
            raw.groupby(["member_id", "environment_id", "split_family"], sort=False)
            .agg(
                Ry=("Ry", "mean"),
                mse=("squared_error", "mean"),
                mae=(
                    ("absolute_error", "mean")
                    if "absolute_error" in raw
                    else ("squared_error", lambda s: float(np.mean(np.sqrt(s))))
                ),
            )
            .reset_index()
        )
        grouped["rmse"] = np.sqrt(grouped["mse"])
        grouped["nrmse"] = grouped["rmse"] / scale
        grouped["nmae"] = grouped["mae"] / scale
        return grouped

    def _calibration_member_matrices(
        self, env_frame: pd.DataFrame
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ] | None:
        if not self.calibration_rows:
            return None
        sample_df = pd.DataFrame(self.calibration_rows)
        if "prediction" not in sample_df or "target" not in sample_df:
            return None
        pivoted_pred = sample_df.pivot(
            index=["environment_id", "sample_id"], columns="member_id", values="prediction"
        )
        member_cols = [f"member_{i}" for i in range(len(self.expert_specs))]
        if not set(member_cols).issubset(pivoted_pred.columns):
            return None
        pred_matrix = pivoted_pred[member_cols].to_numpy(dtype=float)
        if "prediction_std" in sample_df:
            pivoted_std = sample_df.pivot(
                index=["environment_id", "sample_id"],
                columns="member_id",
                values="prediction_std",
            )
            std_matrix = pivoted_std[member_cols].loc[pivoted_pred.index].to_numpy(dtype=float)
        else:
            std_matrix = np.zeros_like(pred_matrix)
        target_vec = (
            sample_df.groupby(["environment_id", "sample_id"], sort=False)["target"]
            .first()
            .loc[pivoted_pred.index]
            .to_numpy(dtype=float)
        )
        env_ids = pivoted_pred.index.get_level_values("environment_id")
        sample_ids = pivoted_pred.index.get_level_values("sample_id").astype(str).to_numpy()
        env_meta = env_frame.groupby("environment_id", sort=False).first()
        row_ry = env_meta.loc[env_ids, "Ry"].to_numpy(dtype=float)
        row_medians = (
            env_meta.loc[env_ids, "train_median"].to_numpy(dtype=float)
            if "train_median" in env_meta
            else np.full(len(pred_matrix), self.target_median, dtype=float)
        )
        row_d_y = (
            env_meta.loc[env_ids, "train_d_y"].to_numpy(dtype=float)
            if "train_d_y" in env_meta
            else np.full(len(pred_matrix), self.target_d_y, dtype=float)
        )
        return sample_ids, pred_matrix, std_matrix, target_vec, row_ry, row_medians, row_d_y

    def _tune_temperature(self, env_frame: pd.DataFrame) -> float:
        if len(self.expert_specs) <= 1 or not self.calibration_rows:
            return 1.0
        matrices = self._calibration_member_matrices(env_frame)
        if matrices is None:
            return 2.0
        _, pred_matrix, _, target_vec, row_ry, _, _ = matrices
        nrmse_grid = self.predict_member_nrmse(row_ry)

        best_tau = DEFAULT_TEMPERATURE_GRID[0]
        best_mse = float("inf")
        for tau in DEFAULT_TEMPERATURE_GRID:
            weights = _softmax_inverse_risk(nrmse_grid, tau, self.weight_floor).T
            ens_pred = np.sum(pred_matrix * weights, axis=1)
            mse = float(np.mean((target_vec - ens_pred) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_tau = float(tau)
        return best_tau

    def _fit_bias_calibrators(self) -> None:
        if self.bias_correction == "none":
            self.bias_calibrators = {}
            return
        env_frame = self._build_environment_frame()
        matrices = self._calibration_member_matrices(env_frame)
        if matrices is None:
            raise RuntimeError("Calibration predictions are unavailable to fit bias calibrator")
        sample_ids, pred_matrix, std_matrix, target_vec, row_ry, row_medians, row_d_y = matrices
        calibrators: dict[str, _BiasCalibrator] = {}
        if self.bias_scope == "ensemble":
            weights = self.weights_for_ry(row_ry, mode="ry_only").T
            mu = np.sum(pred_matrix * weights, axis=1)
            variance = np.sum(weights * (std_matrix**2 + (pred_matrix - mu[:, None]) ** 2), axis=1)
            sigma_raw = np.sqrt(np.maximum(variance, 0.0))
            r_y = _compute_target_severity(
                mu, median=row_medians, dispersion=row_d_y, mode=self.bias_correction
            )
            calibrators["ensemble"] = self._fit_single_bias_calibrator(
                sample_ids=sample_ids,
                actual_y=target_vec,
                mu=mu,
                sigma_raw=sigma_raw,
                r_y=r_y,
                seed=_environment_seed(self.seed, 881, 0, 11),
            )
        else:
            for expert_index in range(len(self.expert_specs)):
                mu_member = pred_matrix[:, expert_index]
                sigma_member = std_matrix[:, expert_index]
                r_member = _compute_target_severity(
                    mu_member,
                    median=row_medians,
                    dispersion=row_d_y,
                    mode=self.bias_correction,
                )
                calibrators[f"member_{expert_index}"] = self._fit_single_bias_calibrator(
                    sample_ids=sample_ids,
                    actual_y=target_vec,
                    mu=mu_member,
                    sigma_raw=sigma_member,
                    r_y=r_member,
                    seed=_environment_seed(self.seed, 881, expert_index, 11),
                )
        self.bias_calibrators = calibrators

    def _fit_single_bias_calibrator(
        self,
        *,
        sample_ids: np.ndarray,
        actual_y: np.ndarray,
        mu: np.ndarray,
        sigma_raw: np.ndarray,
        r_y: np.ndarray,
        seed: int,
    ) -> _BiasCalibrator:
        frame = pd.DataFrame(
            {
                "sample_id": sample_ids,
                "actual_y": actual_y,
                "mu": mu,
                "sigma_raw": sigma_raw,
                "r_y": r_y,
            }
        )
        unique_ids = np.sort(frame["sample_id"].unique())
        if len(unique_ids) < 2:
            raise ValueError("Too few distinct calibration samples to fit bias calibrator")
        shuffled_ids = np.random.default_rng(seed).permutation(unique_ids)
        if self.bias_fit_fraction < 1.0:
            split_point = int(np.floor(len(shuffled_ids) * self.bias_fit_fraction))
            split_point = min(max(split_point, 2), len(shuffled_ids))
            fit_ids = set(shuffled_ids[:split_point])
            cal_ids = set(shuffled_ids[split_point:])
        else:
            fit_ids = set(unique_ids)
            cal_ids = set()
        if self.calibrate_uncertainty and (len(fit_ids) < 3 or len(cal_ids) < 2):
            raise ValueError(
                "Too few distinct calibration samples for Set-Ry bias and spread calibration"
            )

        base_scale = self.target_d_y if self.target_d_y > 0 else max(self.target_scale, 1.0)
        sigma_floor = max(base_scale * self.sigma_floor_fraction, 1e-12)
        r_fit, y_fit, mu_fit, sigma_fit = _dedup_bias_split(frame, fit_ids, sigma_floor)
        normal_quantile = float(norm.ppf((1.0 + self.calibration_level) / 2.0))

        best_lambda = 0.0
        cv_scores: dict[float, float] = {}
        if self.calibrate_uncertainty:
            alpha = 1.0 - self.calibration_level
            folds = min(self.tuning_folds, len(r_fit))
            split_scores: dict[float, list[float]] = {float(lam): [] for lam in self.lambda_grid}
            for train, held in KFold(folds, shuffle=True, random_state=seed).split(r_fit):
                fold_bias = _fit_isotonic_bias(
                    r_fit[train], y_fit[train] - mu_fit[train], self.bias_correction
                )
                corrected_train = mu_fit[train] + _predict_isotonic_bias(
                    fold_bias, r_fit[train], self.bias_correction
                )
                corrected_held = mu_fit[held] + _predict_isotonic_bias(
                    fold_bias, r_fit[held], self.bias_correction
                )
                for lam, collected in split_scores.items():
                    train_scale = sigma_fit[train] * (1.0 + lam * np.abs(r_fit[train]))
                    held_scale = sigma_fit[held] * (1.0 + lam * np.abs(r_fit[held]))
                    q_lo_try = float(
                        np.quantile(
                            np.maximum(corrected_train - y_fit[train], 0.0) / train_scale,
                            1.0 - alpha / 2.0,
                            method="higher",
                        )
                    )
                    q_hi_try = float(
                        np.quantile(
                            np.maximum(y_fit[train] - corrected_train, 0.0) / train_scale,
                            1.0 - alpha / 2.0,
                            method="higher",
                        )
                    )
                    low = corrected_held - q_lo_try * held_scale
                    high = corrected_held + q_hi_try * held_scale
                    winkler = (
                        (high - low)
                        + (2.0 / alpha) * np.maximum(low - y_fit[held], 0.0)
                        + (2.0 / alpha) * np.maximum(y_fit[held] - high, 0.0)
                    )
                    collected.extend(winkler.tolist())
            cv_scores = {lam: float(np.mean(vals)) for lam, vals in split_scores.items()}
            best_lambda = min(cv_scores, key=lambda lam: (cv_scores[lam], lam))

        iso = _fit_isotonic_bias(r_fit, y_fit - mu_fit, self.bias_correction)

        if self.calibrate_uncertainty:
            r_cal, y_cal, mu_cal, sigma_cal = _dedup_bias_split(frame, cal_ids, sigma_floor)
            mu_corr_cal = mu_cal + _predict_isotonic_bias(iso, r_cal, self.bias_correction)
            scale_cal = sigma_cal * (1.0 + best_lambda * np.abs(r_cal))
            scores_lo = np.maximum(0.0, (mu_corr_cal - y_cal) / np.maximum(scale_cal, 1e-12))
            scores_hi = np.maximum(0.0, (y_cal - mu_corr_cal) / np.maximum(scale_cal, 1e-12))
            level_side = 1.0 - ((1.0 - self.calibration_level) / 2.0)
            q_lo = _finite_or_max_quantile(scores_lo, level_side)
            q_hi = _finite_or_max_quantile(scores_hi, level_side)
        else:
            q_lo = normal_quantile
            q_hi = normal_quantile

        metadata = {
            "mode": self.bias_correction,
            "n_fit_ids": len(fit_ids),
            "n_cal_ids": len(cal_ids),
            "lambda_y": float(best_lambda),
            "q_lo": float(q_lo),
            "q_hi": float(q_hi),
            "normal_quantile": float(normal_quantile),
            "sigma_floor": float(sigma_floor),
            "bias_knots": json.dumps(
                {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()}
            ),
            "lambda_cv_scores": json.dumps(cv_scores, sort_keys=True) if cv_scores else "{}",
            "deduplication_rule": "sample_mean_before_bias_scale_and_quantiles",
        }
        return _BiasCalibrator(
            bias_model=iso,
            mode=self.bias_correction,
            lambda_y=float(best_lambda),
            q_lo=float(q_lo),
            q_hi=float(q_hi),
            normal_quantile=float(normal_quantile),
            sigma_floor=float(sigma_floor),
            metadata=metadata,
        )

    def _calibrate(
        self,
        x: pd.DataFrame,
        y: np.ndarray,
        sample_ids: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
        sample_rows: list[dict[str, Any]] = []
        env_rows: list[dict[str, Any]] = []
        validation_size = max(2, round(len(x) * self.validation_fraction))
        if validation_size >= len(x):
            raise ValueError("validation_fraction must leave training rows")
        ids = np.asarray([str(value) for value in sample_ids], dtype=object)
        max_fraction_ref = 1.0

        effective_jobs = 1 if create_model is not _DEFAULT_CREATE_MODEL else self.n_jobs
        for fraction_index, train_fraction in enumerate(self.train_fractions):
            env_specs: list[tuple[np.ndarray, str, float | None, int]] = []
            for repeat_id in range(self.repeats):
                random_validation = _random_validation_indices(
                    len(x), validation_size, _environment_seed(self.seed, fraction_index, repeat_id, 0)
                )
                env_specs.append((random_validation, "random", None, repeat_id))
                for direction_index, direction in enumerate(("low", "high")):
                    for tail_index, tail_fraction in enumerate(self.ood_tail_fractions):
                        validation = _ood_validation_indices(
                            y,
                            validation_size,
                            tail_fraction,
                            direction,
                            _environment_seed(
                                self.seed, fraction_index, repeat_id,
                                1 + direction_index * len(self.ood_tail_fractions) + tail_index,
                            ),
                        )
                        env_specs.append((validation, f"ood_{direction}", tail_fraction, repeat_id))

            if effective_jobs == 1 or len(env_specs) <= 1:
                environments = [
                    self._fit_environment(
                        x, y, ids, validation, train_fraction, fraction_index, rep_id,
                        split_family, tail_fraction,
                    )
                    for validation, split_family, tail_fraction, rep_id in env_specs
                ]
            else:
                with threadpool_limits(limits=1), parallel_config(backend="loky", inner_max_num_threads=1):
                    environments = Parallel(n_jobs=min(effective_jobs, len(env_specs)))(
                        delayed(self._fit_environment)(
                            x, y, ids, validation, train_fraction, fraction_index, rep_id,
                            split_family, tail_fraction,
                        )
                        for validation, split_family, tail_fraction, rep_id in env_specs
                    )
            random_distances = [
                env["Wy"]
                for env, (_, split_family, _, _) in zip(environments, env_specs, strict=True)
                if split_family == "random"
            ]
            random_reference = float(np.mean(random_distances))
            if not np.isfinite(random_reference) or random_reference <= 0:
                raise ValueError(
                    f"Random Y-space reference is not positive for train_fraction={train_fraction}"
                )
            max_fraction_ref = random_reference
            for environment in environments:
                ry = float(environment["Wy"] / random_reference)
                for row in environment["sample_rows"]:
                    row["Ry"] = ry
                    sample_rows.append(row)
                for row in environment["env_rows"]:
                    row["Ry"] = ry
                    env_rows.append(row)
        return sample_rows, env_rows, max_fraction_ref

    def _fit_environment(
        self,
        x: pd.DataFrame,
        y: np.ndarray,
        sample_ids: np.ndarray,
        validation_indices: np.ndarray,
        train_fraction: float,
        fraction_index: int,
        repeat_id: int,
        split_family: str,
        tail_fraction: float | None,
    ) -> dict[str, Any]:
        validation_mask = np.zeros(len(x), dtype=bool)
        validation_mask[validation_indices] = True
        remaining = np.flatnonzero(~validation_mask)
        train_size = min(max(2, round(len(remaining) * train_fraction)), len(remaining))
        rng = np.random.default_rng(
            _environment_seed(self.seed, fraction_index, repeat_id, len(split_family) + 10)
        )
        train_indices = rng.permutation(remaining)[:train_size]
        train_frame, validation_frame = x.iloc[train_indices], x.iloc[validation_indices]
        target_train, target_validation = y[train_indices], y[validation_indices]
        train_scale = float(target_train.std(ddof=1))
        train_median = float(np.median(target_train))
        train_d_y = _target_dispersion(target_train)
        wy = _y_space_distance(target_train, target_validation)
        environment_id = (
            f"{split_family}:fraction={train_fraction}:repeat={repeat_id}:tail={tail_fraction}"
        )
        partition_map = _partition_indices(
            target_train,
            partition_mode=self.partition_mode,
            subset_fraction=self.subset_fraction,
            include_random_partition=self.include_random_partition,
            min_subset_samples=self.min_subset_samples,
            seed=_environment_seed(self.seed, fraction_index, repeat_id, len(split_family) + 50),
        )
        sample_rows: list[dict[str, Any]] = []
        env_rows: list[dict[str, Any]] = []
        train_ids = sample_ids[train_indices]
        for expert_index, spec in enumerate(self.expert_specs):
            subset_local = partition_map[spec["partition_name"]]
            member = self._fit_expert(
                train_frame,
                target_train,
                train_ids,
                expert_index,
                subset_local,
                stage=100 + len(env_rows),
            )
            distribution = member.predict_distribution(validation_frame)
            preds = np.asarray(distribution.mean, dtype=float)
            pred_std = (
                np.zeros(len(validation_frame), dtype=float)
                if distribution.std is None
                else np.asarray(distribution.std, dtype=float)
            )
            errors = target_validation - preds
            rmse = float(np.sqrt(np.mean(errors**2)))
            mae = float(np.mean(np.abs(errors)))
            env_rows.append(
                {
                    "member_id": f"member_{expert_index}",
                    "member_name": spec["expert_label"],
                    "base_member_name": spec["name"],
                    "partition_name": spec["partition_name"],
                    "environment_id": environment_id,
                    "split_family": split_family,
                    "train_fraction": float(train_fraction),
                    "repeat_id": int(repeat_id),
                    "tail_fraction": None if tail_fraction is None else float(tail_fraction),
                    "train_n": len(subset_local),
                    "validation_n": len(validation_indices),
                    "train_scale": train_scale,
                    "train_median": train_median,
                    "train_d_y": train_d_y,
                    "Wy": float(wy),
                    "Ry": None,
                    "rmse": rmse,
                    "mae": mae,
                    "nrmse": rmse / train_scale,
                    "nmae": mae / train_scale,
                }
            )
            for local_index, source_index in enumerate(validation_indices):
                err = float(errors[local_index])
                sample_rows.append(
                    {
                        "member_id": f"member_{expert_index}",
                        "member_name": spec["expert_label"],
                        "base_member_name": spec["name"],
                        "partition_name": spec["partition_name"],
                        "environment_id": environment_id,
                        "sample_id": str(sample_ids[source_index]),
                        "split_family": split_family,
                        "train_fraction": float(train_fraction),
                        "repeat_id": int(repeat_id),
                        "tail_fraction": None if tail_fraction is None else float(tail_fraction),
                        "train_n": len(subset_local),
                        "validation_n": len(validation_indices),
                        "Wy": float(wy),
                        "Ry": None,
                        "target": float(target_validation[local_index]),
                        "prediction": float(preds[local_index]),
                        "prediction_std": float(pred_std[local_index]),
                        "squared_error": err**2,
                        "absolute_error": abs(err),
                    }
                )
        return {"Wy": wy, "sample_rows": sample_rows, "env_rows": env_rows}

    def _fit_expert(
        self,
        x: pd.DataFrame,
        y: np.ndarray,
        sample_ids: np.ndarray,
        expert_index: int,
        subset_indices: np.ndarray,
        *,
        stage: int,
    ) -> RegressionModel:
        return _fit_expert_with_spec(
            self.expert_specs[expert_index],
            x,
            y,
            sample_ids,
            expert_index,
            subset_indices,
            base_seed=self.seed,
            stage=stage,
        )


def _fit_expert_with_spec(
    spec: dict[str, Any],
    x: pd.DataFrame,
    y: np.ndarray,
    sample_ids: np.ndarray,
    expert_index: int,
    subset_indices: np.ndarray,
    *,
    base_seed: int,
    stage: int,
) -> RegressionModel:
    seed = _environment_seed(base_seed, expert_index, 0, stage)
    member = create_model(
        {"name": spec["name"], "parameters": spec["parameters"]},
        seed=_member_seed(seed, expert_index),
    )
    member.fit(
        x.iloc[subset_indices].reset_index(drop=True),
        y[subset_indices],
        sample_ids=[str(sample_ids[index]) for index in subset_indices],
    )
    return member


def _build_expert_specs(
    member_specs: tuple[dict[str, Any], ...],
    *,
    partition_mode: str,
    subset_fraction: float,
    include_random_partition: bool,
) -> tuple[dict[str, Any], ...]:
    if partition_mode == "none":
        return tuple(
            {
                "name": spec["name"],
                "parameters": dict(spec["parameters"]),
                "partition_name": "full",
                "expert_label": spec["name"],
            }
            for spec in member_specs
        )
    n_slices = max(2, round(1.0 / subset_fraction))
    partition_names: list[str] = []
    if include_random_partition:
        partition_names.append("random")
    for idx in range(n_slices):
        if idx == 0:
            tag = f"quantile_{idx + 1:02d}_low"
        elif idx == n_slices - 1:
            tag = f"quantile_{idx + 1:02d}_high"
        else:
            tag = f"quantile_{idx + 1:02d}"
        partition_names.append(tag)
    experts: list[dict[str, Any]] = []
    for spec in member_specs:
        for part_name in partition_names:
            experts.append(
                {
                    "name": spec["name"],
                    "parameters": dict(spec["parameters"]),
                    "partition_name": part_name,
                    "expert_label": f"{spec['name']}[{part_name}]",
                }
            )
    return tuple(experts)


def _partition_indices(
    targets: np.ndarray,
    *,
    partition_mode: str,
    subset_fraction: float,
    include_random_partition: bool,
    min_subset_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    size = len(targets)
    if partition_mode == "none":
        return {"full": np.arange(size, dtype=int)}
    n_slices = max(2, round(1.0 / subset_fraction))
    subset_size = min(size, max(min_subset_samples, round(size * subset_fraction)))
    order = np.argsort(targets, kind="stable")
    edges = np.linspace(0, size, n_slices + 1)
    partitions: dict[str, np.ndarray] = {}
    if include_random_partition:
        partitions["random"] = np.random.default_rng(seed).permutation(size)[:subset_size]
    for idx in range(n_slices):
        start = round(float(edges[idx]))
        end = round(float(edges[idx + 1]))
        if end - start < subset_size:
            center = (start + end) // 2
            half_left = subset_size // 2
            start = max(0, center - half_left)
            end = start + subset_size
            if end > size:
                end = size
                start = max(0, size - subset_size)
        if idx == 0:
            tag = f"quantile_{idx + 1:02d}_low"
        elif idx == n_slices - 1:
            tag = f"quantile_{idx + 1:02d}_high"
        else:
            tag = f"quantile_{idx + 1:02d}"
        partitions[tag] = order[start:end]
    return partitions


def _fit_monotone_power_law(log_ry: np.ndarray, log_err: np.ndarray) -> tuple[float, float, float]:
    """Fit ``log(nrmse) = alpha + gamma * log(Ry)`` constrained to ``gamma >= 0``."""
    mean_x = float(np.mean(log_ry))
    mean_y = float(np.mean(log_err))
    dx = log_ry - mean_x
    dy = log_err - mean_y
    var_x = float(np.sum(dx * dx))
    if var_x <= 1e-12:
        return mean_y, 0.0, 0.0
    gamma = float(np.sum(dx * dy) / var_x)
    if gamma < 0.0:
        gamma = 0.0
        alpha = mean_y
    else:
        alpha = mean_y - gamma * mean_x
    pred = alpha + gamma * log_ry
    ss_tot = float(np.sum(dy * dy))
    ss_res = float(np.sum((log_err - pred) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return float(alpha), float(gamma), r2


def _softmax_inverse_risk(
    nrmse: np.ndarray, temperature: float, weight_floor: float
) -> np.ndarray:
    """Compute normalized weights ``w_m proportional to NRMSE_m^(-2 * temperature)``."""
    log_risk = 2.0 * np.log(np.maximum(nrmse, weight_floor))
    logits = -float(temperature) * log_risk
    logits = logits - np.max(logits, axis=0, keepdims=True)
    raw = np.maximum(np.exp(np.clip(logits, -50.0, 50.0)), weight_floor)
    return raw / raw.sum(axis=0, keepdims=True)


def _member_specs(parameters: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    raw = parameters.get("members")
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("Ry ensemble requires a non-empty members list")
    specs: list[dict[str, Any]] = []
    for specification in raw:
        if not isinstance(specification, dict) or set(specification) != {"name", "parameters"}:
            raise ValueError("Each ensemble member requires exactly name and parameters")
        if specification["name"] == "ry_weighted_ensemble":
            raise ValueError("Ry ensemble members cannot contain another Ry ensemble")
        if not isinstance(specification["parameters"], dict):
            raise TypeError("Ensemble member parameters must be a dictionary")
        specs.append(
            {"name": str(specification["name"]), "parameters": dict(specification["parameters"])}
        )
    return tuple(specs)


def _positive_fraction(parameters: dict[str, Any], key: str, default: float) -> float:
    value = _positive_float(parameters, key, default)
    if value >= 1:
        raise ValueError(f"{key} must be below one")
    return value


def _fractions(values: Any) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("train_fractions must be a non-empty list")
    result = tuple(float(value) for value in values)
    if any(not 0 < value <= 1 for value in result):
        raise ValueError("train_fractions must be within (0, 1]")
    return result


def _tail_fractions(values: Any) -> tuple[float, ...]:
    result = _fractions(values)
    if any(value < 0.2 for value in result):
        raise ValueError("ood_tail_fractions must be at least 0.2")
    return result


def _bin_edges(values: Any) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("ry_bin_edges must be a non-empty list")
    result = tuple(float(value) for value in values)
    if result[0] < 0 or any(not np.isfinite(value) for value in result):
        raise ValueError("ry_bin_edges must be finite and non-negative")
    if tuple(sorted(set(result))) != result:
        raise ValueError("ry_bin_edges must be strictly increasing")
    return result


def _positive_int(parameters: dict[str, Any], key: str, default: int) -> int:
    value = int(parameters.get(key, default))
    if value < 1:
        raise ValueError(f"{key} must be positive")
    return value


def _positive_float(parameters: dict[str, Any], key: str, default: float) -> float:
    value = float(parameters.get(key, default))
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be finite and positive")
    return value


def _environment_seed(seed: int, fraction_index: int, repeat_id: int, stage: int) -> int:
    return int(
        np.random.SeedSequence([int(seed), fraction_index, repeat_id, stage]).generate_state(1)[0]
    )


def _member_seed(seed: int, member_index: int) -> int:
    return _environment_seed(seed, 991, member_index, 17)


def _random_validation_indices(size: int, validation_size: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).permutation(size)[:validation_size]


def _ood_validation_indices(
    targets: np.ndarray,
    validation_size: int,
    tail_fraction: float,
    direction: str,
    seed: int,
) -> np.ndarray:
    if direction not in {"low", "high"}:
        raise ValueError(f"Unsupported OOD direction: {direction}")
    order = np.argsort(targets, kind="stable")
    if direction == "high":
        order = order[::-1]
    tail_size = max(validation_size, int(np.ceil(len(targets) * tail_fraction)))
    candidates = order[:tail_size]
    return np.random.default_rng(seed).permutation(candidates)[:validation_size]


def _y_space_distance(train: np.ndarray, validation: np.ndarray) -> float:
    train = np.asarray(train, dtype=float)
    validation = np.asarray(validation, dtype=float)
    scale = float(train.std(ddof=1))
    if len(train) < 2 or not np.isfinite(scale) or scale <= 0:
        raise ValueError("Y-space training target has zero or invalid sample standard deviation")
    train_scaled = (train - float(train.mean())) / scale
    validation_scaled = (validation - float(train.mean())) / scale
    return float(wasserstein_distance(train_scaled, validation_scaled))


def _nonnegative_grid(values: Any) -> tuple[float, ...]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("lambda_grid must be a non-empty list")
    result = tuple(float(value) for value in values)
    if len(set(result)) != len(result) or any(not np.isfinite(value) or value < 0 for value in result):
        raise ValueError("lambda_grid must contain distinct finite nonnegative values")
    return result


def _target_dispersion(targets: np.ndarray) -> float:
    values = np.asarray(targets, dtype=float).reshape(-1)
    if len(values) < 2:
        raise ValueError("Target dispersion requires at least two target values")
    d_y = float(np.median(np.abs(values[:, None] - values).sum(axis=1) / (len(values) - 1)))
    if np.isfinite(d_y) and d_y > 0:
        return d_y
    scale = float(np.std(values, ddof=1))
    if np.isfinite(scale) and scale > 0:
        return scale
    raise ValueError("Target values have zero dispersion")


def _compute_target_severity(
    predictions: np.ndarray,
    *,
    median: float | np.ndarray,
    dispersion: float | np.ndarray,
    mode: str,
) -> np.ndarray:
    raw = (np.asarray(predictions, dtype=float) - np.asarray(median, dtype=float)) / np.asarray(
        dispersion, dtype=float
    )
    if mode == "isotonic_directional":
        return np.maximum(0.0, raw)
    if mode == "isotonic_signed":
        return raw
    raise ValueError(f"Unsupported bias_correction mode: {mode}")


def _dedup_bias_split(
    frame: pd.DataFrame, sample_ids: set[str], sigma_floor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    subset = frame.loc[frame["sample_id"].isin(sample_ids)]
    dedup = (
        subset.groupby("sample_id", sort=True)
        .agg({"actual_y": "first", "mu": "mean", "sigma_raw": "mean", "r_y": "mean"})
        .reset_index()
    )
    return (
        dedup["r_y"].to_numpy(dtype=float),
        dedup["actual_y"].to_numpy(dtype=float),
        dedup["mu"].to_numpy(dtype=float),
        np.maximum(dedup["sigma_raw"].to_numpy(dtype=float), sigma_floor),
    )


def _fit_isotonic_bias(
    r_values: np.ndarray, residuals: np.ndarray, mode: str
) -> IsotonicRegression:
    if mode == "isotonic_directional":
        model = IsotonicRegression(y_min=0.0, increasing=True, out_of_bounds="clip")
        target = np.maximum(residuals, 0.0)
    elif mode == "isotonic_signed":
        model = IsotonicRegression(increasing=True, out_of_bounds="clip")
        target = residuals
    else:
        raise ValueError(f"Unsupported bias_correction mode: {mode}")
    model.fit(r_values, target)
    return model


def _predict_isotonic_bias(
    model: IsotonicRegression, r_values: np.ndarray, mode: str
) -> np.ndarray:
    raw = np.asarray(model.predict(np.asarray(r_values, dtype=float)), dtype=float)
    if mode == "isotonic_directional":
        return np.maximum(raw, 0.0)
    return raw


def _finite_or_max_quantile(scores: np.ndarray, level: float) -> float:
    values = np.asarray(scores, dtype=float)
    order = int(np.ceil((len(values) + 1) * level - 1e-12))
    if order <= len(values):
        return float(np.sort(values)[order - 1])
    return float(np.max(values))

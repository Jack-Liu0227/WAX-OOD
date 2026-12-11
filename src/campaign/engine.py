"""Simulation engine coordinating per-round model retraining, candidate scoring, and label revealing."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from model import fit_model

from .adaptation import GateSettings, compute_adaptive_exploration_weight, fit_gate
from .calibration import (
    CalibrationSettings,
    collect_observations,
    fit_asymmetric_calibration,
    fit_bidirectional_calibration,
    fit_calibration,
    fit_labelled_clusters,
)
from .coverage import build_prototype_coverage, compute_coverage, set_covariate_transport
from .data import CampaignData
from .policies import (
    CALIBRATION_POLICIES,
    POLICY_REGISTRY,
    SCORE_POLICIES,
    SET_POLICIES,
    create_policy,
    expected_improvement,
    select_score_batch,
    select_set_batch,
    select_weighted_batch,
)
from .severity import (
    directional_target_severity,
    random_target_baseline,
    set_target_severity,
    signed_target_severity,
    target_severity,
)
from .weighted_conformal import (
    estimate_pool_density_ratios,
    weighted_conformal_quantiles,
    weighted_split,
)


@dataclass(frozen=True)
class CampaignSettings:
    """Execution hyperparameters and constraints for a simulated design campaign."""

    batch_size: int = 5
    rounds: int = 15
    initial_fraction: float = 0.30
    pool_budget_fraction: float = 0.50
    neighbors: int = 5
    coverage_quantile: float = 0.95
    exploration_fraction: float = 0.25
    kappa: float = 1.0
    max_per_cluster: int = 1
    batch_cluster_limit: int | None = None

    def __post_init__(self) -> None:
        for name in ("batch_size", "rounds", "neighbors", "max_per_cluster"):
            val = getattr(self, name)
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("initial_fraction", "pool_budget_fraction", "coverage_quantile"):
            val = getattr(self, name)
            if not np.isfinite(val) or not 0.0 < val < 1.0:
                raise ValueError(f"{name} must lie strictly between 0 and 1")
        if not np.isfinite(self.exploration_fraction) or not 0.0 <= self.exploration_fraction <= 1.0:
            raise ValueError("exploration_fraction must be in [0, 1]")
        if not np.isfinite(self.kappa) or self.kappa < 0.0:
            raise ValueError("kappa must be finite and non-negative")
        if self.batch_cluster_limit is not None and (
            type(self.batch_cluster_limit) is not int or self.batch_cluster_limit < 1
        ):
            raise ValueError("batch_cluster_limit must be a positive integer or null")


@dataclass
class CampaignResult:
    """Artifact bundle returned by a completed simulated campaign run."""

    selections: pd.DataFrame
    rounds: pd.DataFrame
    candidate_scores: pd.DataFrame
    final_labelled: np.ndarray
    calibration_observations: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration_fit: pd.DataFrame = field(default_factory=pd.DataFrame)
    gate_trajectory: pd.DataFrame = field(default_factory=pd.DataFrame)
    skill_monitor: pd.DataFrame = field(default_factory=pd.DataFrame)


def compute_labelled_hash(ids: np.ndarray) -> str:
    """Compute deterministic cryptographic hash of the current training ID set."""
    payload = json.dumps(ids.tolist(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SetLevelSettings:
    prototype_count: int = 64
    baseline_repeats: int = 5
    baseline_test_fraction: float = 0.2
    rho_max: float = 0.35
    tau_low: float = 1.15
    tau_high: float = 2.50
    fixed_weight: float = 0.25

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 1
               for value in (self.prototype_count, self.baseline_repeats)):
            raise ValueError("Set-level prototype and reference counts must be positive integers")
        if not 0 < self.baseline_test_fraction < 1 or not 0 <= self.fixed_weight <= 1:
            raise ValueError("Invalid set-level reference fraction or fixed exploration weight")
        compute_adaptive_exploration_weight(1.0, self.rho_max, self.tau_low, self.tau_high)


@dataclass(frozen=True)
class UncertaintySettings:
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)
    gate: GateSettings = field(default_factory=GateSettings)
    acquisition: str = "ei"
    weighted_train_fraction: float = 0.75
    set_level: SetLevelSettings = field(default_factory=SetLevelSettings)

    def __post_init__(self) -> None:
        if self.acquisition not in {"ei", "pi", "pessimistic_20"}:
            raise ValueError("acquisition must be ei, pi or pessimistic_20")
        if not 0 < self.weighted_train_fraction < 1:
            raise ValueError("weighted_train_fraction must lie in (0, 1)")

    @classmethod
    def from_dict(cls, configuration: dict[str, Any]) -> UncertaintySettings:
        unknown = set(configuration) - {"calibration", "gate", "acquisition",
                                        "weighted_train_fraction", "set_level"}
        if unknown:
            raise ValueError(f"Unknown settings: {sorted(unknown)}")
        gate_values = dict(configuration.get("gate", {}))
        if "edges" in gate_values:
            gate_values["edges"] = tuple(float(value) for value in gate_values["edges"])
        return cls(CalibrationSettings(**configuration.get("calibration", {})),
                   GateSettings(**gate_values), configuration.get("acquisition", "ei"),
                    configuration.get("weighted_train_fraction", 0.75),
                    SetLevelSettings(**configuration.get("set_level", {})))


def simulate(
    data: CampaignData, initial: np.ndarray, *, case: dict[str, Any], seed: int,
    policy_name: str, model_spec: dict[str, Any], settings: CampaignSettings,
    record_scores: bool = False, model_callback: Callable[..., Any] | None = None,
    uncertainty: UncertaintySettings | None = None,
    design_protocol: bool = False,
    model_features: pd.DataFrame | None = None,
    round_diagnostics: Callable[[np.ndarray, np.ndarray], dict[str, float]] | None = None,
    set_protocol: bool = False,
) -> CampaignResult:
    """Run one acquisition policy with the same fit, score and reveal loop."""
    diagnose_uncertainty = (
        policy_name in CALIBRATION_POLICIES
        or policy_name in {"set_ry_grid", "set_ry", "set_ry_bidir", "set_sa_bo"}
    )
    uncertainty = uncertainty or UncertaintySettings()
    use_set_coordinates = set_protocol or policy_name in SET_POLICIES
    weighted = policy_name == "ei_shift_weighted"
    if weighted and uncertainty.acquisition != "ei":
        raise ValueError("Shift-weighted conformal is an EI-only comparison")
    if design_protocol and (weighted or diagnose_uncertainty or uncertainty.acquisition != "ei"):
        raise ValueError("The design campaign uses raw model uncertainty and standard EI")
    if design_protocol and settings.rounds >= 1000:
        raise ValueError("The seed*1000+round schedule requires fewer than 1000 rounds")
    if settings.batch_cluster_limit is not None and not design_protocol:
        raise ValueError("The common batch diversity limit is a design-protocol setting")
    if (
        policy_name not in POLICY_REGISTRY
        and policy_name not in SCORE_POLICIES
        and policy_name not in SET_POLICIES
        and not weighted
    ):
        raise ValueError(f"Unknown campaign policy: {policy_name}")
    minimum = 2 if design_protocol else settings.neighbors + 1
    if (initial.ndim != 1 or not np.issubdtype(initial.dtype, np.integer)
            or len(np.unique(initial)) != len(initial) or len(initial) < minimum
            or np.any(initial < 0) or np.any(initial >= len(data.ids))):
        raise ValueError("Invalid initial labelled indices")
    labelled = np.sort(initial.copy())
    pool = np.setdiff1d(np.arange(len(data.ids)), labelled)
    budget = min(settings.rounds * settings.batch_size,
                 int(np.floor(settings.pool_budget_fraction * len(pool))))
    if budget < 1:
        raise ValueError("measurement budget is empty")
    prefix = {**case, "seed": seed, "policy": policy_name,
              "model_id": model_spec["name"], "acquisition_rule": uncertainty.acquisition}
    rng = np.random.default_rng(seed)
    selections, rounds, scores, observations, fits, gates, skills = [], [], [], [], [], [], []
    acquired = 0
    below_one = {False: 0, True: 0}
    model_features = data.features if model_features is None else model_features
    if not model_features.index.equals(data.features.index):
        raise ValueError("Model and coverage feature rows must align")

    def model_seed(round_number: int) -> int:
        return seed * 1000 + round_number if design_protocol else seed + round_number

    def round_state(round_number: int, **extra: Any) -> dict[str, Any]:
        top_found = int(data.top[labelled].sum())
        hidden_top = data.top & (data.clusters == case.get("hidden_cluster"))
        hidden_total = int(hidden_top.sum())
        diagnostics = round_diagnostics(labelled, pool) if round_diagnostics else {}
        return {**prefix, "round": round_number, "acquired": acquired,
                "n_labelled": len(labelled), "n_pool": len(pool), "top_found": top_found,
                "top_total": int(data.top.sum()),
                "top_fraction_found": top_found / int(data.top.sum()),
                "best_measured": float(data.targets[labelled].max()),
                "hidden_top_fraction_found": (
                    float(hidden_top[labelled].sum() / hidden_total) if hidden_total else 0.0
                ),
                "best_gap": float(data.targets.max() - data.targets[labelled].max()),
                **({"measurement_cap": budget, "requested_rounds": settings.rounds,
                    "batch_cluster_limit": settings.batch_cluster_limit} if design_protocol else {}),
                **diagnostics, **extra}

    rounds.append(round_state(0))
    for round_number in range(1, settings.rounds + 1):
        if acquired >= budget:
            break
        reference_y = data.targets[labelled].copy()
        train_hash = compute_labelled_hash(data.ids[labelled])
        model_train, calibration_indices = (weighted_split(
            labelled, fraction=uncertainty.weighted_train_fraction, seed=seed + round_number,
        ) if weighted else (labelled, None))
        round_seed = model_seed(round_number)
        round_prefix = {**prefix, "round": round_number, "train_ids_sha256": train_hash,
                        "model_seed": round_seed,
                        "model_train_ids_sha256": compute_labelled_hash(data.ids[model_train]),
                        "n_model_train_before": len(model_train)}
        model = fit_model(model_spec, model_features.iloc[model_train], data.targets[model_train],
                          sample_ids=data.ids[model_train].tolist(), seed=round_seed)
        if model_callback is not None and round_number == 1:
            model_callback("initial", model, model_train.copy(), round_seed)
        predicted = model.predict_distribution(model_features.iloc[pool])
        mu, sigma = predicted.mean, predicted.require_std()
        coverage = compute_coverage(data.features.iloc[labelled], data.features.iloc[pool],
                                    min(settings.neighbors, len(labelled) - 1),
                                    settings.coverage_quantile)
        # SA-BO's candidate target-severity coordinate is not used by the design protocol.
        severity = None if design_protocol else target_severity(mu, reference_y)
        dir_severity = None if design_protocol else directional_target_severity(mu, reference_y)
        sign_severity = None if design_protocol else signed_target_severity(mu, reference_y)
        gate_threshold, gate_status = np.inf, "not_evaluated"
        sigma_severity = sigma_global = np.full_like(sigma, np.nan, dtype=float)
        sigma_weighted = candidate_weights = weighted_quantile = np.full_like(sigma, np.nan)
        normal_quantile = norm.ppf((1 + uncertainty.calibration.level) / 2)
        realized_max = predicted_max = np.nan
        if calibration_indices is not None:
            train_features = data.features.iloc[model_train]
            held_features = data.features.iloc[calibration_indices]
            calibrating = model.predict_distribution(held_features)
            training_targets = data.targets[model_train]
            floor = (target_severity(calibrating.mean, training_targets).denominator
                     * uncertainty.calibration.sigma_floor_fraction)
            residuals = np.abs(data.targets[calibration_indices] - calibrating.mean)
            residual_scores = residuals / np.maximum(calibrating.require_std(), floor)
            calibration_weights, candidate_weights = estimate_pool_density_ratios(
                train_features, held_features, data.features.iloc[pool],
            )
            weighted_quantile = weighted_conformal_quantiles(
                residual_scores, calibration_weights, candidate_weights,
                uncertainty.calibration.level,
            )
            sigma_weighted = weighted_quantile * np.maximum(sigma, floor) / normal_quantile
            observations.append(pd.DataFrame({
                **round_prefix, "split_type": "weighted", "split_id": "proper_train_holdout",
                "calibration_role": "quantile", "sample_id": data.ids[calibration_indices],
                "train_ids": json.dumps(data.ids[model_train].tolist(), ensure_ascii=False),
                "n_internal_train": len(model_train), "mu": calibrating.mean,
                "sigma_raw": calibrating.require_std(), "actual_y": data.targets[calibration_indices],
                "absolute_error": residuals, "weighted_score": residual_scores,
                "density_ratio": calibration_weights,
            }))
            fits.append({**round_prefix, "sigma_floor": floor,
                         "n_quantile_ids": len(calibration_indices),
                         "density_ratio_method": "logistic_labelled_to_uniform_pool",
                         "unbounded_pool_fraction": float(np.isinf(weighted_quantile).mean()),
                         "coverage_guarantee": "none_with_estimated_pool_ratio_and_adaptive_sampling"})
        if diagnose_uncertainty:
            internal = collect_observations(
                data.features.iloc[labelled], reference_y, data.ids[labelled], model_spec,
                uncertainty.calibration, seed=seed + round_number, neighbors=settings.neighbors,
            )
            realized_max, predicted_max = internal.realized_r_y.max(), internal.r_y_hat.max()
            if policy_name in CALIBRATION_POLICIES:
                calibration, annotated = fit_calibration(
                    internal, uncertainty.calibration, target_scale=severity.denominator,
                    seed=seed + round_number,
                )
                gate_threshold, gate_table, gate_status = fit_gate(
                    internal, uncertainty.gate, seed=seed + round_number
                )
                sigma_severity = calibration.calibrated_std(sigma, severity.ratios, coverage.ratios)
                sigma_global = np.maximum(sigma, calibration.sigma_floor) * calibration.global_factor
                observations.append(annotated.assign(**round_prefix))
                gates.append(gate_table.assign(**round_prefix))
                fits.append({**round_prefix, **calibration.metadata, "gate_status": gate_status,
                             "calibration_kind": "legacy_severity",
                             "r_x_star": gate_threshold,
                             "supported_fraction": float((coverage.ratios <= gate_threshold).mean())})
        supported = coverage.ratios <= gate_threshold
        sigma_used = (sigma_weighted if weighted else sigma_severity if "severity" in policy_name else
                      sigma_global if policy_name == "ei_global" else sigma)
        incumbent = float(reference_y.max())

        score_mu = mu
        if policy_name in {"set_ry_grid", "set_ry", "set_sa_bo"}:
            cal_settings = (
                replace(uncertainty.calibration, scale_fit_mode="grid_cv")
                if policy_name == "set_ry_grid"
                else uncertainty.calibration
            )
            asym_cal, asym_annotated = fit_asymmetric_calibration(
                internal, cal_settings, target_scale=severity.denominator,
                seed=round_seed,
            )
            mu_corr, sigma_upper, int_lo, int_hi = asym_cal.predict_interval(
                mu, sigma, dir_severity.ratios,
            )
            score_mu = mu_corr
            score_sigma = sigma_upper
            sigma_used = sigma_upper
            interval_low = int_lo
            interval_high = int_hi
            observations.append(asym_annotated.assign(**round_prefix))
            fits.append({
                **round_prefix, **asym_cal.metadata, "gate_status": "set_level_adaptive",
                "calibration_kind": (
                    "asymmetric_severity_grid"
                    if policy_name == "set_ry_grid"
                    else "asymmetric_severity"
                ),
                "r_x_star": np.inf, "supported_fraction": 1.0,
            })
        elif policy_name == "set_ry_bidir":
            bidir_cal, bidir_annotated = fit_bidirectional_calibration(
                internal, uncertainty.calibration, target_scale=severity.denominator,
                seed=round_seed,
            )
            mu_corr, sigma_upper, int_lo, int_hi = bidir_cal.predict_interval(
                mu, sigma, sign_severity.ratios,
            )
            score_mu = mu_corr
            score_sigma = sigma_upper
            sigma_used = sigma_upper
            interval_low = int_lo
            interval_high = int_hi
            observations.append(bidir_annotated.assign(**round_prefix))
            fits.append({
                **round_prefix, **bidir_cal.metadata, "gate_status": "set_level_adaptive",
                "calibration_kind": "bidirectional_severity",
                "r_x_star": np.inf, "supported_fraction": 1.0,
            })
        elif policy_name in {"set_rx", "set_rx_fixed"}:
            score_mu = mu
            score_sigma = sigma
            sigma_used = sigma
            interval_low = mu - normal_quantile * sigma
            interval_high = mu + normal_quantile * sigma
        else:
            finite = np.isfinite(sigma_used)
            score_sigma = np.where(finite, sigma_used, 0.0)
            interval_low = mu - normal_quantile * sigma_used
            interval_high = mu + normal_quantile * sigma_used

        finite = np.isfinite(sigma_used)
        improvement = score_mu - incumbent
        z_score = np.divide(improvement, score_sigma, out=np.zeros(len(score_mu)), where=score_sigma > 0)
        pi_score = np.where(finite, np.where(score_sigma > 0, ndtr(z_score), improvement > 0), np.nan)
        raw_ei = expected_improvement(mu, sigma, incumbent)
        ei_score = np.where(finite, expected_improvement(score_mu, score_sigma, incumbent), np.nan)
        pessimistic = np.where(finite, score_mu + norm.ppf(0.2) * score_sigma, np.nan)
        if policy_name in {"set_ry_grid", "set_ry", "set_ry_bidir", "set_sa_bo"}:
            pessimistic = score_mu - norm.ppf(0.8) * (score_mu - interval_low) / normal_quantile
        acquisition = {"ei": ei_score, "pi": pi_score, "pessimistic_20": pessimistic}[
            uncertainty.acquisition
        ]

        r_x_pool = float(coverage.ratios.mean())
        r_y_pool = w1_x = w1_y_baseline = w1_x_baseline = np.nan
        surface = None
        if use_set_coordinates:
            set_settings = uncertainty.set_level
            transport = set_covariate_transport(
                data.features.iloc[labelled], data.features.iloc[pool],
                prototype_count=set_settings.prototype_count,
                baseline_repeats=set_settings.baseline_repeats,
                baseline_test_fraction=set_settings.baseline_test_fraction, seed=round_seed,
            )
            r_x_pool, w1_x, w1_x_baseline = transport.ratio, transport.distance, transport.baseline
            w1_y_baseline = random_target_baseline(
                reference_y, repeats=set_settings.baseline_repeats,
                test_fraction=set_settings.baseline_test_fraction, seed=round_seed,
            )
            frontier = np.maximum(mu + normal_quantile * sigma, np.median(reference_y))
            r_y_pool = set_target_severity(frontier, reference_y, baseline=w1_y_baseline)
            scaler_set = StandardScaler().fit(data.features.iloc[labelled])
            curr_scaled = scaler_set.transform(data.features.iloc[labelled])
            cand_scaled = scaler_set.transform(data.features.iloc[pool])
            surface = build_prototype_coverage(
                curr_scaled, cand_scaled, cand_scaled,
                k_proto=set_settings.prototype_count, seed=round_seed,
            )
        if policy_name in {"set_ry_grid", "set_ry", "set_ry_bidir"}:
            w_t = 0.0
        elif policy_name in {"set_rx", "set_sa_bo"}:
            w_t = compute_adaptive_exploration_weight(
                r_x_pool, rho_max=uncertainty.set_level.rho_max,
                tau_low=uncertainty.set_level.tau_low, tau_high=uncertainty.set_level.tau_high,
            )
        elif policy_name == "set_rx_fixed":
            w_t = uncertainty.set_level.fixed_weight
        else:
            w_t = np.nan

        size = min(settings.batch_size, budget - acquired, len(pool))
        if settings.batch_cluster_limit is not None:
            _, counts = np.unique(data.clusters[pool], return_counts=True)
            size = min(size, int(np.minimum(counts, settings.batch_cluster_limit).sum()))
        exploration_clusters = data.clusters[pool]
        if policy_name in {"ei_gate_raw", "ei_gate_severity"}:
            scaler, clusters = fit_labelled_clusters(
                data.features.iloc[labelled], uncertainty.calibration.cluster_count,
                seed + round_number,
            )
            exploration_clusters = clusters.predict(scaler.transform(data.features.iloc[pool]))
        if policy_name in SET_POLICIES:
            chosen, reasons = select_set_batch(data.ids[pool], acquisition, surface.gains, size, w_t)
        elif weighted:
            chosen, reasons = select_weighted_batch(data.ids[pool], ei_score, raw_ei, size)
        elif policy_name in SCORE_POLICIES and (policy_name != "ei" or uncertainty.acquisition != "ei"):
            chosen, reasons = select_score_batch(
                policy_name, data.ids[pool], mu, acquisition, supported, exploration_clusters,
                batch_size=size, exploration_fraction=settings.exploration_fraction,
                max_per_cluster=settings.max_per_cluster,
            )
        else:
            policy = create_policy(policy_name, kappa=settings.kappa,
                                   rho=settings.exploration_fraction,
                                   max_per_cluster=settings.max_per_cluster)
            chosen, reasons = policy.select_batch(
                data.ids[pool], mu, sigma, coverage.ratios, coverage.covered, data.clusters[pool],
                batch_size=size, incumbent=incumbent, rng=rng,
            )
        if settings.batch_cluster_limit is not None:
            from .policies import enforce_cluster_limit

            chosen, reasons = enforce_cluster_limit(
                policy_name, data.ids[pool], mu, sigma, data.clusters[pool], chosen, reasons,
                size=size, limit=settings.batch_cluster_limit, kappa=settings.kappa,
                incumbent=incumbent, rng=rng,
            )
        candidate = pd.DataFrame({
            **round_prefix, "sample_id": data.ids[pool], "mu": mu, "sigma": sigma,
            "sigma_raw": sigma, "sigma_global": sigma_global, "sigma_cal": sigma_severity,
            "sigma_weighted": sigma_weighted, "density_ratio": candidate_weights,
            "weighted_quantile": weighted_quantile, "interval_unbounded": ~finite,
            "sigma_used": sigma_used, "uncertainty_kind": predicted.uncertainty_kind,
            "r_y_hat": severity.ratios if severity else np.nan,
            "r_y_dir": dir_severity.ratios if dir_severity else np.nan,
            "r_y_signed": sign_severity.ratios if sign_severity else np.nan,
            "target_denominator": severity.denominator if severity else np.nan,
            "r_x": coverage.ratios, "coverage_ratio": coverage.ratios,
            "covered": coverage.covered, "coverage_threshold": coverage.threshold,
            "loo_median_distance": coverage.loo_median_distance,
            **({"coverage_reference_degenerate": coverage.reference_degenerate}
               if design_protocol else {}),
            "supported": supported, "r_x_star": gate_threshold, "gate_status": gate_status,
            "interval_low": interval_low,
            "interval_high": interval_high,
            "interval_width": interval_high - interval_low,
            "mu_used": score_mu,
            "bias_correction": score_mu - mu,
            "w_t": w_t,
            "r_x_pool": r_x_pool,
            "r_y_pool": r_y_pool,
            "w1_x_pool": w1_x,
            "w1_x_baseline": w1_x_baseline,
            "w1_y_baseline": w1_y_baseline,
            "EI_raw": raw_ei, "EI_used": ei_score, "exploration_cluster": exploration_clusters,
            "PI_used": pi_score, "pessimistic_20": pessimistic,
            "calibration_realized_r_y_max": realized_max,
            "calibration_r_y_hat_max": predicted_max,
            "selected": np.isin(np.arange(len(pool)), chosen), "n_train_before": len(labelled),
        })
        if record_scores:
            scores.append(candidate)
        picked = candidate.iloc[chosen].copy()
        actual = data.targets[pool[chosen]]
        picked["actual_y"] = actual
        picked["absolute_error"] = np.abs(actual - picked.mu)
        picked["absolute_error_used"] = np.abs(actual - picked.mu_used)
        picked["realized_r_y"] = (
            target_severity(actual, reference_y).ratios if severity else np.nan
        )
        picked["beyond_calibration"] = picked.realized_r_y > realized_max
        picked["covered_90"] = (actual >= picked.interval_low) & (actual <= picked.interval_high)
        picked["outside_2sigma"] = picked.absolute_error > 2 * picked.sigma_raw
        picked["normalized_interval_width"] = (
            picked.interval_width / severity.denominator if severity else np.nan
        )
        alpha_cov = 1.0 - uncertainty.calibration.level
        winkler = (
            (picked.interval_high - picked.interval_low)
            + (2.0 / alpha_cov) * np.maximum(picked.interval_low - actual, 0.0)
            + (2.0 / alpha_cov) * np.maximum(actual - picked.interval_high, 0.0)
        )
        picked["winkler_score"] = winkler
        picked["w_t"] = w_t
        picked["r_x_pool"] = r_x_pool
        picked["is_top"] = data.top[pool[chosen]]
        picked["is_high"] = data.high[pool[chosen]]
        picked["cluster"] = data.clusters[pool[chosen]]
        picked["is_hidden_cluster"] = data.clusters[pool[chosen]] == case.get("hidden_cluster")
        picked["selection_reason"] = reasons
        picked["batch_rank"] = np.arange(1, size + 1)
        picked["acquired_at_batch_end"] = acquired + size
        picked["training_mean_before"] = float(reference_y.mean())
        picked["mean_baseline_error"] = np.abs(actual - reference_y.mean())
        for region, part in picked.groupby("supported"):
            model_mae = float(part.absolute_error.mean())
            mean_mae = float(part.mean_baseline_error.mean())
            advantage = mean_mae / model_mae if model_mae > 0 else np.inf
            below_one[bool(region)] = below_one[bool(region)] + 1 if advantage < 1 else 0
            skills.append({**round_prefix, "supported": bool(region), "n": len(part),
                           "surrogate_mae": model_mae, "mean_predictor_mae": mean_mae,
                           "skill_advantage": advantage,
                           "consecutive_below_one": below_one[bool(region)]})
        for missing in set(below_one) - set(picked.supported):
            below_one[missing] = 0
        selections.append(picked)
        labelled = np.sort(np.concatenate((labelled, pool[chosen])))
        pool = np.setdiff1d(pool, pool[chosen])
        acquired += size
        rounds.append(round_state(round_number, batch_diversity=picked.cluster.nunique(),
                                  max_batch_cluster_share=picked.cluster.value_counts().max() / size,
                                  pre_pool_uncovered_fraction=float((~coverage.covered).mean()),
                                  coverage_threshold=coverage.threshold,
                                  loo_median_distance=coverage.loo_median_distance,
                                  supported_fraction=float(supported.mean()),
                                  r_x_star=gate_threshold,
                                  w_t=w_t,
                                  r_x_pool=r_x_pool, r_y_pool=r_y_pool,
                                  w1_x_pool=w1_x, w1_x_baseline=w1_x_baseline,
                                  w1_y_baseline=w1_y_baseline,
                                  facility_coverage_before=(surface.cost(np.empty(0, dtype=int))
                                                            if surface is not None else np.nan),
                                  facility_coverage_after=(surface.cost(chosen)
                                                           if surface is not None else np.nan)))
    if design_protocol:
        rounds[-1]["stop_reason"] = ("round_limit" if len(rounds) - 1 == settings.rounds else
                                     "initial_pool_budget_cap")
    if model_callback is not None:
        final_model = fit_model(model_spec, model_features.iloc[labelled], data.targets[labelled],
                                sample_ids=data.ids[labelled].tolist(), seed=model_seed(len(rounds)))
        model_callback("final", final_model, labelled.copy(), model_seed(len(rounds)))
    return CampaignResult(
        pd.concat(selections, ignore_index=True), pd.DataFrame(rounds),
        pd.concat(scores, ignore_index=True) if scores else pd.DataFrame(), labelled,
        pd.concat(observations, ignore_index=True) if observations else pd.DataFrame(),
        pd.DataFrame(fits), pd.concat(gates, ignore_index=True) if gates else pd.DataFrame(),
        pd.DataFrame(skills),
    )

"""Adaptive covariate space exploration modulation and informativeness gating."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


@dataclass(frozen=True)
class GateSettings:
    edges: tuple[float, ...] = (0, 1, 1.5, 2, 3, 5, float("inf"))
    bootstrap_iterations: int = 1000
    confidence: float = 0.90
    min_bin_samples: int = 10

    def __post_init__(self) -> None:
        if (len(self.edges) < 2 or self.edges[0] != 0 or self.edges[-1] != float("inf")
                or not np.all(np.diff(self.edges) > 0)):
            raise ValueError("Gate edges must increase from zero to infinity")
        if not 0 < self.confidence < 1:
            raise ValueError("Gate confidence must be in (0, 1)")
        if self.bootstrap_iterations < 20 or self.min_bin_samples < 4:
            raise ValueError("Gate requires >=20 bootstrap draws and >=4 samples per bin")


def fit_gate(
    observations: pd.DataFrame, settings: GateSettings, *, seed: int,
) -> tuple[float, pd.DataFrame, str]:
    used = (observations.split_status.eq("used") if "split_status" in observations
            else np.ones(len(observations), dtype=bool))
    cluster = observations.loc[observations.split_type.eq("cluster") & used]
    if cluster.sample_id.duplicated().any():
        raise ValueError("Gate cluster observations must have one observation per sample")
    rng = np.random.default_rng(seed)
    threshold = float("inf")
    rows = []
    for lower, upper in zip(settings.edges[:-1], settings.edges[1:], strict=True):
        part = cluster.loc[cluster.r_x.ge(lower) & cluster.r_x.lt(upper)]
        count = len(part)
        row = {"bin_low": lower, "bin_high": upper, "n": count,
               "spearman": np.nan, "ci_low": np.nan, "ci_high": np.nan,
               "status": "empty"}
        if count:
            row["status"] = "insufficient_evidence"
            if (count >= settings.min_bin_samples and part.sigma_raw.nunique() > 1
                    and part.absolute_error.nunique() > 1):
                row["spearman"] = float(spearmanr(part.sigma_raw, part.absolute_error).statistic)
                draws = rng.integers(0, count, (settings.bootstrap_iterations, count))
                ranks_sigma = rankdata(part.sigma_raw.to_numpy()[draws], axis=1)
                ranks_error = rankdata(part.absolute_error.to_numpy()[draws], axis=1)
                ranks_sigma -= ranks_sigma.mean(axis=1, keepdims=True)
                ranks_error -= ranks_error.mean(axis=1, keepdims=True)
                denominator = np.sqrt((ranks_sigma**2).sum(axis=1) *
                                      (ranks_error**2).sum(axis=1))
                correlations = np.divide((ranks_sigma * ranks_error).sum(axis=1), denominator,
                                         out=np.zeros(len(draws)), where=denominator > 0)
                tail = (1 - settings.confidence) / 2
                row["ci_low"], row["ci_high"] = np.quantile(correlations, [tail, 1 - tail])
                row["status"] = "positive" if row["ci_low"] > 0 else "correlation_not_supported"
            if row["status"] == "correlation_not_supported" and threshold == float("inf"):
                threshold = float(lower)
        rows.append(row)
    table = pd.DataFrame(rows)
    statuses = set(table.status)
    if np.isfinite(threshold):
        status = "correlation_not_supported"
    elif cluster.empty:
        status = "no_cluster_observations"
    elif "positive" not in statuses:
        status = "insufficient_evidence"
    elif "insufficient_evidence" in statuses:
        status = "no_collapse_in_evaluable_bins"
    else:
        status = "positive_evidence_in_all_observed_bins"
    table["r_x_star"] = threshold
    table["gate_status"] = status
    return threshold, table, status


def compute_adaptive_exploration_weight(
    r_x_pool: float,
    rho_max: float = 0.35,
    tau_low: float = 1.15,
    tau_high: float = 2.50,
) -> float:
    """Compute adaptive exploration weight w_t based on set-level covariate severity R_x."""
    if not all(np.isfinite(value) for value in (r_x_pool, rho_max, tau_low, tau_high)):
        raise ValueError("Exploration weights require finite parameters and transport ratio")
    if r_x_pool < 0 or not 0 <= rho_max <= 1 or not 0 <= tau_low < tau_high:
        raise ValueError("Require nonnegative shift, rho_max in [0, 1], and ordered thresholds")
    if r_x_pool <= tau_low:
        return 0.0
    if r_x_pool >= tau_high:
        return float(rho_max)
    weight = rho_max * (r_x_pool - tau_low) / (tau_high - tau_low)
    return float(np.clip(weight, 0.0, rho_max))

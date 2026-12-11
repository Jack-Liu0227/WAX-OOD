"""Acquisition and selection policies for iterative design campaigns."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from scipy.special import ndtr

from .naming import (
    ALL_METHOD_NAMES as ALL_METHOD_NAMES,  # noqa: PLC0414
)
from .naming import (
    METHOD_NAMES as METHOD_NAMES,  # noqa: PLC0414
)
from .naming import (
    SET_METHOD_NAMES as SET_METHOD_NAMES,  # noqa: PLC0414
)

SCORE_POLICIES = frozenset({"ei", "ei_global", "ei_severity", "ei_gate_raw", "ei_gate_severity"})
SET_POLICIES = frozenset({
    "set_ry_grid", "set_ry", "set_ry_bidir", "set_rx", "set_rx_fixed", "set_sa_bo",
})
CALIBRATION_POLICIES = SCORE_POLICIES - {"ei"}


def select_set_batch(
    ids: np.ndarray,
    acquisition_scores: np.ndarray,
    prototype_gain_fn: Any,
    batch_size: int,
    w_t: float,
) -> tuple[np.ndarray, list[str]]:
    """Greedy batch selection trading off normalized acquisition score and coverage gain."""
    n = len(ids)
    if (np.asarray(ids).ndim != 1 or len(set(ids)) != n
            or np.asarray(acquisition_scores).shape != (n,)
            or not np.isfinite(acquisition_scores).all()):
        raise ValueError("Set batch IDs must be unique and scores finite and aligned")
    if not np.isfinite(w_t) or not 0 <= w_t <= 1:
        raise ValueError("Set exploration weight must be finite and in [0, 1]")
    if type(batch_size) is not int or batch_size < 0:
        raise ValueError("batch_size must be a nonnegative integer")
    batch_size = min(batch_size, n)
    if batch_size <= 0:
        return np.empty(0, dtype=int), []

    selected: list[int] = []
    reasons: list[str] = []
    ei_clean = np.asarray(acquisition_scores, dtype=float)

    for _ in range(batch_size):
        remaining = np.ones(n, dtype=bool)
        remaining[selected] = False
        remaining_indices = np.flatnonzero(remaining)

        ei_rem = ei_clean[remaining_indices]
        ei_min, ei_max = float(ei_rem.min()), float(ei_rem.max())
        if ei_max > ei_min:
            norm_ei = (ei_rem - ei_min) / (ei_max - ei_min)
        else:
            norm_ei = np.zeros_like(ei_rem)

        if w_t > 0.0:
            gains = np.asarray(prototype_gain_fn(np.asarray(selected, dtype=int)), dtype=float)
            if gains.shape != (n,) or not np.isfinite(gains).all() or (gains < 0).any():
                raise ValueError("Prototype gains must be finite, nonnegative and aligned with IDs")
            cov_gains = gains[remaining_indices]
            cov_min, cov_max = float(cov_gains.min()), float(cov_gains.max())
            if cov_max > cov_min:
                norm_cov = (cov_gains - cov_min) / (cov_max - cov_min)
            else:
                norm_cov = np.zeros_like(cov_gains)
        else:
            norm_cov = np.zeros_like(norm_ei)

        combined = (1.0 - w_t) * norm_ei + w_t * norm_cov
        rel_order = np.lexsort((ids[remaining_indices], -combined))
        best_rel_idx = rel_order[0]
        best_abs_idx = remaining_indices[best_rel_idx]

        selected.append(int(best_abs_idx))
        reason = (
            "set_exploitation"
            if (1.0 - w_t) * norm_ei[best_rel_idx] >= w_t * norm_cov[best_rel_idx]
            else "set_coverage_exploration"
        )
        reasons.append(reason)

    return np.asarray(selected, dtype=int), reasons



def select_score_batch(
    policy_name: str, ids: np.ndarray, mu: np.ndarray, acquisition: np.ndarray,
    supported: np.ndarray, clusters: np.ndarray, *, batch_size: int,
    exploration_fraction: float, max_per_cluster: int,
) -> tuple[np.ndarray, list[str]]:
    if policy_name not in SCORE_POLICIES:
        raise ValueError(f"Unknown score policy: {policy_name}")
    if "gate" not in policy_name:
        ranked = _rank_indices(acquisition, ids, np.ones(len(ids), dtype=bool))
        return np.asarray(ranked[:batch_size]), ["acquisition"] * batch_size
    quota = min(batch_size, max(1, int(np.floor(
        exploration_fraction * batch_size + 0.5
    )))) if exploration_fraction else 0
    unsupported_ranked = _rank_indices(mu, ids, ~supported)
    selected: list[int] = []
    counts: dict[int, int] = {}
    for index in unsupported_ranked:
        cluster = int(clusters[index])
        if len(selected) < quota and counts.get(cluster, 0) < max_per_cluster:
            selected.append(index)
            counts[cluster] = counts.get(cluster, 0) + 1
    reasons = ["unsupported_mean_diverse"] * len(selected)
    supported_ranked = _rank_indices(acquisition, ids, supported)
    added = supported_ranked[:batch_size - len(selected)]
    selected.extend(added)
    reasons.extend(["supported_acquisition"] * len(added))
    for ranked, reason in ((unsupported_ranked, "unsupported_fallback_relax_diversity"),
                           (supported_ranked, "supported_fallback")):
        for index in ranked:
            if len(selected) == batch_size:
                break
            if index not in selected:
                selected.append(index)
                reasons.append(reason)
    if len(selected) != batch_size:
        raise ValueError("Informativeness gate could not fill the requested batch")
    return np.asarray(selected), reasons


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, incumbent: float) -> np.ndarray:
    """Compute Gaussian Expected Improvement relative to the current best observed target."""
    improvement = mu - incumbent
    positive = sigma > 0
    z = np.zeros_like(mu, dtype=float)
    np.divide(improvement, sigma, out=z, where=positive)
    ei = improvement * ndtr(z) + sigma * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(positive, ei, np.maximum(improvement, 0.0))


def select_weighted_batch(
    ids: np.ndarray, interval_ei: np.ndarray, raw_ei: np.ndarray, batch_size: int,
) -> tuple[np.ndarray, list[str]]:
    finite = np.isfinite(interval_ei)
    chosen = _rank_indices(interval_ei, ids, finite)[:batch_size]
    fallback = _rank_indices(raw_ei, ids, ~finite)[:batch_size - len(chosen)]
    return np.asarray(chosen + fallback), ["weighted_ei"] * len(chosen) + [
        "unbounded_interval_raw_ei_fallback"
    ] * len(fallback)


class BasePolicy(ABC):
    """Abstract base class for batch candidate selection policies."""

    name: str

    @abstractmethod
    def select_batch(
        self,
        ids: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        ratios: np.ndarray,
        covered: np.ndarray,
        clusters: np.ndarray,
        *,
        batch_size: int,
        incumbent: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[str]]:
        """Select batch_size local indices from the candidate pool."""


class RandomPolicy(BasePolicy):
    """Uniform random baseline selection."""

    name = "random"

    def select_batch(
        self,
        ids: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        ratios: np.ndarray,
        covered: np.ndarray,
        clusters: np.ndarray,
        *,
        batch_size: int,
        incumbent: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[str]]:
        n = len(ids)
        chosen = rng.choice(n, size=batch_size, replace=False)
        return chosen, ["random"] * batch_size


def _rank_indices(score: np.ndarray, ids: np.ndarray, mask: np.ndarray) -> list[int]:
    """Sort eligible candidate indices by score descending, breaking ties by sample ID."""
    eligible = np.flatnonzero(mask)
    if len(eligible) == 0:
        return []
    sorted_order = np.lexsort((ids[eligible], -score[eligible]))
    return eligible[sorted_order].tolist()


def enforce_cluster_limit(
    policy: str, ids: np.ndarray, mu: np.ndarray, sigma: np.ndarray, clusters: np.ndarray,
    chosen: np.ndarray, reasons: list[str], *, size: int, limit: int, kappa: float,
    incumbent: float, rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """Apply the optional common diversity filter to every design method, including Random."""
    remaining = np.ones(len(ids), dtype=bool)
    remaining[chosen] = False
    if policy == "random":
        fallback = rng.permutation(np.flatnonzero(remaining)).tolist()
    else:
        score = (mu if policy == "greedy" else expected_improvement(mu, sigma, incumbent)
                 if policy == "ei" else mu + (1 if policy == "regime_aware" else kappa) * sigma)
        fallback = _rank_indices(score, ids, remaining)
    counts: dict[int, int] = {}
    selected, selected_reasons = [], []
    for index, reason in zip([*chosen.tolist(), *fallback],
                             reasons + ["common_diversity_refill"] * len(fallback), strict=True):
        cluster = int(clusters[index])
        if counts.get(cluster, 0) >= limit:
            continue
        selected.append(index)
        selected_reasons.append(reason)
        counts[cluster] = counts.get(cluster, 0) + 1
        if len(selected) == size:
            break
    if len(selected) != size:
        raise ValueError("Requested batch cannot satisfy the common cluster limit")
    return np.asarray(selected), selected_reasons


class GreedyPolicy(BasePolicy):
    """highest predicted mean."""

    name = "greedy"

    def select_batch(
        self,
        ids: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        ratios: np.ndarray,
        covered: np.ndarray,
        clusters: np.ndarray,
        *,
        batch_size: int,
        incumbent: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[str]]:
        all_mask = np.ones(len(ids), dtype=bool)
        ranked = _rank_indices(mu, ids, all_mask)
        return np.asarray(ranked[:batch_size]), ["greedy"] * batch_size


class UCBPolicy(BasePolicy):
    """Upper Confidence Bound."""

    name = "ucb"

    def __init__(self, kappa: float = 1.0) -> None:
        self.kappa = float(kappa)

    def select_batch(
        self,
        ids: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        ratios: np.ndarray,
        covered: np.ndarray,
        clusters: np.ndarray,
        *,
        batch_size: int,
        incumbent: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[str]]:
        score = mu + self.kappa * sigma
        all_mask = np.ones(len(ids), dtype=bool)
        ranked = _rank_indices(score, ids, all_mask)
        return np.asarray(ranked[:batch_size]), ["ucb"] * batch_size


class EIPolicy(BasePolicy):
    """raw Expected Improvement."""

    name = "ei"

    def select_batch(
        self,
        ids: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        ratios: np.ndarray,
        covered: np.ndarray,
        clusters: np.ndarray,
        *,
        batch_size: int,
        incumbent: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[str]]:
        score = expected_improvement(mu, sigma, incumbent)
        all_mask = np.ones(len(ids), dtype=bool)
        ranked = _rank_indices(score, ids, all_mask)
        return np.asarray(ranked[:batch_size]), ["ei"] * batch_size


class StateAwarePolicy(BasePolicy):
    """Coverage-aware batch acquisition.

    Selects (1 - rho) * b covered candidates via UCB.
    Selects rho * b uncovered candidates ranked by predicted mean mu(x),
    with at most one candidate per KMeans cluster to ensure spatial dispersion.
    """

    name = "state_aware"

    def _exploration_quota(self, batch_size: int) -> int:
        quota = int(np.floor(self.rho * batch_size + 0.5))
        return min(batch_size, max(1, quota) if self.rho > 0 else quota)

    def _refill(self, ids, ucb_score, uncovered, covered, chosen, batch_size):
        additions = [i for i in uncovered if i not in chosen][:batch_size - len(chosen)]
        remaining = batch_size - len(chosen) - len(additions)
        covered_additions = [i for i in covered if i not in chosen][:remaining]
        return additions + covered_additions, (
            ["uncovered_fallback"] * len(additions) + ["covered_fallback"] * len(covered_additions)
        )

    def __init__(
        self,
        kappa: float = 1.0,
        rho: float = 0.25,
        max_per_cluster: int = 1,
    ) -> None:
        self.kappa = float(kappa)
        self.rho = float(rho)
        self.max_per_cluster = int(max_per_cluster)

    def select_batch(
        self,
        ids: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        ratios: np.ndarray,
        covered: np.ndarray,
        clusters: np.ndarray,
        *,
        batch_size: int,
        incumbent: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[str]]:
        ucb_score = mu + self.kappa * sigma

        # Calculate exploration quota
        uncovered_quota = self._exploration_quota(batch_size)

        # 1. Select uncovered candidates ranked by mu(x) with cluster diversity
        uncovered_ranked = _rank_indices(mu, ids, ~covered)
        chosen_uncovered: list[int] = []
        cluster_counts: dict[int, int] = {}
        for idx in uncovered_ranked:
            if len(chosen_uncovered) >= uncovered_quota:
                break
            c = int(clusters[idx])
            if cluster_counts.get(c, 0) < self.max_per_cluster:
                chosen_uncovered.append(idx)
                cluster_counts[c] = cluster_counts.get(c, 0) + 1

        # 2. Select covered candidates ranked by UCB
        covered_quota = batch_size - len(chosen_uncovered)
        covered_ranked = _rank_indices(ucb_score, ids, covered)
        chosen_covered = covered_ranked[:covered_quota]

        chosen = chosen_uncovered + chosen_covered
        reasons = ["uncovered_mean_diverse"] * len(chosen_uncovered) + ["covered_ucb"] * len(chosen_covered)

        if len(chosen) < batch_size:
            additions, refill_reasons = self._refill(
                ids, ucb_score, uncovered_ranked, covered_ranked, chosen, batch_size,
            )
            chosen.extend(additions)
            reasons.extend(refill_reasons)

        if len(chosen) != batch_size:
            raise RuntimeError(f"Unable to fill batch of size {batch_size} from pool of size {len(ids)}")

        return np.asarray(chosen, dtype=int), reasons


class RegimeAwarePolicy(StateAwarePolicy):
    """Coverage exploration by mean and cluster quota, followed by UCB."""

    name = "regime_aware"

    def _exploration_quota(self, batch_size: int) -> int:
        return int(np.floor(self.rho * batch_size + 0.5))

    def _refill(self, ids, ucb_score, uncovered, covered, chosen, batch_size):
        eligible = np.ones(len(ids), dtype=bool)
        eligible[chosen] = False
        additions = _rank_indices(ucb_score, ids, eligible)[:batch_size - len(chosen)]
        return additions, ["ucb_fallback"] * len(additions)


class StateAwareNNPolicy(BasePolicy):
    """Nearest-neighbor distance ablation.

    Selects uncovered candidates ranked by largest normalized nearest-neighbor distance r(x).
    """

    name = "state_aware_nn"

    def __init__(self, kappa: float = 1.0, rho: float = 0.25) -> None:
        self.kappa = float(kappa)
        self.rho = float(rho)

    def select_batch(
        self,
        ids: np.ndarray,
        mu: np.ndarray,
        sigma: np.ndarray,
        ratios: np.ndarray,
        covered: np.ndarray,
        clusters: np.ndarray,
        *,
        batch_size: int,
        incumbent: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, list[str]]:
        ucb_score = mu + self.kappa * sigma

        uncovered_quota = int(np.floor(self.rho * batch_size + 0.5))
        if self.rho > 0:
            uncovered_quota = max(1, uncovered_quota)
        uncovered_quota = min(uncovered_quota, batch_size)

        uncovered_ranked = _rank_indices(ratios, ids, ~covered)
        chosen_uncovered = uncovered_ranked[:uncovered_quota]

        covered_quota = batch_size - len(chosen_uncovered)
        covered_ranked = _rank_indices(ucb_score, ids, covered)
        chosen_covered = covered_ranked[:covered_quota]

        chosen = chosen_uncovered + chosen_covered
        reasons = ["uncovered_knn"] * len(chosen_uncovered) + ["covered_ucb"] * len(chosen_covered)

        if len(chosen) < batch_size:
            remaining_uncovered = [i for i in uncovered_ranked if i not in chosen]
            fill_uncovered = remaining_uncovered[:batch_size - len(chosen)]
            chosen.extend(fill_uncovered)
            reasons.extend(["uncovered_knn_fallback"] * len(fill_uncovered))

        if len(chosen) < batch_size:
            remaining_covered = [i for i in covered_ranked if i not in chosen]
            fill_covered = remaining_covered[:batch_size - len(chosen)]
            chosen.extend(fill_covered)
            reasons.extend(["covered_fallback"] * len(fill_covered))

        return np.asarray(chosen, dtype=int), reasons


POLICY_REGISTRY: dict[str, type[BasePolicy]] = {
    "random": RandomPolicy,
    "greedy": GreedyPolicy,
    "ucb": UCBPolicy,
    "ei": EIPolicy,
    "state_aware": StateAwarePolicy,
    "state_aware_nn": StateAwareNNPolicy,
    "regime_aware": RegimeAwarePolicy,
}


def create_policy(name: str, **kwargs: Any) -> BasePolicy:
    """Factory creating an instantiated policy from its registered name."""
    if name not in POLICY_REGISTRY:
        raise ValueError(f"Unknown policy '{name}'. Supported: {sorted(POLICY_REGISTRY)}")
    policy_class = POLICY_REGISTRY[name]
    # Filter valid kwargs for constructor
    if name == "ucb":
        return policy_class(kappa=kwargs.get("kappa", 1.0))
    if name == "regime_aware":
        return RegimeAwarePolicy(kappa=1.0, rho=kwargs.get("rho", 0.25), max_per_cluster=1)
    if name == "state_aware":
        return policy_class(
            kappa=kwargs.get("kappa", 1.0),
            rho=kwargs.get("rho", 0.25),
            max_per_cluster=kwargs.get("max_per_cluster", 1),
        )
    if name == "state_aware_nn":
        return policy_class(
            kappa=kwargs.get("kappa", 1.0),
            rho=kwargs.get("rho", 0.25),
        )
    return policy_class()

"""Coverage scoring module measuring candidate proximity to the current labelled support."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from wax.config import OTConfig
from wax.ot import solve_cost_transport


@dataclass(frozen=True)
class CoverageResult:
    """Per-candidate coverage classification and supporting calibration statistics."""

    ratios: np.ndarray
    covered: np.ndarray
    threshold: float
    loo_median_distance: float
    reference_degenerate: bool = False


def compute_coverage(
    labelled: pd.DataFrame,
    candidates: pd.DataFrame,
    neighbors: int = 5,
    quantile: float = 0.95,
) -> CoverageResult:
    """Compute local kNN distance ratios normalized by labelled LOO median.

    Scalers and LOO baselines are strictly fitted on the supplied labelled set,
    guaranteeing no information leakage from unmeasured candidate features.
    """
    if type(neighbors) is not int or neighbors < 1 or len(labelled) < 2:
        raise ValueError("Coverage requires positive neighbors and at least two labelled samples")
    neighbors = min(neighbors, len(labelled) - 1)
    if list(labelled.columns) != list(candidates.columns):
        raise ValueError("Feature columns in labelled and candidate sets do not match")
    if not 0.0 < quantile < 1.0:
        raise ValueError("Coverage quantile must lie strictly between 0 and 1")
    if not len(candidates) or not len(labelled.columns):
        raise ValueError("Coverage requires nonempty features and candidates")
    if not all(np.isfinite(frame.to_numpy(dtype=float)).all() for frame in (labelled, candidates)):
        raise ValueError("Coverage requires finite numeric features")

    # Fit scaling ONLY on labelled data
    scaler = StandardScaler().fit(labelled.to_numpy(dtype=float))
    train_x = scaler.transform(labelled.to_numpy(dtype=float))
    query_x = scaler.transform(candidates.to_numpy(dtype=float))

    # Internal leave-one-out 5NN distances in labelled set
    within_dist = cdist(train_x, train_x)
    np.fill_diagonal(within_dist, np.inf)
    loo_distances = np.sort(within_dist, axis=1)[:, :neighbors].mean(axis=1)

    # Query candidate 5NN distances to labelled set
    query_distances = np.sort(cdist(query_x, train_x), axis=1)[:, :neighbors].mean(axis=1)

    loo_median = float(np.median(loo_distances))
    normalizer = loo_median if loo_median > 0 else 1.0

    ratios = query_distances / normalizer
    threshold = float(np.quantile(loo_distances / normalizer, quantile))
    covered = ratios <= threshold

    return CoverageResult(
        ratios=ratios,
        covered=covered,
        threshold=threshold,
        loo_median_distance=loo_median,
        reference_degenerate=loo_median == 0,
    )


@dataclass(frozen=True)
class PrototypeCoverage:
    """Fixed pool prototypes and distances shared by all greedy steps in one round."""

    weights: np.ndarray
    reference_distances: np.ndarray
    candidate_distances: np.ndarray

    def distances(self, selected: np.ndarray) -> np.ndarray:
        if not len(selected):
            return self.reference_distances
        return np.minimum(self.reference_distances, self.candidate_distances[:, selected].min(axis=1))

    def gains(self, selected: np.ndarray) -> np.ndarray:
        delta = np.maximum(self.distances(selected)[:, None] - self.candidate_distances, 0.0)
        return self.weights @ delta

    def cost(self, selected: np.ndarray) -> float:
        return float(self.weights @ self.distances(selected))


def _matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError("Transport features must be a nonempty finite two-dimensional matrix")
    return matrix


def _support(values: np.ndarray, count: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if type(count) is not int or count < 1:
        raise ValueError("prototype_count must be a positive integer")
    unique_count = len(np.unique(values, axis=0))
    count = min(len(values), unique_count, count)
    if count == len(values):
        return values, np.full(len(values), 1.0 / len(values))
    model = KMeans(n_clusters=count, random_state=seed, n_init=1).fit(values)
    weights = np.bincount(model.labels_, minlength=count).astype(float) / len(values)
    return model.cluster_centers_, weights


def build_prototype_coverage(
    current_x: np.ndarray,
    candidate_x: np.ndarray,
    pool_x: np.ndarray,
    k_proto: int = 64,
    seed: int = 42,
) -> PrototypeCoverage:
    """Build a facility-location relaxation of transport coverage, without mass constraints."""
    curr, cand, pool = (_matrix(values) for values in (current_x, candidate_x, pool_x))
    if curr.shape[1] != cand.shape[1] or curr.shape[1] != pool.shape[1]:
        raise ValueError("Feature dimensions must align across matrices")
    prototypes, weights = _support(pool, k_proto, seed)
    d0 = cdist(prototypes, curr).min(axis=1)
    d_cand = cdist(prototypes, cand)
    return PrototypeCoverage(weights, d0, d_cand)


def prototype_coverage_gain(
    current_x: np.ndarray,
    candidate_x: np.ndarray,
    pool_x: np.ndarray,
    k_proto: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Return nonnegative prototype coverage gains in the supplied scaled feature space."""
    if len(candidate_x) == 0:
        return np.empty(0, dtype=float)
    surface = build_prototype_coverage(current_x, candidate_x, pool_x, k_proto, seed)
    return surface.gains(np.empty(0, dtype=int))


@dataclass(frozen=True)
class SetCovariateTransport:
    ratio: float
    distance: float
    baseline: float


def _transport_distance(source: np.ndarray, target: np.ndarray, count: int, seed: int) -> float:
    source_support, source_weights = _support(source, count, seed)
    target_support, target_weights = _support(target, count, seed + 1)
    result = solve_cost_transport(
        cdist(source_support, target_support), source_weights, target_weights,
        OTConfig(solver="exact", p=1, q=2),
    )
    return float(result.distance)


def set_covariate_transport(
    labelled: pd.DataFrame, candidates: pd.DataFrame, *,
    prototype_count: int = 64, baseline_repeats: int = 5,
    baseline_test_fraction: float = 0.2, seed: int = 42, baseline: float | None = None,
) -> SetCovariateTransport:
    """W1 ratio on compressed empirical sets, with scaler and random-CV reference fitted on L."""
    if list(labelled.columns) != list(candidates.columns):
        raise ValueError("Transport feature columns must match in order")
    reference, query = _matrix(labelled.to_numpy()), _matrix(candidates.to_numpy())
    if len(reference) < 4:
        raise ValueError("Set transport requires at least four labelled samples")
    if type(baseline_repeats) is not int or baseline_repeats < 1:
        raise ValueError("baseline_repeats must be a positive integer")
    if not 0 < baseline_test_fraction < 1:
        raise ValueError("baseline_test_fraction must be in (0, 1)")
    scaler = StandardScaler().fit(reference)
    reference, query = scaler.transform(reference), scaler.transform(query)
    if baseline is None:
        count = min(len(reference) - 2, max(2, int(np.ceil(len(reference) * baseline_test_fraction))))
        rng = np.random.default_rng(seed)
        distances = []
        for repeat in range(baseline_repeats):
            order = rng.permutation(len(reference))
            distances.append(_transport_distance(reference[order[count:]], reference[order[:count]],
                                                  prototype_count, seed + repeat * 2))
        baseline = float(np.mean(distances))
    if not np.isfinite(baseline) or baseline <= 0:
        raise ValueError("Random-CV transport baseline must be finite and positive")
    distance = _transport_distance(reference, query, prototype_count, seed)
    return SetCovariateTransport(distance / baseline, distance, baseline)


def set_covariate_severity(
    labelled: pd.DataFrame, candidates: pd.DataFrame, **settings,
) -> float:
    """Return the normalized set-level transport distance, rather than mean local kNN distance."""
    return set_covariate_transport(labelled, candidates, **settings).ratio


"""Candidate-level severity, always relative to an explicit labelled reference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import wasserstein_distance


@dataclass(frozen=True)
class TargetSeverity:
    ratios: np.ndarray
    numerator: np.ndarray
    denominator: float
    denominator_degenerate: bool


def target_severity(values: np.ndarray, reference: np.ndarray) -> TargetSeverity:
    """Use predictions before reveal and measured values after reveal with the same reference."""
    query = np.asarray(values, dtype=float)
    labelled = np.asarray(reference, dtype=float)
    if query.ndim != 1 or labelled.ndim != 1 or len(labelled) < 2:
        raise ValueError("Severity requires vectors and at least two reference labels")
    if not np.isfinite(query).all() or not np.isfinite(labelled).all():
        raise ValueError("Severity values and reference labels must be finite")
    denominator = float(np.median(
        np.abs(labelled[:, None] - labelled).sum(axis=1) / (len(labelled) - 1)
    ))
    degenerate = denominator == 0.0
    if degenerate:
        raise ValueError("Target severity is undefined for a constant labelled target")
    numerator = np.abs(query[:, None] - labelled).mean(axis=1)
    return TargetSeverity(numerator / denominator, numerator, denominator, degenerate)


def directional_target_severity(values: np.ndarray, reference: np.ndarray) -> TargetSeverity:
    """Directional target severity focusing on positive frontier extrapolation."""
    return _median_deviation_severity(values, reference, directional=True)


def signed_target_severity(values: np.ndarray, reference: np.ndarray) -> TargetSeverity:
    """Signed target severity preserving positive (upper) and negative (lower) extrapolation."""
    return _median_deviation_severity(values, reference, directional=False)


def _median_deviation_severity(
    values: np.ndarray, reference: np.ndarray, *, directional: bool,
) -> TargetSeverity:
    query = np.asarray(values, dtype=float)
    labelled = np.asarray(reference, dtype=float)
    if query.ndim != 1 or labelled.ndim != 1 or len(labelled) < 2:
        raise ValueError("Severity requires vectors and at least two reference labels")
    if not np.isfinite(query).all() or not np.isfinite(labelled).all():
        raise ValueError("Severity values and reference labels must be finite")
    denominator = float(np.median(
        np.abs(labelled[:, None] - labelled).sum(axis=1) / (len(labelled) - 1)
    ))
    degenerate = denominator == 0.0
    if degenerate:
        raise ValueError("Target severity is undefined for a constant labelled target")
    ref_median = float(np.median(labelled))
    raw_diff = query - ref_median
    numerator = np.maximum(0.0, raw_diff) if directional else raw_diff
    return TargetSeverity(numerator / denominator, numerator, denominator, degenerate)


def set_target_severity(
    query_y: np.ndarray,
    reference_y: np.ndarray,
    *,
    baseline: float | None = None,
) -> float:
    """Compute set-level 1-Wasserstein target severity ratio."""
    q = np.asarray(query_y, dtype=float).reshape(-1)
    ref = np.asarray(reference_y, dtype=float).reshape(-1)
    if len(q) == 0 or len(ref) < 2:
        raise ValueError("set_target_severity requires non-empty query and at least two reference labels")
    if not np.isfinite(q).all() or not np.isfinite(ref).all():
        raise ValueError("Values must be finite")
    w1 = float(wasserstein_distance(q, ref))
    if baseline is not None:
        if baseline <= 0:
            raise ValueError("baseline must be positive")
        return w1 / baseline
    denominator = float(np.median(
        np.abs(ref[:, None] - ref).sum(axis=1) / (len(ref) - 1)
    ))
    if denominator <= 0:
        denominator = 1.0
    return w1 / denominator


def random_target_baseline(
    reference: np.ndarray, *, repeats: int = 5, test_fraction: float = 0.2, seed: int = 42,
) -> float:
    """Mean random-CV W1 target distance calculated from measured labels only."""
    values = np.asarray(reference, dtype=float)
    if values.ndim != 1 or len(values) < 4 or not np.isfinite(values).all():
        raise ValueError("Target baseline requires at least four finite reference labels")
    if type(repeats) is not int or repeats < 1 or not 0 < test_fraction < 1:
        raise ValueError("Target baseline requires positive repeats and a fraction in (0, 1)")
    count = min(len(values) - 2, max(2, int(np.ceil(len(values) * test_fraction))))
    rng = np.random.default_rng(seed)
    distances = []
    for _ in range(repeats):
        order = rng.permutation(len(values))
        distances.append(wasserstein_distance(values[order[count:]], values[order[:count]]))
    baseline = float(np.mean(distances))
    if baseline <= 0:
        raise ValueError("Random-CV target distance is zero; target shift is undefined")
    return baseline


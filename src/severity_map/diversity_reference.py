"""Database-null diversity, overlap-aware inference, and tail membership."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class DiversityReferenceResult:
    """Observed diversity and deterministic size-matched null distributions."""

    summary: pd.DataFrame
    null_draws: pd.DataFrame


def benjamini_hochberg(values: Sequence[float]) -> np.ndarray:
    """Return monotone Benjamini-Hochberg adjusted p-values."""

    pvalues = np.asarray(values, dtype=float)
    if pvalues.ndim != 1 or not np.isfinite(pvalues).all() or ((pvalues < 0) | (pvalues > 1)).any():
        raise ValueError("p-values must be a finite one-dimensional vector in [0, 1]")
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty_like(pvalues)
    running = 1.0
    total = len(pvalues)
    for reverse_rank, index in enumerate(order[::-1], start=1):
        rank = total - reverse_rank + 1
        running = min(running, pvalues[index] * total / rank)
        adjusted[index] = running
    return np.clip(adjusted, 0, 1)


def _composition_values(composition: pd.DataFrame) -> np.ndarray:
    if not isinstance(composition, pd.DataFrame) or composition.empty or composition.columns.has_duplicates:
        raise ValueError("composition must be a non-empty DataFrame with unique feature names")
    values = composition.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("composition values must be finite and non-negative")
    totals = values.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("each composition row must have a positive total")
    return values / totals[:, None]


def _membership(values: Sequence[bool], sample_count: int, name: str) -> np.ndarray:
    array = np.asarray(values)
    if (
        array.ndim != 1
        or len(array) != sample_count
        or not np.isin(array, [False, True, 0, 1]).all()
    ):
        raise ValueError(f"{name} must be a boolean vector matching the database")
    return array.astype(bool)


def overlap_memberships(
    membership_a: Sequence[bool],
    membership_b: Sequence[bool],
) -> dict[str, np.ndarray]:
    """Return high-A/high-B and four mutually exclusive membership groups."""

    left = np.asarray(membership_a, dtype=bool)
    right = np.asarray(membership_b, dtype=bool)
    if left.ndim != 1 or right.ndim != 1 or len(left) != len(right):
        raise ValueError("paired memberships must be one-dimensional and equally sized")
    return {
        "high_a": left,
        "high_b": right,
        "a_only": left & ~right,
        "b_only": right & ~left,
        "both": left & right,
        "neither": ~left & ~right,
    }


def _system_codes(presence: np.ndarray) -> np.ndarray:
    packed = np.packbits(presence.astype(np.uint8), axis=1)
    _, inverse = np.unique(packed, axis=0, return_inverse=True)
    return inverse.astype(int)


def _diversity_metrics(
    values: np.ndarray,
    richness: np.ndarray,
    systems: np.ndarray,
    indices: np.ndarray,
    *,
    pair_draws: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    subset = values[indices]
    pooled = subset.mean(axis=0)
    positive = pooled[pooled > 0]
    entropy = float(-np.sum(positive * np.log(positive)))
    system_counts = np.bincount(systems[indices])
    system_counts = system_counts[system_counts > 0]
    system_probabilities = system_counts / system_counts.sum()
    system_entropy = float(-np.sum(system_probabilities * np.log(system_probabilities)))
    hhi = float(np.sum(system_probabilities**2))

    draw_count = min(pair_draws, max(len(indices) * (len(indices) - 1) // 2, 1))
    first = rng.integers(0, len(indices), size=draw_count)
    second = rng.integers(0, len(indices) - 1, size=draw_count)
    second = second + (second >= first)
    left = subset[first]
    right = subset[second]
    bray = 0.5 * np.abs(left - right).sum(axis=1)
    left_presence = left > 0
    right_presence = right > 0
    union = np.logical_or(left_presence, right_presence).sum(axis=1)
    intersection = np.logical_and(left_presence, right_presence).sum(axis=1)
    jaccard = 1.0 - np.divide(
        intersection,
        union,
        out=np.ones_like(intersection, dtype=float),
        where=union > 0,
    )
    feature_count = values.shape[1]
    return {
        "pooled_element_entropy": entropy,
        "normalized_element_entropy": entropy / np.log(feature_count),
        "effective_elements": float(np.exp(entropy)),
        "mean_element_richness": float(np.mean(richness[indices])),
        "chemical_system_entropy": system_entropy,
        "effective_chemical_systems": float(np.exp(system_entropy)),
        "chemical_system_hhi": hhi,
        "unique_chemical_systems": float(len(system_counts)),
        "bray_curtis_dispersion": float(np.mean(bray)),
        "jaccard_dispersion": float(np.mean(jaccard)),
    }


def database_null_diversity(
    composition: pd.DataFrame,
    groups: Mapping[str, Sequence[bool]],
    *,
    replicates: int = 10_000,
    seed: int = 314159,
    presence_tolerance: float = 1e-12,
    pair_draws: int = 512,
) -> DiversityReferenceResult:
    """Compare each group with same-size random subsets of the complete database.

    Null distributions are computed once per unique sample size and reused by
    groups of equal size. Chemical-system metrics are therefore rarefied to the
    observed sample count instead of being compared naively with the full database.
    """

    values = _composition_values(composition)
    if (
        not groups
        or replicates <= 0
        or presence_tolerance < 0
        or pair_draws <= 0
        or values.shape[1] < 2
    ):
        raise ValueError("valid groups, replicates, tolerance, pair_draws, and features are required")
    memberships = {
        str(name): _membership(raw, len(values), str(name)) for name, raw in groups.items()
    }
    counts = {name: int(membership.sum()) for name, membership in memberships.items()}
    if any(count < 2 or count >= len(values) for count in counts.values()):
        raise ValueError("each diversity group must contain between 2 and N-1 samples")

    presence = values > presence_tolerance
    richness = presence.sum(axis=1)
    systems = _system_codes(presence)
    full_rng = np.random.default_rng(seed - 1)
    full_metrics = _diversity_metrics(
        values,
        richness,
        systems,
        np.arange(len(values)),
        pair_draws=pair_draws,
        rng=full_rng,
    )

    null_cache: dict[int, dict[str, np.ndarray]] = {}
    null_rows: list[dict[str, Any]] = []
    for count_index, count in enumerate(sorted(set(counts.values()))):
        rng = np.random.default_rng(seed + count_index * 1_000_003)
        metric_draws: dict[str, np.ndarray] | None = None
        for replicate in range(replicates):
            indices = rng.choice(len(values), size=count, replace=False)
            metrics = _diversity_metrics(
                values,
                richness,
                systems,
                indices,
                pair_draws=pair_draws,
                rng=rng,
            )
            if metric_draws is None:
                metric_draws = {
                    metric: np.empty(replicates, dtype=float) for metric in metrics
                }
            for metric, value in metrics.items():
                metric_draws[metric][replicate] = value
                null_rows.append(
                    {
                        "sample_count": count,
                        "replicate": replicate,
                        "metric": metric,
                        "value": value,
                    }
                )
        if metric_draws is None:  # pragma: no cover - guarded by positive replicates
            raise AssertionError("null distribution was not initialized")
        null_cache[count] = metric_draws

    summary_rows: list[dict[str, Any]] = []
    for group_index, (group_name, membership) in enumerate(memberships.items()):
        count = counts[group_name]
        observed = _diversity_metrics(
            values,
            richness,
            systems,
            np.flatnonzero(membership),
            pair_draws=pair_draws,
            rng=np.random.default_rng(seed + 50_000_000 + group_index),
        )
        for metric, observed_value in observed.items():
            null = null_cache[count][metric]
            null_mean = float(null.mean())
            null_sd = float(null.std(ddof=1))
            lower = float(np.quantile(null, 0.025))
            upper = float(np.quantile(null, 0.975))
            lower_tail = float((1 + np.sum(null <= observed_value)) / (replicates + 1))
            upper_tail = float((1 + np.sum(null >= observed_value)) / (replicates + 1))
            summary_rows.append(
                {
                    "group": group_name,
                    "sample_count": count,
                    "metric": metric,
                    "observed": observed_value,
                    "full_database": full_metrics[metric],
                    "null_mean": null_mean,
                    "null_ci_low": lower,
                    "null_ci_high": upper,
                    "delta_vs_null": observed_value - null_mean,
                    "ratio_vs_null": observed_value / null_mean if null_mean != 0 else np.nan,
                    "z_score": (
                        (observed_value - null_mean) / null_sd if null_sd > 0 else np.nan
                    ),
                    "p_value_two_sided": min(1.0, 2 * min(lower_tail, upper_tail)),
                    "null_replicates": replicates,
                    "pair_draws": pair_draws,
                    "seed": seed,
                }
            )
    summary = pd.DataFrame.from_records(summary_rows)
    summary["q_value_two_sided"] = benjamini_hochberg(summary["p_value_two_sided"])
    return DiversityReferenceResult(
        summary=summary,
        null_draws=pd.DataFrame.from_records(null_rows),
    )


def exclusive_composition_contrasts(
    composition: pd.DataFrame,
    membership_a: Sequence[bool],
    membership_b: Sequence[bool],
    *,
    bootstrap_replicates: int = 2_000,
    permutation_replicates: int = 10_000,
    pair_draws: int = 512,
    seed: int = 314159,
    presence_tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Test A-only minus B-only diversity without double-counting shared samples."""

    values = _composition_values(composition)
    left = _membership(membership_a, len(values), "membership_a")
    right = _membership(membership_b, len(values), "membership_b")
    a_indices = np.flatnonzero(left & ~right)
    b_indices = np.flatnonzero(right & ~left)
    if (
        len(a_indices) < 2
        or len(b_indices) < 2
        or bootstrap_replicates <= 0
        or permutation_replicates <= 0
        or pair_draws <= 0
    ):
        raise ValueError("exclusive groups and positive inference settings are required")
    presence = values > presence_tolerance
    richness = presence.sum(axis=1)
    systems = _system_codes(presence)
    rng = np.random.default_rng(seed)
    observed_a = _diversity_metrics(
        values, richness, systems, a_indices, pair_draws=pair_draws, rng=rng
    )
    observed_b = _diversity_metrics(
        values, richness, systems, b_indices, pair_draws=pair_draws, rng=rng
    )
    metrics = tuple(observed_a)
    bootstrap = {metric: np.empty(bootstrap_replicates, dtype=float) for metric in metrics}
    for replicate in range(bootstrap_replicates):
        a_sample = rng.choice(a_indices, len(a_indices), replace=True)
        b_sample = rng.choice(b_indices, len(b_indices), replace=True)
        a_values = _diversity_metrics(
            values, richness, systems, a_sample, pair_draws=pair_draws, rng=rng
        )
        b_values = _diversity_metrics(
            values, richness, systems, b_sample, pair_draws=pair_draws, rng=rng
        )
        for metric in metrics:
            bootstrap[metric][replicate] = a_values[metric] - b_values[metric]
    pooled = np.concatenate([a_indices, b_indices])
    permutation = {metric: np.empty(permutation_replicates, dtype=float) for metric in metrics}
    for replicate in range(permutation_replicates):
        shuffled = rng.permutation(pooled)
        a_sample = shuffled[: len(a_indices)]
        b_sample = shuffled[len(a_indices) :]
        a_values = _diversity_metrics(
            values, richness, systems, a_sample, pair_draws=pair_draws, rng=rng
        )
        b_values = _diversity_metrics(
            values, richness, systems, b_sample, pair_draws=pair_draws, rng=rng
        )
        for metric in metrics:
            permutation[metric][replicate] = a_values[metric] - b_values[metric]
    rows: list[dict[str, Any]] = []
    for metric in metrics:
        difference = observed_a[metric] - observed_b[metric]
        null = permutation[metric]
        rows.append(
            {
                "metric": metric,
                "a_only_count": len(a_indices),
                "b_only_count": len(b_indices),
                "a_only_observed": observed_a[metric],
                "b_only_observed": observed_b[metric],
                "difference_a_only_minus_b_only": difference,
                "bootstrap_ci_low": float(np.quantile(bootstrap[metric], 0.025)),
                "bootstrap_ci_high": float(np.quantile(bootstrap[metric], 0.975)),
                "permutation_p_value_two_sided": float(
                    (1 + np.sum(np.abs(null) >= abs(difference)))
                    / (permutation_replicates + 1)
                ),
                "bootstrap_replicates": bootstrap_replicates,
                "permutation_replicates": permutation_replicates,
                "pair_draws": pair_draws,
                "seed": seed,
            }
        )
    result = pd.DataFrame.from_records(rows)
    result["q_value_two_sided"] = benjamini_hochberg(
        result["permutation_p_value_two_sided"]
    )
    return result


def tail_membership(target: Sequence[float], fraction: float) -> np.ndarray:
    """Return stable, fixed-count membership in the highest target tail."""

    values = np.asarray(target, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or not 0 < fraction < 1:
        raise ValueError("target must be a finite vector and fraction must be between zero and one")
    count = int(np.floor(len(values) * fraction))
    if count < 2 or len(values) - count < 2:
        raise ValueError("tail and complement must each contain at least two samples")
    membership = np.zeros(len(values), dtype=bool)
    # Match the canonical splitter: stable ascending sort, then take the final
    # fixed-count rows. At a tied boundary this deliberately keeps later source rows.
    membership[np.argsort(values, kind="stable")[-count:]] = True
    return membership


def tail_sensitivity_membership(
    targets: Mapping[str, Sequence[float]],
    fractions: Sequence[float] = (0.1, 0.2, 0.3),
) -> pd.DataFrame:
    """Build an auditable long membership table for multiple targets and tails."""

    if tuple(sorted(set(fractions))) != tuple(fractions):
        raise ValueError("fractions must be unique and sorted")
    rows: list[dict[str, Any]] = []
    for target_name, values in targets.items():
        array = np.asarray(values, dtype=float)
        previous = np.zeros(len(array), dtype=bool)
        for fraction in fractions:
            membership = tail_membership(array, float(fraction))
            if np.any(previous & ~membership):
                raise AssertionError("increasing fixed-count tails must be nested")
            previous = membership
            rows.extend(
                {
                    "target_id": target_name,
                    "sample_index": index,
                    "tail_fraction": float(fraction),
                    "y_true": float(array[index]),
                    "in_high_tail": bool(flag),
                }
                for index, flag in enumerate(membership)
            )
    return pd.DataFrame.from_records(rows)


def overlap_aware_structural_contrasts(
    descriptors: pd.DataFrame,
    membership_a: Sequence[bool],
    membership_b: Sequence[bool],
    *,
    metric_columns: Sequence[str] | None = None,
    bootstrap_replicates: int = 2_000,
    permutation_replicates: int = 10_000,
    seed: int = 314159,
) -> pd.DataFrame:
    """Summarize four groups and test the disjoint A-only versus B-only contrast."""

    left = _membership(membership_a, len(descriptors), "membership_a")
    right = _membership(membership_b, len(descriptors), "membership_b")
    metrics = list(metric_columns or descriptors.select_dtypes(include=[np.number]).columns)
    if not metrics or bootstrap_replicates <= 0 or permutation_replicates <= 0:
        raise ValueError("metrics and positive inference replicate counts are required")
    missing = sorted(set(metrics).difference(descriptors.columns))
    if missing:
        raise ValueError(f"structural metrics are missing: {missing}")
    labels = np.select(
        [left & ~right, right & ~left, left & right],
        ["a_only", "b_only", "both"],
        default="neither",
    )
    rows: list[dict[str, Any]] = []
    contrast_row_indices: list[int] = []
    for metric_index, metric in enumerate(metrics):
        values = pd.to_numeric(descriptors[metric], errors="coerce").to_numpy(dtype=float)
        for group in ("a_only", "b_only", "both", "neither"):
            selected = values[(labels == group) & np.isfinite(values)]
            rows.append(
                {
                    "metric": metric,
                    "record_type": "group_summary",
                    "group": group,
                    "sample_count": len(selected),
                    "mean": float(selected.mean()) if len(selected) else np.nan,
                    "median": float(np.median(selected)) if len(selected) else np.nan,
                    "a_only_minus_b_only": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "permutation_p_value_two_sided": np.nan,
                    "q_value_two_sided": np.nan,
                }
            )
        a_values = values[(labels == "a_only") & np.isfinite(values)]
        b_values = values[(labels == "b_only") & np.isfinite(values)]
        if len(a_values) < 2 or len(b_values) < 2:
            raise ValueError(f"exclusive structural groups are too small for {metric}")
        observed = float(a_values.mean() - b_values.mean())
        rng = np.random.default_rng(seed + metric_index)
        bootstrap = np.empty(bootstrap_replicates, dtype=float)
        for replicate in range(bootstrap_replicates):
            bootstrap[replicate] = (
                rng.choice(a_values, len(a_values), replace=True).mean()
                - rng.choice(b_values, len(b_values), replace=True).mean()
            )
        pooled = np.concatenate([a_values, b_values])
        permutation = np.empty(permutation_replicates, dtype=float)
        for replicate in range(permutation_replicates):
            shuffled = rng.permutation(pooled)
            permutation[replicate] = (
                shuffled[: len(a_values)].mean() - shuffled[len(a_values) :].mean()
            )
        rows.append(
            {
                "metric": metric,
                "record_type": "exclusive_contrast",
                "group": "a_only_vs_b_only",
                "sample_count": len(a_values) + len(b_values),
                "mean": np.nan,
                "median": np.nan,
                "a_only_minus_b_only": observed,
                "ci_low": float(np.quantile(bootstrap, 0.025)),
                "ci_high": float(np.quantile(bootstrap, 0.975)),
                "permutation_p_value_two_sided": float(
                    (1 + np.sum(np.abs(permutation) >= abs(observed)))
                    / (permutation_replicates + 1)
                ),
                "q_value_two_sided": np.nan,
            }
        )
        contrast_row_indices.append(len(rows) - 1)
    result = pd.DataFrame.from_records(rows)
    pvalues = result.loc[contrast_row_indices, "permutation_p_value_two_sided"].to_numpy()
    result.loc[contrast_row_indices, "q_value_two_sided"] = benjamini_hochberg(pvalues)
    return result

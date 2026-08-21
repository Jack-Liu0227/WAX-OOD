"""Dataset-agnostic chemical-composition summaries and paired inference.

All functions operate on an already aligned sample-by-element composition matrix.
Rows are normalized to atomic fractions after strict finite/non-negative validation.
No task names, dataset paths, or material-specific thresholds are encoded here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_SEED = 314159
_EPSILON = np.finfo(float).eps


@dataclass(frozen=True)
class ChemistryTables:
    """Tables produced by :func:`analyze_composition_groups`."""

    diversity_summary: pd.DataFrame
    element_frequency: pd.DataFrame
    element_enrichment: pd.DataFrame
    chemical_system_frequency: pd.DataFrame
    per_material: pd.DataFrame


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values, preserving missing entries."""

    values = np.asarray(pvalues, dtype=float)
    adjusted = np.full(values.shape, np.nan, dtype=float)
    valid = np.flatnonzero(np.isfinite(values))
    if not len(valid):
        return adjusted
    order = valid[np.argsort(values[valid], kind="stable")]
    ranked = values[order] * len(order) / np.arange(1, len(order) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.clip(ranked, 0.0, 1.0)
    return adjusted


def _validated_composition(
    composition: pd.DataFrame,
    sample_ids: Sequence[object] | None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not isinstance(composition, pd.DataFrame):
        raise TypeError("composition must be a pandas DataFrame")
    if composition.empty or not len(composition.columns):
        raise ValueError("composition must contain at least one sample and one element")
    if composition.columns.has_duplicates:
        raise ValueError("composition element names must be unique")
    elements = [str(column) for column in composition.columns]
    if any(not element for element in elements) or len(set(elements)) != len(elements):
        raise ValueError("composition element names must be unique, non-empty strings")
    try:
        values = composition.to_numpy(dtype=float, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError("composition must contain numeric atomic amounts") from exc
    if not np.isfinite(values).all():
        raise ValueError("composition contains non-finite values")
    if np.any(values < 0.0):
        raise ValueError("composition contains negative atomic amounts")
    totals = values.sum(axis=1)
    if np.any(totals <= 0.0):
        raise ValueError("each composition row must have a positive atomic total")
    values /= totals[:, None]

    if sample_ids is None:
        ids = composition.index.to_numpy(copy=True)
    else:
        ids = np.asarray(list(sample_ids), dtype=object)
    if len(ids) != len(values):
        raise ValueError("sample_ids length must match composition rows")
    if pd.isna(ids).any():
        raise ValueError("sample_ids must not contain missing values")
    if pd.Index(ids).has_duplicates:
        raise ValueError("sample_ids must be unique")
    return values, ids, elements


def _validated_membership(membership: Sequence[bool], sample_count: int) -> np.ndarray:
    values = np.asarray(membership)
    if values.ndim != 1 or len(values) != sample_count:
        raise ValueError("high_membership must be one-dimensional and match composition rows")
    if values.dtype.kind != "b":
        if values.dtype.kind not in "iu" or not np.isin(values, [0, 1]).all():
            raise ValueError("high_membership must contain only boolean values")
    mask = values.astype(bool, copy=False)
    if mask.sum() < 2 or (~mask).sum() < 2:
        raise ValueError("high and complement groups must each contain at least two samples")
    return mask


def _validated_targets(targets: Sequence[float], sample_count: int, name: str) -> np.ndarray:
    values = np.asarray(targets, dtype=float)
    if values.ndim != 1 or len(values) != sample_count:
        raise ValueError(f"{name} must be one-dimensional and match composition rows")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values")
    return values


def _entropy(probabilities: np.ndarray) -> float:
    positive = probabilities[probabilities > 0.0]
    return float(-np.sum(positive * np.log(positive)))


def _material_properties(
    values: np.ndarray,
    elements: Sequence[str],
    presence_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    presence = values > presence_tolerance
    richness = presence.sum(axis=1).astype(int)
    logs = np.zeros_like(values)
    np.log(values, out=logs, where=values > 0.0)
    entropy = -np.sum(values * logs, axis=1)
    effective = np.exp(entropy)
    systems = np.asarray(
        [";".join(element for element, flag in zip(elements, row, strict=True) if flag) for row in presence],
        dtype=object,
    )
    return presence, richness, entropy, effective, systems


def _draw_pair_indices(
    sample_count: int,
    max_pair_draws: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, str]:
    if max_pair_draws <= 0:
        raise ValueError("max_pair_draws must be positive")
    total_pairs = sample_count * (sample_count - 1) // 2
    if total_pairs <= max_pair_draws:
        first = np.repeat(np.arange(sample_count - 1), np.arange(sample_count - 1, 0, -1))
        second = np.concatenate([np.arange(index + 1, sample_count) for index in range(sample_count - 1)])
        return first, second, "exact"
    first = rng.integers(0, sample_count, size=max_pair_draws)
    second = rng.integers(0, sample_count - 1, size=max_pair_draws)
    second += second >= first
    return first, second, "monte_carlo"


def _pair_distances(
    values: np.ndarray,
    presence: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    *,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    bray = np.empty(len(first), dtype=float)
    jaccard = np.empty(len(first), dtype=float)
    for start in range(0, len(first), chunk_size):
        stop = min(start + chunk_size, len(first))
        left = values[first[start:stop]]
        right = values[second[start:stop]]
        denominator = np.sum(left + right, axis=1)
        bray[start:stop] = np.divide(
            np.sum(np.abs(left - right), axis=1),
            denominator,
            out=np.zeros(stop - start, dtype=float),
            where=denominator > 0.0,
        )
        left_present = presence[first[start:stop]]
        right_present = presence[second[start:stop]]
        union = np.logical_or(left_present, right_present).sum(axis=1)
        jaccard[start:stop] = np.divide(
            np.logical_xor(left_present, right_present).sum(axis=1),
            union,
            out=np.zeros(stop - start, dtype=float),
            where=union > 0,
        )
    return bray, jaccard


def _pairwise_dispersion(
    values: np.ndarray,
    presence: np.ndarray,
    max_pair_draws: int,
    rng: np.random.Generator,
) -> tuple[float, float, int, str]:
    first, second, method = _draw_pair_indices(len(values), max_pair_draws, rng)
    bray, jaccard = _pair_distances(values, presence, first, second)
    return float(bray.mean()), float(jaccard.mean()), len(first), method


def _group_metrics(
    values: np.ndarray,
    presence: np.ndarray,
    richness: np.ndarray,
    material_entropy: np.ndarray,
    material_effective: np.ndarray,
    systems: np.ndarray,
    max_pair_draws: int,
    rng: np.random.Generator,
) -> dict[str, float | int | str]:
    pooled = values.mean(axis=0)
    pooled_entropy = _entropy(pooled)
    _, counts = np.unique(systems, return_counts=True)
    system_probabilities = counts / counts.sum()
    system_entropy = _entropy(system_probabilities)
    ordered = np.sort(system_probabilities)[::-1]
    bray, jaccard, pair_count, pair_method = _pairwise_dispersion(
        values, presence, max_pair_draws, rng
    )
    return {
        "sample_count": len(values),
        "pooled_element_entropy": pooled_entropy,
        "effective_elements": float(np.exp(pooled_entropy)),
        "mean_material_entropy": float(material_entropy.mean()),
        "sd_material_entropy": float(material_entropy.std(ddof=1)),
        "mean_material_effective_elements": float(material_effective.mean()),
        "mean_element_richness": float(richness.mean()),
        "sd_element_richness": float(richness.std(ddof=1)),
        "unique_chemical_systems": len(counts),
        "chemical_system_entropy": system_entropy,
        "effective_chemical_systems": float(np.exp(system_entropy)),
        "chemical_system_hhi": float(np.sum(system_probabilities**2)),
        "top1_system_coverage": float(ordered[:1].sum()),
        "top5_system_coverage": float(ordered[:5].sum()),
        "bray_curtis_dispersion": bray,
        "jaccard_dispersion": jaccard,
        "dispersion_pair_count": pair_count,
        "dispersion_method": pair_method,
    }


def _element_frequency(
    values: np.ndarray,
    presence: np.ndarray,
    elements: Sequence[str],
    mask: np.ndarray,
    group: str,
) -> pd.DataFrame:
    selected = values[mask]
    selected_presence = presence[mask]
    occurrences = selected_presence.sum(axis=0)
    atomic_sum = selected.sum(axis=0)
    return pd.DataFrame(
        {
            "group": group,
            "element": elements,
            "sample_count": len(selected),
            "occurrence_count": occurrences,
            "occurrence_frequency": occurrences / len(selected),
            "atomic_share_sum": atomic_sum,
            "mean_atomic_share": atomic_sum / len(selected),
            "pooled_atomic_fraction": atomic_sum / atomic_sum.sum(),
        }
    )


def _element_enrichment(
    values: np.ndarray,
    presence: np.ndarray,
    elements: Sequence[str],
    high_mask: np.ndarray,
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    complement_mask = ~high_mask
    for column, element in enumerate(elements):
        high_present = int(presence[high_mask, column].sum())
        complement_present = int(presence[complement_mask, column].sum())
        table = np.asarray(
            [
                [high_present, int(high_mask.sum()) - high_present],
                [complement_present, int(complement_mask.sum()) - complement_present],
            ]
        )
        fisher = stats.fisher_exact(table, alternative="two-sided")
        corrected_odds_ratio = (
            (table[0, 0] + 0.5)
            * (table[1, 1] + 0.5)
            / ((table[0, 1] + 0.5) * (table[1, 0] + 0.5))
        )
        high_values = values[high_mask, column]
        complement_values = values[complement_mask, column]
        mann_whitney = stats.mannwhitneyu(
            high_values, complement_values, alternative="two-sided", method="asymptotic"
        )
        high_occurrence = high_present / high_mask.sum()
        complement_occurrence = complement_present / complement_mask.sum()
        high_share = float(high_values.mean())
        complement_share = float(complement_values.mean())
        rows.append(
            {
                "element": element,
                "high_sample_count": int(high_mask.sum()),
                "complement_sample_count": int(complement_mask.sum()),
                "high_occurrence_frequency": high_occurrence,
                "complement_occurrence_frequency": complement_occurrence,
                "occurrence_frequency_difference": high_occurrence - complement_occurrence,
                "occurrence_frequency_ratio": high_occurrence / max(complement_occurrence, _EPSILON),
                "occurrence_odds_ratio": float(corrected_odds_ratio),
                "occurrence_odds_ratio_correction": "Haldane-Anscombe 0.5",
                "occurrence_p_value": float(fisher.pvalue),
                "high_mean_atomic_share": high_share,
                "complement_mean_atomic_share": complement_share,
                "atomic_share_difference": high_share - complement_share,
                "atomic_share_ratio": high_share / max(complement_share, _EPSILON),
                "atomic_share_p_value": float(mann_whitney.pvalue),
            }
        )
    output = pd.DataFrame(rows)
    output["occurrence_q_value"] = benjamini_hochberg(output["occurrence_p_value"])
    output["atomic_share_q_value"] = benjamini_hochberg(output["atomic_share_p_value"])
    return output.sort_values(
        ["occurrence_q_value", "atomic_share_q_value", "element"], kind="stable"
    ).reset_index(drop=True)


def _chemical_system_frequency(
    systems: np.ndarray, mask: np.ndarray, group: str
) -> pd.DataFrame:
    labels, counts = np.unique(systems[mask], return_counts=True)
    output = pd.DataFrame(
        {
            "group": group,
            "chemical_system": labels,
            "count": counts,
            "frequency": counts / counts.sum(),
        }
    )
    output = output.sort_values(
        ["count", "chemical_system"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    output["rank"] = np.arange(1, len(output) + 1)
    return output


def analyze_composition_groups(
    composition: pd.DataFrame,
    high_membership: Sequence[bool],
    *,
    sample_ids: Sequence[object] | None = None,
    high_label: str = "high",
    complement_label: str = "complement",
    presence_tolerance: float = 1e-12,
    max_pair_draws: int = 100_000,
    seed: int = DEFAULT_SEED,
) -> ChemistryTables:
    """Summarize high and complement composition groups.

    Large-group dispersion is a deterministic Monte Carlo estimate based on at most
    ``max_pair_draws`` pairs. Small groups use every unordered pair exactly.
    """

    if presence_tolerance < 0.0:
        raise ValueError("presence_tolerance must be non-negative")
    if not high_label or not complement_label or high_label == complement_label:
        raise ValueError("group labels must be distinct, non-empty strings")
    values, ids, elements = _validated_composition(composition, sample_ids)
    high_mask = _validated_membership(high_membership, len(values))
    presence, richness, material_entropy, material_effective, systems = _material_properties(
        values, elements, presence_tolerance
    )
    rng = np.random.default_rng(seed)
    group_specs = [(high_label, high_mask), (complement_label, ~high_mask)]
    summary_rows: list[dict[str, object]] = []
    frequency_frames: list[pd.DataFrame] = []
    system_frames: list[pd.DataFrame] = []
    for label, mask in group_specs:
        summary_rows.append(
            {
                "group": label,
                **_group_metrics(
                    values[mask],
                    presence[mask],
                    richness[mask],
                    material_entropy[mask],
                    material_effective[mask],
                    systems[mask],
                    max_pair_draws,
                    rng,
                ),
            }
        )
        frequency_frames.append(_element_frequency(values, presence, elements, mask, label))
        system_frames.append(_chemical_system_frequency(systems, mask, label))

    labels = np.where(high_mask, high_label, complement_label)
    per_material = pd.DataFrame(
        {
            "sample_id": ids,
            "group": labels,
            "material_entropy": material_entropy,
            "material_effective_elements": material_effective,
            "element_richness": richness,
            "chemical_system": systems,
        }
    )
    return ChemistryTables(
        diversity_summary=pd.DataFrame(summary_rows),
        element_frequency=pd.concat(frequency_frames, ignore_index=True),
        element_enrichment=_element_enrichment(values, presence, elements, high_mask),
        chemical_system_frequency=pd.concat(system_frames, ignore_index=True),
        per_material=per_material,
    )


_INFERENCE_METRICS = (
    "pooled_element_entropy",
    "effective_elements",
    "mean_material_entropy",
    "mean_element_richness",
    "chemical_system_entropy",
    "effective_chemical_systems",
    "chemical_system_hhi",
    "top1_system_coverage",
    "top5_system_coverage",
    "bray_curtis_dispersion",
    "jaccard_dispersion",
)


def _top_membership(targets: np.ndarray, high_fraction: float) -> np.ndarray:
    if not 0.0 < high_fraction < 1.0:
        raise ValueError("high_fraction must lie strictly between zero and one")
    high_count = int(np.floor(len(targets) * high_fraction))
    if high_count < 2 or len(targets) - high_count < 2:
        raise ValueError("high_fraction must produce at least two high and complement samples")
    order = np.argsort(-targets, kind="stable")
    membership = np.zeros(len(targets), dtype=bool)
    membership[order[:high_count]] = True
    return membership


def _inference_context(
    composition: pd.DataFrame,
    targets_a: Sequence[float],
    targets_b: Sequence[float],
    sample_ids: Sequence[object] | None,
    presence_tolerance: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    values, _, elements = _validated_composition(composition, sample_ids)
    target_a = _validated_targets(targets_a, len(values), "targets_a")
    target_b = _validated_targets(targets_b, len(values), "targets_b")
    presence, richness, material_entropy, material_effective, systems = _material_properties(
        values, elements, presence_tolerance
    )
    return (
        values,
        target_a,
        target_b,
        presence,
        richness,
        material_entropy,
        material_effective,
        systems,
    )


def _subset_metric_vector(
    values: np.ndarray,
    presence: np.ndarray,
    richness: np.ndarray,
    material_entropy: np.ndarray,
    material_effective: np.ndarray,
    systems: np.ndarray,
    indices: np.ndarray,
    pair_draws: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    metrics = _group_metrics(
        values[indices],
        presence[indices],
        richness[indices],
        material_entropy[indices],
        material_effective[indices],
        systems[indices],
        pair_draws,
        rng,
    )
    return {metric: float(metrics[metric]) for metric in _INFERENCE_METRICS}


def paired_bootstrap(
    composition: pd.DataFrame,
    targets_a: Sequence[float],
    targets_b: Sequence[float],
    *,
    sample_ids: Sequence[object] | None = None,
    high_membership_a: Sequence[bool] | None = None,
    high_membership_b: Sequence[bool] | None = None,
    high_fraction: float = 0.2,
    replicates: int = 2_000,
    seed: int = DEFAULT_SEED,
    presence_tolerance: float = 1e-12,
    pair_draws: int = 512,
    label_a: str = "a",
    label_b: str = "b",
) -> pd.DataFrame:
    """Paired row bootstrap CIs for high-A minus high-B chemistry metrics.

    Shared rows and both targets are resampled together. High sets are reselected
    inside every replicate, preserving the paired target relationship.
    """

    if replicates <= 0:
        raise ValueError("replicates must be positive")
    if pair_draws <= 0:
        raise ValueError("pair_draws must be positive")
    context = _inference_context(
        composition, targets_a, targets_b, sample_ids, presence_tolerance
    )
    values, target_a, target_b, presence, richness, entropy, effective, systems = context
    observed_a = (
        _top_membership(target_a, high_fraction)
        if high_membership_a is None
        else _validated_membership(high_membership_a, len(values))
    )
    observed_b = (
        _top_membership(target_b, high_fraction)
        if high_membership_b is None
        else _validated_membership(high_membership_b, len(values))
    )
    rng = np.random.default_rng(seed)
    estimate_a = _subset_metric_vector(
        values, presence, richness, entropy, effective, systems, np.flatnonzero(observed_a), pair_draws, rng
    )
    estimate_b = _subset_metric_vector(
        values, presence, richness, entropy, effective, systems, np.flatnonzero(observed_b), pair_draws, rng
    )
    draws = {metric: np.empty(replicates, dtype=float) for metric in _INFERENCE_METRICS}
    sample_count = len(values)
    for replicate in range(replicates):
        sampled = rng.integers(0, sample_count, size=sample_count)
        selected_a = sampled[_top_membership(target_a[sampled], high_fraction)]
        selected_b = sampled[_top_membership(target_b[sampled], high_fraction)]
        metrics_a = _subset_metric_vector(
            values, presence, richness, entropy, effective, systems, selected_a, pair_draws, rng
        )
        metrics_b = _subset_metric_vector(
            values, presence, richness, entropy, effective, systems, selected_b, pair_draws, rng
        )
        for metric in _INFERENCE_METRICS:
            draws[metric][replicate] = metrics_a[metric] - metrics_b[metric]

    rows: list[dict[str, object]] = []
    for metric in _INFERENCE_METRICS:
        differences = draws[metric]
        rows.append(
            {
                "metric": metric,
                "label_a": label_a,
                "label_b": label_b,
                "estimate_a": estimate_a[metric],
                "estimate_b": estimate_b[metric],
                "difference_a_minus_b": estimate_a[metric] - estimate_b[metric],
                "bootstrap_mean_difference": float(differences.mean()),
                "bootstrap_sd_difference": float(differences.std(ddof=1)),
                "ci_low": float(np.quantile(differences, 0.025)),
                "ci_high": float(np.quantile(differences, 0.975)),
                "replicates": replicates,
                "seed": seed,
                "high_fraction": high_fraction,
                "pair_draws_per_group": pair_draws,
            }
        )
    return pd.DataFrame(rows)


def _metric_vector_with_pair_pool(
    values: np.ndarray,
    richness: np.ndarray,
    material_entropy: np.ndarray,
    system_codes: np.ndarray,
    membership: np.ndarray,
    pair_first: np.ndarray,
    pair_second: np.ndarray,
    pair_bray: np.ndarray,
    pair_jaccard: np.ndarray,
) -> dict[str, float]:
    selected = np.flatnonzero(membership)
    pooled = values[selected].mean(axis=0)
    system_counts = np.bincount(system_codes[selected])
    system_counts = system_counts[system_counts > 0]
    system_probabilities = system_counts / system_counts.sum()
    ordered = np.sort(system_probabilities)[::-1]
    eligible_pairs = membership[pair_first] & membership[pair_second]
    if not eligible_pairs.any():
        raise ValueError("pair pool contains no within-group pairs; increase pair_pool_draws")
    pooled_entropy = _entropy(pooled)
    system_entropy = _entropy(system_probabilities)
    return {
        "pooled_element_entropy": pooled_entropy,
        "effective_elements": float(np.exp(pooled_entropy)),
        "mean_material_entropy": float(material_entropy[selected].mean()),
        "mean_element_richness": float(richness[selected].mean()),
        "chemical_system_entropy": system_entropy,
        "effective_chemical_systems": float(np.exp(system_entropy)),
        "chemical_system_hhi": float(np.sum(system_probabilities**2)),
        "top1_system_coverage": float(ordered[:1].sum()),
        "top5_system_coverage": float(ordered[:5].sum()),
        "bray_curtis_dispersion": float(pair_bray[eligible_pairs].mean()),
        "jaccard_dispersion": float(pair_jaccard[eligible_pairs].mean()),
    }


def paired_target_permutation(
    composition: pd.DataFrame,
    targets_a: Sequence[float],
    targets_b: Sequence[float],
    *,
    sample_ids: Sequence[object] | None = None,
    high_membership_a: Sequence[bool] | None = None,
    high_membership_b: Sequence[bool] | None = None,
    high_fraction: float = 0.2,
    permutations: int = 10_000,
    seed: int = DEFAULT_SEED,
    presence_tolerance: float = 1e-12,
    pair_pool_draws: int = 25_000,
    label_a: str = "a",
    label_b: str = "b",
) -> pd.DataFrame:
    """Joint target-pair permutation test for high-A versus high-B chemistry.

    Each permutation moves the paired ``(target_a, target_b)`` rows together relative
    to composition. This preserves both target marginals, their rank correlation, and
    high-set overlap. Pairwise distances are computed once for a deterministic global
    pair pool, avoiding a quadratic distance matrix and repeated distance calculation.
    """

    if permutations <= 0:
        raise ValueError("permutations must be positive")
    if pair_pool_draws <= 0:
        raise ValueError("pair_pool_draws must be positive")
    context = _inference_context(
        composition, targets_a, targets_b, sample_ids, presence_tolerance
    )
    values, target_a, target_b, presence, richness, entropy, effective, systems = context
    del effective
    _, system_codes = np.unique(systems, return_inverse=True)
    membership_a = (
        _top_membership(target_a, high_fraction)
        if high_membership_a is None
        else _validated_membership(high_membership_a, len(values))
    )
    membership_b = (
        _top_membership(target_b, high_fraction)
        if high_membership_b is None
        else _validated_membership(high_membership_b, len(values))
    )
    rng = np.random.default_rng(seed)
    pair_first, pair_second, pair_method = _draw_pair_indices(
        len(values), pair_pool_draws, rng
    )
    pair_bray, pair_jaccard = _pair_distances(
        values, presence, pair_first, pair_second
    )
    estimate_a = _metric_vector_with_pair_pool(
        values,
        richness,
        entropy,
        system_codes,
        membership_a,
        pair_first,
        pair_second,
        pair_bray,
        pair_jaccard,
    )
    estimate_b = _metric_vector_with_pair_pool(
        values,
        richness,
        entropy,
        system_codes,
        membership_b,
        pair_first,
        pair_second,
        pair_bray,
        pair_jaccard,
    )
    observed = {metric: estimate_a[metric] - estimate_b[metric] for metric in _INFERENCE_METRICS}
    null = {metric: np.empty(permutations, dtype=float) for metric in _INFERENCE_METRICS}
    for draw in range(permutations):
        order = rng.permutation(len(values))
        metrics_a = _metric_vector_with_pair_pool(
            values,
            richness,
            entropy,
            system_codes,
            membership_a[order],
            pair_first,
            pair_second,
            pair_bray,
            pair_jaccard,
        )
        metrics_b = _metric_vector_with_pair_pool(
            values,
            richness,
            entropy,
            system_codes,
            membership_b[order],
            pair_first,
            pair_second,
            pair_bray,
            pair_jaccard,
        )
        for metric in _INFERENCE_METRICS:
            null[metric][draw] = metrics_a[metric] - metrics_b[metric]

    rows: list[dict[str, object]] = []
    for metric in _INFERENCE_METRICS:
        null_values = null[metric]
        p_value = (1 + np.count_nonzero(np.abs(null_values) >= abs(observed[metric]))) / (
            permutations + 1
        )
        rows.append(
            {
                "metric": metric,
                "label_a": label_a,
                "label_b": label_b,
                "estimate_a": estimate_a[metric],
                "estimate_b": estimate_b[metric],
                "difference_a_minus_b": observed[metric],
                "null_mean_difference": float(null_values.mean()),
                "null_sd_difference": float(null_values.std(ddof=1)),
                "p_value_two_sided": float(p_value),
                "permutations": permutations,
                "seed": seed,
                "high_fraction": high_fraction,
                "pair_pool_size": len(pair_first),
                "pair_pool_method": pair_method,
            }
        )
    output = pd.DataFrame(rows)
    output["q_value_two_sided"] = benjamini_hochberg(output["p_value_two_sided"])
    return output

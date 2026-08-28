"""Dataset-agnostic composition-group characterization and element inference.

The public functions accept an aligned sample-by-element matrix and explicit
membership vectors.  They do not encode task names, target names, paths,
material-family labels, or dataset-specific thresholds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from severity_map.diversity_reference import benjamini_hochberg

_EPSILON = np.finfo(float).eps


@dataclass(frozen=True, slots=True)
class CompositionGroupTables:
    """Auditable data-driven summaries for arbitrary composition groups."""

    element_frequency: pd.DataFrame
    chemical_system_frequency: pd.DataFrame
    group_summary: pd.DataFrame
    per_material: pd.DataFrame


def _validated_composition(
    composition: pd.DataFrame,
    sample_ids: Sequence[object] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    if not isinstance(composition, pd.DataFrame) or composition.empty:
        raise ValueError("composition must be a non-empty DataFrame")
    if composition.columns.has_duplicates:
        raise ValueError("composition feature names must be unique")
    elements = tuple(str(column).strip() for column in composition.columns)
    if any(not element for element in elements) or len(elements) != len(set(elements)):
        raise ValueError("composition feature names must be unique and non-blank")
    values = composition.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("composition values must be finite and non-negative")
    totals = values.sum(axis=1)
    if (totals <= 0).any():
        raise ValueError("each composition row must have a positive total")
    values = values / totals[:, None]
    if sample_ids is None:
        ids = composition.index.to_numpy(copy=True)
    else:
        ids = np.asarray(list(sample_ids), dtype=object)
    if len(ids) != len(values) or pd.isna(ids).any() or pd.Index(ids).has_duplicates:
        raise ValueError("sample_ids must be unique, non-missing, and match composition rows")
    return values, ids, elements


def _membership(values: Sequence[bool], sample_count: int, label: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.ndim != 1 or len(raw) != sample_count or not np.isin(raw, [0, 1, False, True]).all():
        raise ValueError(f"membership {label} must be a boolean vector matching composition rows")
    mask = raw.astype(bool)
    if not mask.any():
        raise ValueError(f"membership {label} must not be empty")
    return mask


def _system_labels(presence: np.ndarray, elements: Sequence[str]) -> np.ndarray:
    return np.asarray(
        [
            ";".join(element for element, flag in zip(elements, row, strict=True) if flag)
            for row in presence
        ],
        dtype=object,
    )


def characterize_composition_groups(
    composition: pd.DataFrame,
    groups: Mapping[str, Sequence[bool]],
    *,
    sample_ids: Sequence[object] | None = None,
    presence_tolerance: float = 1e-12,
) -> CompositionGroupTables:
    """Compute element frequencies and chemical-system rankings for explicit groups."""

    if not groups or presence_tolerance < 0:
        raise ValueError("groups are required and presence_tolerance must be non-negative")
    values, ids, elements = _validated_composition(composition, sample_ids)
    memberships = {
        str(label): _membership(raw, len(values), str(label)) for label, raw in groups.items()
    }
    if any(not label.strip() for label in memberships):
        raise ValueError("group labels must be non-blank")
    presence = values > presence_tolerance
    systems = _system_labels(presence, elements)
    element_rows: list[dict[str, Any]] = []
    system_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for group, mask in memberships.items():
        selected = values[mask]
        selected_presence = presence[mask]
        occurrences = selected_presence.sum(axis=0)
        atomic_sum = selected.sum(axis=0)
        for index, element in enumerate(elements):
            element_rows.append(
                {
                    "group": group,
                    "element": element,
                    "sample_count": int(mask.sum()),
                    "occurrence_count": int(occurrences[index]),
                    "occurrence_frequency": float(occurrences[index] / mask.sum()),
                    "mean_atomic_fraction": float(atomic_sum[index] / mask.sum()),
                    "pooled_atomic_fraction": float(atomic_sum[index] / atomic_sum.sum()),
                }
            )
        labels, counts = np.unique(systems[mask], return_counts=True)
        order = np.lexsort((labels.astype(str), -counts))
        labels = labels[order]
        counts = counts[order]
        probabilities = counts / counts.sum()
        positive = probabilities[probabilities > 0]
        entropy = float(-np.sum(positive * np.log(positive)))
        for rank, (label, count, frequency) in enumerate(
            zip(labels, counts, probabilities, strict=True), start=1
        ):
            system_rows.append(
                {
                    "group": group,
                    "chemical_system": str(label),
                    "sample_count": int(mask.sum()),
                    "count": int(count),
                    "frequency": float(frequency),
                    "rank": rank,
                }
            )
        summary_rows.append(
            {
                "group": group,
                "sample_count": int(mask.sum()),
                "unique_chemical_systems": int(len(counts)),
                "chemical_system_entropy": entropy,
                "effective_chemical_systems": float(np.exp(entropy)),
                "chemical_system_hhi": float(np.sum(probabilities**2)),
                "top1_system_coverage": float(probabilities[:1].sum()),
                "top5_system_coverage": float(probabilities[:5].sum()),
            }
        )
    per_material = pd.DataFrame(
        {
            "sample_id": ids,
            "chemical_system": systems,
            "element_richness": presence.sum(axis=1).astype(int),
        }
    )
    for group, mask in memberships.items():
        per_material[f"in_{group}"] = mask
    return CompositionGroupTables(
        element_frequency=pd.DataFrame.from_records(element_rows),
        chemical_system_frequency=pd.DataFrame.from_records(system_rows),
        group_summary=pd.DataFrame.from_records(summary_rows),
        per_material=per_material,
    )


def element_composition_contrast(
    composition: pd.DataFrame,
    membership_a: Sequence[bool],
    membership_b: Sequence[bool],
    *,
    label_a: str = "a",
    label_b: str = "b",
    require_disjoint: bool = True,
    presence_tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Test element occurrence and atomic-fraction differences between two groups.

    Fisher exact tests use element presence; Mann-Whitney tests use per-material
    atomic fractions.  Both p-value families receive independent BH-FDR correction.
    """

    values, _ids, elements = _validated_composition(composition)
    left = _membership(membership_a, len(values), label_a)
    right = _membership(membership_b, len(values), label_b)
    if require_disjoint and np.any(left & right):
        raise ValueError("inferential composition groups must be disjoint")
    if left.sum() < 2 or right.sum() < 2:
        raise ValueError("both composition contrast groups require at least two samples")
    presence = values > presence_tolerance
    rows: list[dict[str, Any]] = []
    for index, element in enumerate(elements):
        left_present = int(presence[left, index].sum())
        right_present = int(presence[right, index].sum())
        contingency = np.asarray(
            [
                [left_present, int(left.sum()) - left_present],
                [right_present, int(right.sum()) - right_present],
            ],
            dtype=int,
        )
        fisher = stats.fisher_exact(contingency, alternative="two-sided")
        corrected_odds = float(
            (contingency[0, 0] + 0.5)
            * (contingency[1, 1] + 0.5)
            / ((contingency[0, 1] + 0.5) * (contingency[1, 0] + 0.5))
        )
        left_values = values[left, index]
        right_values = values[right, index]
        mann_whitney = stats.mannwhitneyu(
            left_values,
            right_values,
            alternative="two-sided",
            method="asymptotic",
        )
        left_frequency = left_present / left.sum()
        right_frequency = right_present / right.sum()
        left_mean = float(left_values.mean())
        right_mean = float(right_values.mean())
        rows.append(
            {
                "contrast": f"{label_a}_minus_{label_b}",
                "element": element,
                "a_label": label_a,
                "b_label": label_b,
                "a_count": int(left.sum()),
                "b_count": int(right.sum()),
                "a_occurrence_frequency": float(left_frequency),
                "b_occurrence_frequency": float(right_frequency),
                "occurrence_frequency_difference": float(left_frequency - right_frequency),
                "occurrence_frequency_ratio": float(
                    left_frequency / max(right_frequency, _EPSILON)
                ),
                "occurrence_odds_ratio": corrected_odds,
                "occurrence_p_value": float(fisher.pvalue),
                "a_mean_atomic_fraction": left_mean,
                "b_mean_atomic_fraction": right_mean,
                "mean_atomic_fraction_difference": left_mean - right_mean,
                "mean_atomic_fraction_ratio": left_mean / max(right_mean, _EPSILON),
                "atomic_fraction_p_value": float(mann_whitney.pvalue),
                "groups_disjoint": bool(not np.any(left & right)),
            }
        )
    result = pd.DataFrame.from_records(rows)
    result["occurrence_q_value"] = benjamini_hochberg(result["occurrence_p_value"])
    result["atomic_fraction_q_value"] = benjamini_hochberg(
        result["atomic_fraction_p_value"]
    )
    return result.sort_values(
        ["occurrence_q_value", "atomic_fraction_q_value", "element"],
        kind="stable",
    ).reset_index(drop=True)


def element_enrichment_vs_complement(
    composition: pd.DataFrame,
    groups: Mapping[str, Sequence[bool]],
    *,
    presence_tolerance: float = 1e-12,
) -> pd.DataFrame:
    """Test each configured group against its disjoint database complement."""

    values, _ids, _elements = _validated_composition(composition)
    frames: list[pd.DataFrame] = []
    for label, raw in groups.items():
        membership = _membership(raw, len(values), str(label))
        if membership.sum() >= len(values) - 1:
            raise ValueError(f"group {label} leaves too few complement samples")
        frames.append(
            element_composition_contrast(
                composition,
                membership,
                ~membership,
                label_a=str(label),
                label_b="complement",
                require_disjoint=True,
                presence_tolerance=presence_tolerance,
            )
        )
    return pd.concat(frames, ignore_index=True)


def assess_directional_concentration(
    exclusive_diversity: pd.DataFrame,
    *,
    entropy_metric: str = "chemical_system_entropy",
    dispersion_metric: str = "bray_curtis_dispersion",
    difference_column: str = "difference_a_only_minus_b_only",
    q_column: str = "q_value_two_sided",
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Assess the preregistered claim that group A is more concentrated than B."""

    required = {"metric", difference_column, q_column}
    missing = sorted(required.difference(exclusive_diversity.columns))
    if missing or not 0 < alpha < 1:
        raise ValueError(f"exclusive diversity is missing {missing} or alpha is invalid")
    criteria: list[dict[str, Any]] = []
    for metric in (entropy_metric, dispersion_metric):
        rows = exclusive_diversity[exclusive_diversity["metric"].astype(str).eq(metric)]
        if len(rows) != 1:
            raise ValueError(f"exclusive diversity requires exactly one row for {metric}")
        difference = float(rows[difference_column].iloc[0])
        q_value = float(rows[q_column].iloc[0])
        if not np.isfinite(difference) or not np.isfinite(q_value):
            raise ValueError(f"exclusive diversity contains non-finite values for {metric}")
        passed = difference < 0 and q_value <= alpha
        criteria.append(
            {
                "metric": metric,
                "expected_direction": "a_only_less_than_b_only",
                "difference_a_only_minus_b_only": difference,
                "q_value_two_sided": q_value,
                "alpha": alpha,
                "criterion_passed": passed,
            }
        )
    supported = all(bool(row["criterion_passed"]) for row in criteria)
    return {
        "claim": "group_a_more_concentrated_than_group_b",
        "status": "supported" if supported else "not_supported",
        "supported": supported,
        "criteria": criteria,
        "note": (
            "Both directionally negative, FDR-significant exclusive contrasts are required; "
            "concentration relative to the complete database is insufficient."
        ),
    }

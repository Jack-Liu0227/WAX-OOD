"""Sample-by-feature views of a fitted WaX transport result."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .result import WaxResult


Side = Literal["source", "target"]


@dataclass(frozen=True)
class DecompositionTables:
    """Labeled set, group, feature, and sample views of one WaX result."""

    set_level: pd.DataFrame
    group_level: pd.DataFrame
    feature_level: pd.DataFrame
    sample_level: pd.DataFrame
    checks: Mapping[str, float]


def decompose(
    result: WaxResult,
    *,
    feature_groups: Mapping[str, Sequence[str]] | None = None,
    sample_groups: Mapping[str, Sequence[str]] | None = None,
) -> DecompositionTables:
    """Return all public decomposition levels for a fitted result."""

    feature = result.to_frame("features").copy()
    feature.index.name = "feature"
    feature_level = feature.reset_index()
    feature_level["level"] = "feature"

    target = result.to_frame("target").copy()
    target.index.name = "sample_id"
    target_level = target.reset_index()
    target_level["side"] = "target"
    source = result.to_frame("source").copy()
    source.index.name = "sample_id"
    source_level = source.reset_index()
    source_level["side"] = "source"
    sample_level = pd.concat([source_level, target_level], ignore_index=True, sort=False)

    set_level = pd.DataFrame(
        [{"level": "set", "name": "source_to_target", "distance": float(result.distance)}]
    )

    group_rows: list[dict[str, object]] = []
    if feature_groups is None:
        group_rows.append(
            {"level": "group", "name": "all_features", "distance": float(result.distance)}
        )
    else:
        seen: set[str] = set()
        for name, columns in feature_groups.items():
            names = [str(column) for column in columns]
            if not names:
                raise ValueError(f"feature group {name!r} is empty")
            unknown = [column for column in names if column not in result.feature_relevance.index]
            if unknown:
                raise KeyError(f"feature group {name!r} contains unknown features: {unknown}")
            duplicate = seen.intersection(names)
            if duplicate:
                raise ValueError(f"feature groups overlap: {sorted(duplicate)}")
            seen.update(names)
            group_rows.append(
                {
                    "level": "group",
                    "name": str(name),
                    "distance": float(result.feature_relevance.loc[names].sum()),
                    "features": tuple(names),
                }
            )
        missing = [name for name in result.feature_relevance.index if str(name) not in seen]
        if missing:
            group_rows.append(
                {
                    "level": "group",
                    "name": "unassigned",
                    "distance": float(result.feature_relevance.loc[missing].sum()),
                    "features": tuple(str(name) for name in missing),
                }
            )
    group_level = pd.DataFrame(group_rows)

    if sample_groups is not None:
        target_values = result.target_relevance
        available = {str(index): index for index in target_values.index}
        grouped_rows: list[dict[str, object]] = []
        seen_samples: set[str] = set()
        for name, sample_ids in sample_groups.items():
            ids = [str(sample_id) for sample_id in sample_ids]
            if not ids:
                raise ValueError(f"sample group {name!r} is empty")
            unknown = [sample_id for sample_id in ids if sample_id not in available]
            if unknown:
                raise KeyError(f"sample group {name!r} contains unknown samples: {unknown}")
            duplicate = seen_samples.intersection(ids)
            if duplicate:
                raise ValueError(f"sample groups overlap: {sorted(duplicate)}")
            seen_samples.update(ids)
            selected = target_values.loc[[available[sample_id] for sample_id in ids]]
            grouped_rows.append(
                {
                    "level": "sample_group",
                    "name": str(name),
                    "distance": float(selected.sum()),
                    "samples": tuple(ids),
                }
            )
        if grouped_rows:
            sample_level = pd.concat(
                [sample_level, pd.DataFrame(grouped_rows)], ignore_index=True, sort=False
            )

    feature_total = float(feature_level["relevance"].sum())
    target_total = float(target["relevance"].sum())
    group_total = float(group_level["distance"].sum())
    checks = {
        "feature_to_set": feature_total - float(result.distance),
        "target_samples_to_set": target_total - float(result.distance),
        "groups_to_set": group_total - float(result.distance),
    }
    if any(abs(value) > 1e-8 for value in checks.values()):
        raise ValueError(f"WaX decomposition does not conserve the set distance: {checks}")
    return DecompositionTables(set_level, group_level, feature_level, sample_level, checks)


def merge_group_results(
    group_results: Mapping[str, WaxResult],
    *,
    set_name: str = "merged",
) -> pd.DataFrame:
    """Merge independent subset-pair results into one group/set table."""

    if not group_results:
        raise ValueError("at least one group result is required")
    rows = [
        {"level": "group", "name": str(name), "distance": float(result.distance)}
        for name, result in group_results.items()
    ]
    rows.append(
        {
            "level": "set",
            "name": str(set_name),
            "distance": float(sum(row["distance"] for row in rows)),
        }
    )
    return pd.DataFrame(rows)


def _validate_side(side: str) -> Side:
    if side not in {"source", "target"}:
        raise ValueError("side must be 'source' or 'target'")
    return side


def sample_feature_relevance(result: WaxResult, side: Side = "target") -> pd.DataFrame:
    """Allocate WaX pair relevance to every sample and feature.

    Pair relevance is divided using the same beta-norm feature shares used by
    WaX relevance propagation. Aggregating the returned frame over features
    recovers sample relevance; aggregating over samples recovers feature
    relevance.
    """

    selected_side = _validate_side(side)
    source = result._source_scaled
    target = result._target_scaled
    pair_relevance = np.asarray(result.pair_relevance, dtype=float)
    beta = float(result.metadata.get("attribution", {}).get("beta", result._ot_config.q))

    denominator = np.zeros_like(pair_relevance, dtype=float)
    for feature_index in range(source.shape[1]):
        delta = np.abs(
            source[:, feature_index, None] - target[None, :, feature_index]
        )
        denominator += delta**beta

    sample_count = source.shape[0] if selected_side == "source" else target.shape[0]
    relevance = np.zeros((sample_count, source.shape[1]), dtype=float)
    valid_pairs = denominator > np.finfo(float).eps
    for feature_index in range(source.shape[1]):
        delta = np.abs(
            source[:, feature_index, None] - target[None, :, feature_index]
        )
        feature_share = np.divide(
            delta**beta,
            denominator,
            out=np.zeros_like(denominator),
            where=valid_pairs,
        )
        pair_feature = pair_relevance * feature_share
        axis = 1 if selected_side == "source" else 0
        relevance[:, feature_index] = pair_feature.sum(axis=axis)

    relevance[np.abs(relevance) < 1e-14] = 0.0
    index = result.source_relevance.index if selected_side == "source" else result.target_relevance.index
    return pd.DataFrame(
        relevance,
        index=index.copy(),
        columns=pd.Index(result._feature_names, name="feature"),
    )


def matched_feature_values(result: WaxResult, side: Side = "target") -> pd.DataFrame:
    """Return coupling-conditional opposite-domain means in scaled feature space."""

    selected_side = _validate_side(side)
    coupling = np.asarray(result.coupling, dtype=float)
    if selected_side == "source":
        mass = np.asarray(result.source_weights, dtype=float)
        numerator = coupling @ result._target_scaled
        index = result.source_relevance.index
    else:
        mass = np.asarray(result.target_weights, dtype=float)
        numerator = coupling.T @ result._source_scaled
        index = result.target_relevance.index

    matched = np.divide(
        numerator,
        mass[:, None],
        out=np.full_like(numerator, np.nan, dtype=float),
        where=mass[:, None] > np.finfo(float).eps,
    )
    return pd.DataFrame(
        matched,
        index=index.copy(),
        columns=pd.Index(result._feature_names, name="feature"),
    )


__all__ = [
    "DecompositionTables",
    "decompose",
    "matched_feature_values",
    "merge_group_results",
    "sample_feature_relevance",
]

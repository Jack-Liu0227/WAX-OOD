"""Data contracts for the reverse design module."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class MonotonicityDirection(str, Enum):
    """Direction of reliable monotonic behavior."""

    POSITIVE = "positive"      # Positive scaling: feature increase enhances target
    NEGATIVE = "negative"      # Negative scaling: feature increase diminishes target
    NON_MONOTONIC = "non_monotonic"  # Inconsistent or turning point behavior
    UNCERTAIN = "uncertain"    # Insufficient evidence or divergent bounds


class SlotType(str, Enum):
    """Role/Intent of a generated design candidate."""

    EXPLOITATION = "exploitation"  # Exploitation slot: confident optimization along verified axes
    EXPLORATION = "exploration"    # Probing slot: orthogonal probing on high-attribution novel axes


@dataclass(frozen=True)
class AttributionProfile:
    """WaX transport attribution results for Top n% vs Base comparison."""

    top_cutoff_value: float
    top_fraction: float
    wasserstein_distance: float
    feature_shares: Mapping[str, float]  # feature_name -> share in [0, 1]
    ranked_features: Sequence[str]       # Features sorted descending by share
    key_features: Sequence[str]          # High-contribution features passing threshold
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FeatureBehavior:
    """Evaluated behavior and reliability for one feature."""

    feature: str
    direction: MonotonicityDirection
    q10_slope: float
    q50_slope: float
    q90_slope: float
    is_supported: bool           # True if within the calibrated coverage radius
    reliable_range: tuple[float, float]  # (min, max) observed in Top n%
    attribution_share: float     # Share of transport cost carried by this feature


@dataclass(frozen=True)
class Candidate:
    """One suggested material design recipe."""

    candidate_id: str
    slot_type: SlotType
    values: Mapping[str, float]  # feature_name -> recommended value
    predicted_target: float | None = None
    predicted_uncertainty: float | None = None
    rationale: str = ""
    target_feature: str | None = None  # Non-null for probing slots (the axis being probed)
    parent_id: str | None = None       # ID of the base/parent alloy from which it stepped out


@dataclass(frozen=True)
class DesignBatch:
    """A complete batch of recommended candidates ready for wet-lab execution."""

    batch_id: str
    candidates: Sequence[Candidate]
    attribution_profile: AttributionProfile
    feature_behaviors: Mapping[str, FeatureBehavior]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dataframe(self) -> pd.DataFrame:
        """Export candidates as a clean tabular manifest."""
        rows = []
        for c in self.candidates:
            row = {
                "candidate_id": c.candidate_id,
                "slot_type": c.slot_type.value,
                "target_feature": c.target_feature or "",
                "parent_id": c.parent_id or "",
                "predicted_target": c.predicted_target,
                "predicted_uncertainty": c.predicted_uncertainty,
                "rationale": c.rationale,
            }
            row.update(c.values)
            rows.append(row)
        return pd.DataFrame(rows)

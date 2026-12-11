"""Design module: WaX attribution-guided reverse design and active probing."""

from __future__ import annotations

from .attribution import compute_top_subset_attribution
from .constraints import DesignConstraints
from .contracts import (
    AttributionProfile,
    Candidate,
    DesignBatch,
    FeatureBehavior,
    MonotonicityDirection,
    SlotType,
)
from .feedback import HypothesisAudit, audit_experimental_results, ingest_experimental_feedback
from .generator import propose_design_batch
from .monotonicity import evaluate_feature_behavior

__all__ = [
    "AttributionProfile",
    "Candidate",
    "DesignBatch",
    "DesignConstraints",
    "FeatureBehavior",
    "HypothesisAudit",
    "MonotonicityDirection",
    "SlotType",
    "audit_experimental_results",
    "compute_top_subset_attribution",
    "evaluate_feature_behavior",
    "ingest_experimental_feedback",
    "propose_design_batch",
]

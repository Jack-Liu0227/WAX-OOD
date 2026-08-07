from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd


@dataclass
class TraceArtifacts:
    """In-memory evidence describing how an OOD split was selected."""

    x_space_features: pd.DataFrame
    projection_2d: pd.DataFrame
    row_assignments: pd.DataFrame
    candidate_pool: pd.DataFrame
    selected_test_rows: pd.DataFrame
    cluster_assignments: pd.DataFrame
    density_scores: pd.DataFrame
    y_density_curve: pd.DataFrame | None = None
    neighbor_map: Dict[str, Any] | None = None
    cluster_size_table: pd.DataFrame | None = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PreparedSplit:
    """A deterministic train/test partition produced by an OOD strategy."""

    split_strategy: str
    target_col: str
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    summary: Dict[str, Any]
    train_label: str = "train"
    test_label: str = "test"
    trace: TraceArtifacts | None = None
    test_sets: Dict[str, pd.DataFrame] = field(default_factory=dict)


@dataclass
class PreparedFold:
    """One fold from a multi-fold OOD or baseline strategy."""

    fold_index: int
    held_out_cluster_id: int
    split: PreparedSplit
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class XSpaceContext:
    feature_names: List[str]
    feature_roles: Dict[str, str]
    excluded_property_columns: List[str]
    feature_policy: str
    scaled_features: pd.DataFrame
    matrix: np.ndarray
    projection: pd.DataFrame
    row_id_to_index: Dict[int, int]
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DensityContext:
    x_space: XSpaceContext
    density_scores: pd.DataFrame
    selection_space: str
    selection_density: np.ndarray
    selection_bandwidth: float
    x_density_bandwidth: float
    y_density_bandwidth: float
    y_density_curve: pd.DataFrame | None = None

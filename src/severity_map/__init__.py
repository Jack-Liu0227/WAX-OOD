"""Severity maps over native X, target Y, and historical task-level Z spaces.

``Wx`` is the WaX distance over the split's native ``x_space_feature_columns`` (no
dimensionality reduction), ``Wy`` the WaX distance over the target property alone.
Both are normalized by the same task's RandCV baseline to give ``Rx`` and ``Ry``.
"""

from __future__ import annotations

from .config import METHOD_COLORS, METHOD_ORDER, TASK_ORDER, method_for, task_id_for
from .distances import (
    SplitDistance,
    WSettings,
    split_distances,
    weighted_fold_mean,
    x_space_distance,
    y_space_distance,
    z_space_distance,
)
from .model_baselines import (
    ALL_METHODS,
    MODEL_TO_METHOD,
    build_baseline_manifest,
    family_table,
    fixed_baseline_table,
    mapping_table,
)
from .plotting import plot_by_task, plot_overview, plot_yz_by_task, plot_yz_overview
from .splits import SeveritySplit, discover_splits, load_frames
from .summary import aggregate_folds, build_severity_summary, plottable_summary, plottable_yz_summary
from .two_axis_stats import (
    load_environments,
    power_to_exclude,
    task_aggregate_bootstrap,
    task_aggregate_correlation,
    task_cluster_bootstrap,
    within_task_permutation,
)
from .workflow import SeverityMapConfig, compute_split_table, run_severity_map
from .zspace import (
    ZEmbeddingSettings,
    ZSpaceModel,
    align_z_coordinates,
    build_zspace_model,
    legacy_coordinate_path,
    load_zspace_model,
    load_zspace_models,
    rebuild_zspace_models,
    rebuild_zspace_model,
    validate_legacy_coordinates,
)

__all__ = [
    "ALL_METHODS",
    "METHOD_COLORS",
    "METHOD_ORDER",
    "MODEL_TO_METHOD",
    "TASK_ORDER",
    "SeverityMapConfig",
    "SeveritySplit",
    "SplitDistance",
    "WSettings",
    "ZEmbeddingSettings",
    "ZSpaceModel",
    "aggregate_folds",
    "build_baseline_manifest",
    "build_severity_summary",
    "family_table",
    "fixed_baseline_table",
    "load_environments",
    "mapping_table",
    "power_to_exclude",
    "compute_split_table",
    "discover_splits",
    "load_frames",
    "load_zspace_model",
    "load_zspace_models",
    "method_for",
    "plot_by_task",
    "plot_overview",
    "plot_yz_by_task",
    "plot_yz_overview",
    "plottable_summary",
    "run_severity_map",
    "rebuild_zspace_models",
    "rebuild_zspace_model",
    "build_zspace_model",
    "align_z_coordinates",
    "legacy_coordinate_path",
    "validate_legacy_coordinates",
    "split_distances",
    "task_aggregate_bootstrap",
    "task_aggregate_correlation",
    "task_cluster_bootstrap",
    "task_id_for",
    "weighted_fold_mean",
    "within_task_permutation",
    "x_space_distance",
    "y_space_distance",
    "z_space_distance",
    "plottable_yz_summary",
]

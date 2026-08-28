"""Severity maps over native X, target Y, and historical task-level Z spaces.

``Wx`` is the WaX distance over the split's native ``x_space_feature_columns`` (no
dimensionality reduction), ``Wy`` the WaX distance over the target property alone.
Both are normalized by the same task's RandCV baseline to give ``Rx`` and ``Ry``.
"""

from __future__ import annotations

from .composition_characterization import (
    CompositionGroupTables,
    assess_directional_concentration,
    characterize_composition_groups,
    element_composition_contrast,
    element_enrichment_vs_complement,
)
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
from .diversity_reference import (
    DiversityReferenceResult,
    database_null_diversity,
    exclusive_composition_contrasts,
    overlap_aware_structural_contrasts,
    overlap_memberships,
    tail_membership,
    tail_sensitivity_membership,
)
from .feature_audit import FeatureAuditResult, export_feature_audit
from .model_partitioning import (
    ModelPartitionDestination,
    PartitionedModelEvaluation,
    load_partitioned_model_evaluation,
    partition_model_evaluation,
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
from .representation_model_evaluation import (
    EvaluationFold,
    ModelEvaluationResult,
    NestedEvaluationSettings,
    build_performance_correlation_table,
    evaluate_model_folds,
    evaluate_nested_model_folds,
    paired_prediction_statistics,
    validate_paired_predictions,
)
from .representation_profiles import (
    RepresentationProfileSpec,
    build_fold_severity_table,
    compose_representation_profile,
    normalize_fold_distances,
    validate_profile_pair,
)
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
    "CompositionGroupTables",
    "DiversityReferenceResult",
    "EvaluationFold",
    "FeatureAuditResult",
    "METHOD_COLORS",
    "METHOD_ORDER",
    "MODEL_TO_METHOD",
    "ModelEvaluationResult",
    "ModelPartitionDestination",
    "NestedEvaluationSettings",
    "PartitionedModelEvaluation",
    "TASK_ORDER",
    "RepresentationProfileSpec",
    "SeverityMapConfig",
    "SeveritySplit",
    "SplitDistance",
    "WSettings",
    "ZEmbeddingSettings",
    "ZSpaceModel",
    "aggregate_folds",
    "assess_directional_concentration",
    "build_baseline_manifest",
    "build_fold_severity_table",
    "build_performance_correlation_table",
    "characterize_composition_groups",
    "compose_representation_profile",
    "database_null_diversity",
    "build_severity_summary",
    "evaluate_model_folds",
    "element_composition_contrast",
    "element_enrichment_vs_complement",
    "evaluate_nested_model_folds",
    "exclusive_composition_contrasts",
    "export_feature_audit",
    "family_table",
    "fixed_baseline_table",
    "load_environments",
    "mapping_table",
    "power_to_exclude",
    "compute_split_table",
    "discover_splits",
    "load_frames",
    "load_partitioned_model_evaluation",
    "load_zspace_model",
    "load_zspace_models",
    "method_for",
    "normalize_fold_distances",
    "overlap_aware_structural_contrasts",
    "overlap_memberships",
    "paired_prediction_statistics",
    "partition_model_evaluation",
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
    "tail_membership",
    "tail_sensitivity_membership",
    "task_id_for",
    "weighted_fold_mean",
    "validate_paired_predictions",
    "validate_profile_pair",
    "within_task_permutation",
    "x_space_distance",
    "y_space_distance",
    "z_space_distance",
    "plottable_yz_summary",
]

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FollowupConfig, TASK_IDS, UNIQUE_X_TASKS
from .io import atomic_json, ensure_output_dirs, environment_manifest, write_tables
from .plots import (
    plot_role_attribution_loco_by_cluster,
    plot_role_attribution_main,
    plot_role_w2_sensitivity,
    plot_subgroup_main,
    plot_subgroup_supplement,
)
from .roles import compare_w1_w2, compute_w2_uwax, load_w1_role_tables
from .role_subgroup_workflow import run_role_subgroup_workflow
from .subgroups import compute_loco_subgroups


EXPECTED_ROLE_COUNTS = {
    "al_uts": (18, 13),
    "hea_el": (14, 8),
    "hea_uts": (14, 8),
    "matbench_steel_ys": (14, 0),
    "steel_el": (19, 0),
    "steel_uts": (19, 0),
    "ti_el": (9, 6),
    "ti_uts": (9, 6),
}


def _validate_role_counts(feature_audit: pd.DataFrame) -> dict[str, dict[str, int]]:
    loco = feature_audit[
        feature_audit["ood_mode"].eq("pure_ood") & feature_audit["strategy"].eq("loco")
    ]
    counts = (
        loco.groupby(["task_id", "role"])["feature_name"]
        .nunique()
        .unstack(fill_value=0)
    )
    output: dict[str, dict[str, int]] = {}
    for task_id, (expected_composition, expected_process) in EXPECTED_ROLE_COUNTS.items():
        composition = int(counts.loc[task_id].get("composition", 0))
        process = int(counts.loc[task_id].get("process", 0))
        if (composition, process) != (expected_composition, expected_process):
            raise AssertionError(
                f"{task_id} role count {(composition, process)} != "
                f"{(expected_composition, expected_process)}"
            )
        output[task_id] = {"composition": composition, "process": process}
    return output


def _write_claim_map(config: FollowupConfig) -> None:
    content = """# WaX follow-up figure-table-claim map

## Figure contract

- **Role attribution core conclusion:** the observed X-space shift can be quantitatively assigned to physically defined composition and processing variable groups without changing the published W1 WaX model.
- **LOCO subgroup core conclusion:** training-side source clusters carry unequal transport relevance after their available mass is accounted for, revealing where mismatch burden is concentrated.
- **Acquisition core conclusion:** only a completed label-safe retraining experiment can establish whether WaX contribution closes fixed-reference X-space and prediction-error gaps faster than uncertainty or random selection.
- **Archetype:** quantitative grid with one summary panel and subordinate audit/robustness panels.
- **Backend/export:** Python/matplotlib only; 600-dpi PNG with panel-level CSV source data.

## Figure and table map

| Artifact | Evidence role | Source tables | Claim boundary |
|---|---|---|---|
| `figure_role_attribution_main` | Main physical decomposition | `role_task_loco_summary`, `role_split_wide`, `role_environment_summary` | W1 WaX fixed-coupling relevance, not causality |
| `figure_role_attribution_loco_by_cluster` | Held-out-cluster heterogeneity before aggregation | `role_loco_cluster_attribution` | Shared-X targets are shown once; folds are not independent tasks |
| `figure_role_w2_sensitivity` | Separate-coupling robustness | `uwax_role_attribution`, `w1_w2_role_comparison`, `feature_role_audit` | W1 and W2 values are never merged |
| `figure_loco_subgroup_main` | Source-cluster mismatch structure | `cluster_wax`, `cluster_max_burden` | All 25 source-cluster maxima are shown; high burden is not causal coverage importance |
| `figure_loco_subgroup_all_*` | Five independent X-space audits | `cluster_wax`, `cluster_mapping_audit` | Shared-X prediction targets are not duplicated; diagonal cells are unavailable by LOCO construction |
| `composition_processing_subgroups/figures/figure_cluster_role_contribution` | Source-cluster contribution to total W_x by physical role | `cluster_role_wax`, `source_sample_role_wax` | Composition and processing add to the fixed-coupling total; unavailable processing is N/A |
| `composition_processing_subgroups/figures/figure_cluster_role_burden` | Within-role disproportionate source-cluster workload | `cluster_role_wax`, `cluster_role_audit` | Burden is normalized within each available role and does not measure role magnitude |
| Acquisition figures | Prospective policy comparison | Acquisition schema-v2 tables | No efficiency claim before all runs complete |

## Required manuscript linkage after author approval

- Results: report role-pooled W1 percentages and distinguish process-unavailable systems from zero process relevance.
- Methods: state W1 main settings, separate W2 U-WaX sensitivity, cluster burden denominator, acquisition label-access rules, and task-balanced statistics.
- Supplement: include conservation, feature-role coverage, all cluster matrices, W2 sensitivity and per-task acquisition curves.
- Existing Figure 2, Figure 4, manuscript DOCX and sample-level support outputs remain unchanged in this implementation stage.
"""
    (config.output_root / "figure_table_claim_map.md").write_text(content, encoding="utf-8")


def _write_figure_legends(config: FollowupConfig) -> None:
    content = """# Draft figure legends for generated follow-up figures

## Role attribution

**Figure | Physical subspace attribution of feature-space shift.** **a,** Composition and processing relevance fractions for the five Pure LOCO folds of each task. Bars show the distance-weighted fold aggregate; white points show individual folds. Processing is marked N/A when no processing variables exist in the task feature space. **b,** Composition relevance fraction across pure and hybrid OOD environments. Main values use W1 WaX with p=1, q=2, exact OT, uniform weights and train-only standardization.

**Supplementary Figure | Cluster-resolved physical subspace attribution under LOCO.** Each column is one held-out LOCO test cluster (C0-C4), and each row is one independent X space. Mini-bars show the composition and processing fractions of the fold-specific W1 WaX distance before task-level aggregation. HEA, Steel and Ti target pairs are shown once because each pair shares the same X space and split. Processing is N/A when the X space contains no processing variables.

## W2 sensitivity

**Supplementary Figure | Separate W2 U-WaX sensitivity.** **a,** W1 role-pooled and W2 U-WaX composition fractions for 40 Pure LOCO folds; W2 uses a newly optimized p=q=2 coupling. **b,** U-WaX conservation residuals. **c,** Feature-role coverage. W1 and W2 values represent different Wasserstein models and are not pooled.

## LOCO subgroup attribution

**Figure | Training-cluster transport burden under LOCO.** **a-e,** Cluster-pooled source WaX relevance share for five independent X spaces. Rows denote held-out test clusters and columns denote available source training clusters; diagonal cells are unavailable by construction. **f,** Maximum transport burden for every source cluster in every X space (25 points). Each maximum is taken over the four LOCO folds in which that source cluster remains in training. Values above one indicate disproportionate mismatch burden relative to training mass, not causal coverage importance.

## Composition/processing LOCO subgroup attribution

**Supplementary Figure | Physical subspace contributions by source cluster.** Rows denote held-out test clusters and columns denote source training clusters. The upper and lower matrix rows show composition and processing relevance divided by the fold-specific total W1 distance, respectively. Composition and processing cells add to the corresponding total cluster relevance share. Processing is N/A for Steel and Matbench steel.

**Supplementary Figure | Within-role source-cluster transport burden.** Each composition or processing relevance matrix is normalized within its role and divided by source training mass share. Values above one indicate disproportionate workload within that role; they do not indicate the role's contribution to total W1.
"""
    (config.output_root / "figure_legends_draft.md").write_text(content, encoding="utf-8")


def run_followup_workflow(config: FollowupConfig) -> Path:
    ensure_output_dirs(config)
    if not config.source_database.is_file():
        raise FileNotFoundError(config.source_database)
    if not config.splits_root.is_dir():
        raise FileNotFoundError(config.splits_root)

    environment = environment_manifest(config)
    atomic_json(config.output_root / "environment.json", environment)

    role_tables = load_w1_role_tables(config)
    w1_split = role_tables["role_split_wide"]
    if set(w1_split["task_id"]) != set(TASK_IDS):
        raise AssertionError("W1 role tables do not contain exactly the eight formal tasks")
    if len(w1_split) != 232:
        raise AssertionError(f"expected 232 W1 splits, found {len(w1_split)}")
    role_counts = _validate_role_counts(role_tables["feature_role_audit"])
    max_w1_residual = float(np.max(np.abs(w1_split["conservation_residual"])))
    if max_w1_residual > 2e-8:
        raise AssertionError(f"W1 role conservation residual {max_w1_residual:.3g} exceeds 2e-8")

    w2 = compute_w2_uwax(config, w1_split)
    if len(w2) != 40:
        raise AssertionError(f"expected 40 W2 LOCO rows, found {len(w2)}")
    max_w2_residual = float(np.max(np.abs(w2["conservation_residual"])))
    max_orthogonality = float(np.max(np.abs(w2["orthogonality_error"])))
    if max_w2_residual > 1e-8 or max_orthogonality >= 1e-8:
        raise AssertionError("W2 U-WaX conservation or orthogonality validation failed")
    comparison, comparison_statistics = compare_w1_w2(w1_split, w2)

    subgroup_tables = compute_loco_subgroups(config, w1_split)
    subgroup_audit = subgroup_tables["cluster_mapping_audit"]
    if len(subgroup_audit) != 40:
        raise AssertionError("LOCO subgroup audit must contain 40 folds")
    for column in ("cluster_relevance_share_sum", "cluster_mass_share_sum", "mass_weighted_burden"):
        np.testing.assert_allclose(subgroup_audit[column], 1.0, atol=1e-8, rtol=1e-8)
    if not subgroup_audit["train_complement_ok"].all() or not subgroup_audit["test_ids_match_cluster"].all():
        raise AssertionError("LOCO cluster identity audit failed")
    cluster_max_burden = subgroup_tables["cluster_max_burden"]
    if len(cluster_max_burden) != 25:
        raise AssertionError("cluster_max_burden must contain 25 source-cluster maxima")
    if cluster_max_burden[["task_id", "source_cluster"]].duplicated().any():
        raise AssertionError("cluster_max_burden contains duplicate source clusters")
    for task_id in UNIQUE_X_TASKS:
        task_rows = cluster_max_burden[cluster_max_burden["task_id"].eq(task_id)]
        if task_rows["source_cluster"].astype(int).sort_values().tolist() != list(range(5)):
            raise AssertionError(f"{task_id} cluster_max_burden does not cover C0-C4")
    for row in cluster_max_burden.itertuples(index=False):
        comparisons = subgroup_tables["cluster_wax"][
            subgroup_tables["cluster_wax"]["task_id"].eq(row.task_id)
            & subgroup_tables["cluster_wax"]["source_cluster"].eq(row.source_cluster)
        ]
        if len(comparisons) != 4:
            raise AssertionError("each source cluster must have four burden comparisons")
        maximum = comparisons.loc[comparisons["transport_burden"].idxmax()]
        np.testing.assert_allclose(
            [row.max_transport_burden, row.source_relevance_share_at_max, row.source_mass_share_at_max],
            [maximum["transport_burden"], maximum["source_relevance_share"], maximum["source_mass_share"]],
            atol=1e-12,
            rtol=1e-12,
        )
        if int(row.max_heldout_cluster) != int(maximum["heldout_cluster"]):
            raise AssertionError("maximum-burden held-out cluster does not match cluster_wax")

    manifest_table = pd.DataFrame(
        [
            {
                "schema_version": 1,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "main_analysis_id": config.analysis_id,
                "w2_analysis_id": config.w2_analysis_id,
                "task_ids_json": json.dumps(TASK_IDS),
                "source_database_sha256": environment["source_database_sha256"],
                "bootstrap": config.bootstrap,
                "random_state": config.random_state,
            }
        ]
    )
    tables = {
        **role_tables,
        "uwax_role_attribution": w2,
        "w1_w2_role_comparison": comparison,
        **subgroup_tables,
        "analysis_manifest": manifest_table,
    }
    write_tables(config, tables)

    role_subgroup_tables, role_subgroup_validation = run_role_subgroup_workflow(
        config,
        w1_split=w1_split,
        cluster_wax=subgroup_tables["cluster_wax"],
    )

    plot_role_attribution_main(
        role_tables["role_task_loco_summary"],
        w1_split,
        role_tables["role_environment_summary"],
        config.figure_dir / "figure_role_attribution_main",
    )
    plot_role_attribution_loco_by_cluster(
        role_tables["role_loco_cluster_attribution"],
        config.figure_dir / "figure_role_attribution_loco_by_cluster",
    )
    plot_role_w2_sensitivity(
        comparison,
        w2,
        role_tables["feature_role_audit"],
        config.figure_dir / "figure_role_w2_sensitivity",
    )
    plot_subgroup_main(
        subgroup_tables["cluster_wax"],
        cluster_max_burden,
        config.figure_dir / "figure_loco_subgroup_main",
    )
    plot_subgroup_supplement(
        subgroup_tables["cluster_wax"],
        config.figure_dir / "figure_loco_subgroup_all",
    )
    _write_claim_map(config)
    _write_figure_legends(config)

    validation = {
        "status": "complete",
        "w1_split_count": int(len(w1_split)),
        "w1_loco_fold_count": 40,
        "w1_unique_x_loco_cluster_count": int(
            len(role_tables["role_loco_cluster_attribution"])
        ),
        "w1_max_role_conservation_residual": max_w1_residual,
        "w2_loco_fold_count": int(len(w2)),
        "w2_max_conservation_residual": max_w2_residual,
        "w2_max_orthogonality_error": max_orthogonality,
        "feature_role_counts": role_counts,
        "subgroup_fold_count": int(len(subgroup_audit)),
        "subgroup_unique_x_space_count": len(UNIQUE_X_TASKS),
        "subgroup_max_burden_point_count": int(len(cluster_max_burden)),
        "subgroup_max_source_conservation_residual": float(
            np.max(np.abs(subgroup_audit["source_relevance_conservation_residual"]))
        ),
        "role_subgroup_table_rows": {
            name: int(len(frame)) for name, frame in role_subgroup_tables.items()
        },
        "role_subgroup_validation": role_subgroup_validation,
        "w1_w2_statistics": comparison_statistics,
    }
    atomic_json(config.output_root / "validation_summary.json", validation)
    return config.output_root

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.ood_wax_analysis.predictions import normalize_sample_id
from scripts.ood_wax_analysis.splits import discover_split_jobs, load_split_frames
from scripts.ood_wax_analysis.task_scope import job_task_id
from scripts.ood_wax_analysis.wax_compute import (
    WaxSettings,
    compute_or_load_wax,
)

from .config import (
    FollowupConfig,
    TASK_IDS,
    UNIQUE_X_TASKS,
    X_SPACE_LABELS,
    X_SPACE_TASKS,
)


def _formal_task_id(job) -> str | None:
    if job.alloy not in {"Al", "HEA", "Steel", "Ti", "MatbenchSteels"}:
        return None
    try:
        return job_task_id(job)
    except ValueError:
        return None


def _ids(frame: pd.DataFrame, label: str) -> tuple[str, ...]:
    if "ID" not in frame.columns:
        raise ValueError(f"{label} split has no ID column")
    values = tuple(frame["ID"].map(normalize_sample_id))
    if len(values) != len(set(values)):
        raise ValueError(f"{label} split contains duplicate sample IDs")
    return values


def _jobs(config: FollowupConfig):
    jobs = discover_split_jobs(
        config.splits_root,
        project_root=config.project_root,
        modes=["pure_ood"],
        strategies=["loco"],
        folds=[0, 1, 2, 3, 4],
    )
    selected = [job for job in jobs if _formal_task_id(job) in TASK_IDS]
    if len(selected) != 40:
        raise RuntimeError(f"expected 40 formal LOCO jobs, found {len(selected)}")
    return selected


def _cluster_maps(jobs) -> dict[str, dict[str, int]]:
    mappings: dict[str, dict[str, int]] = {}
    for job in jobs:
        task_id = _formal_task_id(job)
        if task_id is None:
            raise RuntimeError(f"formal task mapping unexpectedly missing for {job.key}")
        _, test = load_split_frames(job)
        mapping = mappings.setdefault(task_id, {})
        for sample_id in _ids(test, "test"):
            previous = mapping.get(sample_id)
            if previous is not None and previous != int(job.fold_index):
                raise ValueError(
                    f"{task_id} sample {sample_id} maps to clusters {previous} and {job.fold_index}"
                )
            mapping[sample_id] = int(job.fold_index)
    if set(mappings) != set(TASK_IDS):
        raise RuntimeError("cluster maps do not cover the eight formal tasks")
    return mappings


def compute_loco_subgroups(
    config: FollowupConfig,
    w1_split: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    source_path = config.source_data_dir / "source_sample_wax.csv"
    cluster_path = config.source_data_dir / "cluster_wax.csv"
    audit_path = config.source_data_dir / "cluster_mapping_audit.csv"
    if all(path.is_file() for path in (source_path, cluster_path, audit_path)) and not config.force:
        source = pd.read_csv(source_path)
        cluster = pd.read_csv(cluster_path)
        audit = pd.read_csv(audit_path)
        if len(audit) == 40 and set(audit["task_id"]) == set(TASK_IDS):
            ranking = _rank_clusters(cluster)
            return {
                "source_sample_wax": source,
                "cluster_wax": cluster,
                "cluster_mapping_audit": audit,
                "cluster_burden_ranking": ranking,
                "cluster_max_burden": _max_burden_by_source(cluster),
            }

    jobs = _jobs(config)
    mappings = _cluster_maps(jobs)
    split_lookup = {
        (str(row.task_id), int(row.fold_index)): str(row.split_id)
        for row in w1_split.itertuples()
        if row.ood_mode == "pure_ood" and row.strategy == "loco"
    }
    settings = WaxSettings(
        p=1.0,
        q=2.0,
        alpha=1.0,
        beta=2.0,
        solver="exact",
        scaler="standard",
        missing="median",
        fit_scope="train",
        variance_floor_abs=0.0,
        variance_floor_rel=1e-8,
        attribution_mode="coupling_conditioned",
        max_iter=1_000_000,
    )
    source_records: list[dict[str, object]] = []
    cluster_records: list[dict[str, object]] = []
    audit_records: list[dict[str, object]] = []
    cache_dir = config.cache_dir / "w1_source_relevance_schema_v3"
    for index, job in enumerate(jobs, start=1):
        task_id = job_task_id(job)
        heldout_cluster = int(job.fold_index)
        train, test = load_split_frames(job)
        train_ids = _ids(train, "train")
        test_ids = _ids(test, "test")
        mapping = mappings[task_id]
        unknown_train = sorted(set(train_ids).difference(mapping))
        if unknown_train:
            raise ValueError(f"{task_id} source IDs missing from cluster map: {unknown_train[:5]}")
        expected_train = {sample_id for sample_id, cluster in mapping.items() if cluster != heldout_cluster}
        complement_ok = set(train_ids) == expected_train
        if not complement_ok:
            missing = sorted(expected_train.difference(train_ids))
            extra = sorted(set(train_ids).difference(expected_train))
            raise ValueError(
                f"{task_id} fold {heldout_cluster} train/complement mismatch; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        computation = compute_or_load_wax(
            job,
            train,
            test,
            settings,
            cache_dir=cache_dir,
            force=config.force,
        )
        if computation.source_sample_ids != train_ids:
            raise RuntimeError("source relevance order does not match train sample order")
        split_id = split_lookup[(task_id, heldout_cluster)]
        distance = float(computation.distance)
        source_count = len(train_ids)
        source_weight = 1.0 / source_count
        fold_source_rows: list[dict[str, object]] = []
        for sample_id, relevance in zip(
            computation.source_sample_ids, computation.source_relevance, strict=True
        ):
            share = float(relevance) / distance if distance > 0 else 0.0
            fold_source_rows.append(
                {
                    "analysis_id": config.analysis_id,
                    "split_id": split_id,
                    "task_id": task_id,
                    "alloy": job.alloy,
                    "target": job.target,
                    "heldout_cluster": heldout_cluster,
                    "source_sample_id": sample_id,
                    "source_cluster": mapping[sample_id],
                    "source_weight": source_weight,
                    "source_relevance": float(relevance),
                    "source_relevance_share": share,
                    "source_intensity": share / source_weight,
                    "wax_distance": distance,
                }
            )
        source_records.extend(fold_source_rows)
        fold_source = pd.DataFrame.from_records(fold_source_rows)
        for source_cluster, group in fold_source.groupby("source_cluster", sort=True):
            mass_share = float(group["source_weight"].sum())
            relevance = float(group["source_relevance"].sum())
            relevance_share = relevance / distance if distance > 0 else 0.0
            burden = relevance_share / mass_share if mass_share > 0 else np.nan
            cluster_records.append(
                {
                    "analysis_id": config.analysis_id,
                    "split_id": split_id,
                    "task_id": task_id,
                    "alloy": job.alloy,
                    "target": job.target,
                    "heldout_cluster": heldout_cluster,
                    "source_cluster": int(source_cluster),
                    "source_n": len(group),
                    "train_n": source_count,
                    "test_n": len(test_ids),
                    "source_mass_share": mass_share,
                    "source_relevance": relevance,
                    "source_relevance_share": relevance_share,
                    "transport_burden": burden,
                    "wax_distance": distance,
                }
            )
        fold_clusters = pd.DataFrame.from_records(
            [row for row in cluster_records if row["split_id"] == split_id]
        )
        share_sum = float(fold_clusters["source_relevance_share"].sum())
        mass_sum = float(fold_clusters["source_mass_share"].sum())
        weighted_burden = float(
            np.sum(
                fold_clusters["source_mass_share"].to_numpy(dtype=float)
                * fold_clusters["transport_burden"].to_numpy(dtype=float)
            )
        )
        source_conservation = float(fold_source["source_relevance"].sum() - distance)
        audit_records.append(
            {
                "analysis_id": config.analysis_id,
                "split_id": split_id,
                "task_id": task_id,
                "heldout_cluster": heldout_cluster,
                "mapped_sample_count": len(mapping),
                "train_n": source_count,
                "test_n": len(test_ids),
                "cluster_count": len(set(mapping.values())),
                "test_ids_match_cluster": all(mapping[value] == heldout_cluster for value in test_ids),
                "train_complement_ok": complement_ok,
                "source_relevance_conservation_residual": source_conservation,
                "cluster_relevance_share_sum": share_sum,
                "cluster_mass_share_sum": mass_sum,
                "mass_weighted_burden": weighted_burden,
            }
        )
        print(f"W1 subgroup {index:02d}/{len(jobs)}: {task_id} fold {heldout_cluster}")
    source = pd.DataFrame.from_records(source_records)
    cluster = pd.DataFrame.from_records(cluster_records)
    audit = pd.DataFrame.from_records(audit_records)
    return {
        "source_sample_wax": source,
        "cluster_wax": cluster,
        "cluster_mapping_audit": audit,
        "cluster_burden_ranking": _rank_clusters(cluster),
        "cluster_max_burden": _max_burden_by_source(cluster),
    }


def _rank_clusters(cluster: pd.DataFrame) -> pd.DataFrame:
    return (
        cluster.groupby(["task_id", "alloy", "target", "source_cluster"], as_index=False)
        .agg(
            heldout_comparisons=("heldout_cluster", "nunique"),
            median_transport_burden=("transport_burden", "median"),
            mean_transport_burden=("transport_burden", "mean"),
            max_transport_burden=("transport_burden", "max"),
            mean_relevance_share=("source_relevance_share", "mean"),
            mean_mass_share=("source_mass_share", "mean"),
        )
        .sort_values(["task_id", "max_transport_burden"], ascending=[True, False])
        .reset_index(drop=True)
    )


def _max_burden_by_source(cluster: pd.DataFrame) -> pd.DataFrame:
    selected = cluster[cluster["task_id"].isin(UNIQUE_X_TASKS)].copy()
    expected_rows = len(UNIQUE_X_TASKS) * 5 * 4
    if len(selected) != expected_rows:
        raise AssertionError(
            f"expected {expected_rows} unique-X cluster comparisons, found {len(selected)}"
        )
    comparison_counts = selected.groupby(["task_id", "source_cluster"]).size()
    if not comparison_counts.eq(4).all():
        raise AssertionError("each source cluster must have four available held-out comparisons")

    selected = selected.sort_values(
        ["task_id", "source_cluster", "transport_burden", "heldout_cluster"],
        ascending=[True, True, False, True],
        kind="stable",
    )
    maxima = selected.drop_duplicates(["task_id", "source_cluster"], keep="first").copy()
    maxima["x_space_label"] = maxima["task_id"].map(X_SPACE_LABELS)
    maxima["shared_task_ids"] = maxima["task_id"].map(
        {task_id: ";".join(X_SPACE_TASKS[task_id]) for task_id in UNIQUE_X_TASKS}
    )
    maxima["heldout_comparisons"] = 4
    maxima = maxima.rename(
        columns={
            "heldout_cluster": "max_heldout_cluster",
            "transport_burden": "max_transport_burden",
            "source_relevance_share": "source_relevance_share_at_max",
            "source_mass_share": "source_mass_share_at_max",
            "split_id": "split_id_at_max",
            "source_n": "source_n_at_max",
            "train_n": "train_n_at_max",
            "test_n": "test_n_at_max",
        }
    )
    columns = [
        "analysis_id",
        "task_id",
        "x_space_label",
        "shared_task_ids",
        "alloy",
        "target",
        "source_cluster",
        "heldout_comparisons",
        "max_transport_burden",
        "max_heldout_cluster",
        "source_relevance_share_at_max",
        "source_mass_share_at_max",
        "split_id_at_max",
        "source_n_at_max",
        "train_n_at_max",
        "test_n_at_max",
    ]
    output = maxima.loc[:, columns].sort_values(
        ["task_id", "source_cluster"], kind="stable"
    ).reset_index(drop=True)
    if len(output) != 25 or output[["task_id", "source_cluster"]].duplicated().any():
        raise AssertionError("cluster_max_burden must contain 5 X spaces x 5 source clusters")
    return output

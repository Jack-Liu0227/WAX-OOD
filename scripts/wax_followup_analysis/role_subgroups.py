from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.ood_wax_analysis.splits import load_split_frames
from scripts.ood_wax_analysis.task_scope import job_task_id
from scripts.ood_wax_analysis.wax_compute import WaxSettings, wax_cache_key

from .config import (
    FollowupConfig,
    UNIQUE_X_TASKS,
    X_SPACE_LABELS,
    X_SPACE_TASKS,
)
from .subgroups import _cluster_maps, _ids, _jobs


ROLE_ORDER = ("composition", "process")
CACHE_DIRECTORY_NAME = "w1_source_relevance_schema_v3"
CONSERVATION_ATOL = 2e-8


@dataclass(frozen=True, slots=True)
class CachedSourceFeatureRelevance:
    distance: float
    source_sample_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    source_relevance: np.ndarray
    source_feature_relevance: np.ndarray
    cache_key: str
    cache_path: Path


def _settings() -> WaxSettings:
    return WaxSettings(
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


def _load_required_cache(
    config: FollowupConfig,
    job: Any,
    train_ids: tuple[str, ...],
) -> CachedSourceFeatureRelevance:
    cache_key = wax_cache_key(job, _settings())
    cache_path = config.cache_dir / CACHE_DIRECTORY_NAME / f"{cache_key}.npz"
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"required WaX cache is missing; refusing to recompute OT: {cache_path}"
        )
    required = {
        "distance",
        "source_sample_ids",
        "feature_names",
        "source_relevance",
        "source_feature_relevance",
    }
    with np.load(cache_path, allow_pickle=False) as data:
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                f"WaX cache lacks source-feature fields {sorted(missing)}: {cache_path}"
            )
        source_sample_ids = tuple(str(value) for value in data["source_sample_ids"])
        feature_names = tuple(str(value) for value in data["feature_names"])
        source_relevance = data["source_relevance"].astype(float)
        source_feature_relevance = data["source_feature_relevance"].astype(float)
        distance = float(data["distance"])
    if source_sample_ids != train_ids:
        raise ValueError(f"WaX cache source identity mismatch: {cache_path}")
    if source_feature_relevance.shape != (len(train_ids), len(feature_names)):
        raise ValueError(f"WaX cache source-feature shape mismatch: {cache_path}")
    np.testing.assert_allclose(
        source_feature_relevance.sum(axis=1),
        source_relevance,
        rtol=1e-8,
        atol=CONSERVATION_ATOL,
    )
    np.testing.assert_allclose(
        source_relevance.sum(),
        distance,
        rtol=1e-8,
        atol=CONSERVATION_ATOL,
    )
    return CachedSourceFeatureRelevance(
        distance=distance,
        source_sample_ids=source_sample_ids,
        feature_names=feature_names,
        source_relevance=source_relevance,
        source_feature_relevance=source_feature_relevance,
        cache_key=cache_key,
        cache_path=cache_path,
    )


def _validate_shared_x_totals(cluster_wax: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "heldout_cluster",
        "source_cluster",
        "source_n",
        "train_n",
        "test_n",
        "source_mass_share",
        "source_relevance",
        "source_relevance_share",
        "transport_burden",
        "wax_distance",
    ]
    canonical_rows: list[pd.DataFrame] = []
    for canonical_task in UNIQUE_X_TASKS:
        task_ids = X_SPACE_TASKS[canonical_task]
        canonical = (
            cluster_wax[cluster_wax["task_id"].eq(canonical_task)]
            .sort_values(["heldout_cluster", "source_cluster"])
            .reset_index(drop=True)
        )
        if len(canonical) != 20:
            raise AssertionError(f"{canonical_task} must contain 20 cluster comparisons")
        for task_id in task_ids:
            candidate = (
                cluster_wax[cluster_wax["task_id"].eq(task_id)]
                .sort_values(["heldout_cluster", "source_cluster"])
                .reset_index(drop=True)
            )
            if len(candidate) != 20:
                raise AssertionError(f"{task_id} must contain 20 cluster comparisons")
            np.testing.assert_allclose(
                candidate[columns].to_numpy(dtype=float),
                canonical[columns].to_numpy(dtype=float),
                rtol=1e-10,
                atol=CONSERVATION_ATOL,
                err_msg=f"tasks sharing the {canonical_task} X space disagree",
            )
        canonical_rows.append(canonical)
    output = pd.concat(canonical_rows, ignore_index=True)
    if len(output) != 100:
        raise AssertionError("canonical cluster table must contain 100 comparisons")
    return output


def _role_arrays(
    job: Any,
    cache: CachedSourceFeatureRelevance,
) -> tuple[dict[str, bool], dict[str, np.ndarray]]:
    active_roles = np.asarray(
        [job.feature_roles[feature] for feature in cache.feature_names],
        dtype=object,
    )
    availability = {
        role: any(value == role for value in job.feature_roles.values())
        for role in ROLE_ORDER
    }
    arrays = {}
    for role in ROLE_ORDER:
        indices = np.flatnonzero(active_roles == role)
        arrays[role] = (
            cache.source_feature_relevance[:, indices].sum(axis=1)
            if len(indices)
            else np.zeros(len(cache.source_sample_ids), dtype=float)
        )
    np.testing.assert_allclose(
        arrays["composition"] + arrays["process"],
        cache.source_relevance,
        rtol=1e-8,
        atol=CONSERVATION_ATOL,
    )
    return availability, arrays


def _build_fold_tables(
    *,
    analysis_id: str,
    x_space_id: str,
    x_space_label: str,
    shared_task_ids: tuple[str, ...],
    split_id: str,
    heldout_cluster: int,
    test_n: int,
    source_sample_ids: tuple[str, ...],
    source_clusters: dict[str, int],
    source_relevance: np.ndarray,
    source_role_relevance: dict[str, np.ndarray],
    role_available: dict[str, bool],
    wax_distance: float,
    cache_key: str,
    reference_cluster: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_n = len(source_sample_ids)
    source_weight = 1.0 / train_n
    role_totals = {
        role: float(source_role_relevance[role].sum()) for role in ROLE_ORDER
    }
    sample_records: list[dict[str, object]] = []
    for position, sample_id in enumerate(source_sample_ids):
        sample_residual = float(
            sum(source_role_relevance[role][position] for role in ROLE_ORDER)
            - source_relevance[position]
        )
        for role in ROLE_ORDER:
            available = role_available[role]
            raw_relevance = float(source_role_relevance[role][position])
            role_total = role_totals[role]
            contribution = raw_relevance / wax_distance if wax_distance > 0 else 0.0
            within_role = raw_relevance / role_total if role_total > 0 else np.nan
            sample_records.append(
                {
                    "analysis_id": analysis_id,
                    "distance_definition": "W1(p=1,q=2)",
                    "x_space_id": x_space_id,
                    "x_space_label": x_space_label,
                    "shared_task_ids": ";".join(shared_task_ids),
                    "split_id": split_id,
                    "heldout_cluster": heldout_cluster,
                    "source_sample_id": sample_id,
                    "source_cluster": source_clusters[sample_id],
                    "role": role,
                    "role_available": available,
                    "source_weight": source_weight,
                    "role_relevance_raw": raw_relevance,
                    "role_relevance": raw_relevance if available else np.nan,
                    "role_total_relevance_raw": role_total,
                    "role_total_share_of_wx_raw": (
                        role_total / wax_distance if wax_distance > 0 else 0.0
                    ),
                    "role_total_share_of_wx": (
                        role_total / wax_distance if available and wax_distance > 0 else np.nan
                    ),
                    "source_contribution_to_total_wx_raw": contribution,
                    "source_contribution_to_total_wx": (
                        contribution if available else np.nan
                    ),
                    "source_within_role_share_raw": within_role,
                    "source_within_role_share": within_role if available else np.nan,
                    "total_source_relevance": float(source_relevance[position]),
                    "sample_role_conservation_residual": sample_residual,
                    "wax_distance": wax_distance,
                    "cache_key": cache_key,
                    "cache_hit": True,
                }
            )
    source = pd.DataFrame.from_records(sample_records)

    cluster_records: list[dict[str, object]] = []
    unique_clusters = sorted({source_clusters[sample_id] for sample_id in source_sample_ids})
    if unique_clusters != [cluster for cluster in range(5) if cluster != heldout_cluster]:
        raise AssertionError("source clusters are not the LOCO complement of the held-out cluster")
    for source_cluster in unique_clusters:
        mask = np.asarray(
            [source_clusters[sample_id] == source_cluster for sample_id in source_sample_ids]
        )
        source_n = int(mask.sum())
        mass_share = source_n / train_n
        total_cluster_relevance = float(source_relevance[mask].sum())
        cluster_role_values = {
            role: float(source_role_relevance[role][mask].sum()) for role in ROLE_ORDER
        }
        cell_residual = float(sum(cluster_role_values.values()) - total_cluster_relevance)
        reference = reference_cluster[
            reference_cluster["source_cluster"].astype(int).eq(source_cluster)
        ]
        if len(reference) != 1:
            raise AssertionError("total cluster reference is missing or duplicated")
        reference_row = reference.iloc[0]
        np.testing.assert_allclose(
            [source_n, mass_share, total_cluster_relevance, wax_distance],
            [
                reference_row["source_n"],
                reference_row["source_mass_share"],
                reference_row["source_relevance"],
                reference_row["wax_distance"],
            ],
            rtol=1e-10,
            atol=CONSERVATION_ATOL,
        )
        for role in ROLE_ORDER:
            available = role_available[role]
            raw_relevance = cluster_role_values[role]
            role_total = role_totals[role]
            role_total_share = role_total / wax_distance if wax_distance > 0 else 0.0
            total_contribution = raw_relevance / wax_distance if wax_distance > 0 else 0.0
            within_role = raw_relevance / role_total if role_total > 0 else np.nan
            burden = within_role / mass_share if mass_share > 0 else np.nan
            cluster_records.append(
                {
                    "analysis_id": analysis_id,
                    "distance_definition": "W1(p=1,q=2)",
                    "x_space_id": x_space_id,
                    "x_space_label": x_space_label,
                    "shared_task_ids": ";".join(shared_task_ids),
                    "split_id": split_id,
                    "heldout_cluster": heldout_cluster,
                    "source_cluster": source_cluster,
                    "role": role,
                    "role_available": available,
                    "source_n": source_n,
                    "train_n": train_n,
                    "test_n": test_n,
                    "source_mass_share": mass_share,
                    "role_relevance_raw": raw_relevance,
                    "role_relevance": raw_relevance if available else np.nan,
                    "role_total_relevance_raw": role_total,
                    "role_total_share_of_wx_raw": role_total_share,
                    "role_total_share_of_wx": role_total_share if available else np.nan,
                    "cluster_contribution_to_total_wx_raw": total_contribution,
                    "cluster_contribution_to_total_wx": (
                        total_contribution if available else np.nan
                    ),
                    "within_role_share_raw": within_role,
                    "within_role_share": within_role if available else np.nan,
                    "role_transport_burden_raw": burden,
                    "role_transport_burden": burden if available else np.nan,
                    "total_source_relevance": total_cluster_relevance,
                    "total_source_relevance_share": (
                        total_cluster_relevance / wax_distance if wax_distance > 0 else 0.0
                    ),
                    "cluster_role_conservation_residual": cell_residual,
                    "wax_distance": wax_distance,
                    "cache_key": cache_key,
                    "cache_hit": True,
                }
            )
    cluster = pd.DataFrame.from_records(cluster_records)

    role_share_sums: dict[str, float] = {}
    weighted_burdens: dict[str, float] = {}
    for role in ROLE_ORDER:
        role_rows = cluster[cluster["role"].eq(role)]
        if role_available[role]:
            role_share_sums[role] = float(role_rows["within_role_share_raw"].sum())
            weighted_burdens[role] = float(
                np.sum(
                    role_rows["source_mass_share"].to_numpy(dtype=float)
                    * role_rows["role_transport_burden_raw"].to_numpy(dtype=float)
                )
            )
        else:
            role_share_sums[role] = np.nan
            weighted_burdens[role] = np.nan
    audit = pd.DataFrame.from_records(
        [
            {
                "analysis_id": analysis_id,
                "distance_definition": "W1(p=1,q=2)",
                "x_space_id": x_space_id,
                "x_space_label": x_space_label,
                "shared_task_ids": ";".join(shared_task_ids),
                "split_id": split_id,
                "heldout_cluster": heldout_cluster,
                "train_n": train_n,
                "test_n": test_n,
                "source_cluster_count": len(unique_clusters),
                "source_sample_role_row_count": len(source),
                "cluster_role_row_count": len(cluster),
                "composition_available": role_available["composition"],
                "process_available": role_available["process"],
                "source_role_conservation_residual": float(
                    source["role_relevance_raw"].sum() - wax_distance
                ),
                "cluster_role_conservation_residual": float(
                    cluster["role_relevance_raw"].sum() - wax_distance
                ),
                "cluster_contribution_to_total_wx_sum": float(
                    cluster["cluster_contribution_to_total_wx_raw"].sum()
                ),
                "max_cluster_cell_conservation_residual": float(
                    cluster["cluster_role_conservation_residual"].abs().max()
                ),
                "composition_within_role_share_sum": role_share_sums["composition"],
                "process_within_role_share_sum": role_share_sums["process"],
                "composition_mass_weighted_burden": weighted_burdens["composition"],
                "process_mass_weighted_burden": weighted_burdens["process"],
                "wax_distance": wax_distance,
                "cache_key": cache_key,
                "cache_hit": True,
            }
        ]
    )
    return source, cluster, audit


def compute_role_subgroup_tables(
    config: FollowupConfig,
    w1_split: pd.DataFrame,
    cluster_wax: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    canonical_cluster = _validate_shared_x_totals(cluster_wax)
    jobs = _jobs(config)
    mappings = _cluster_maps(jobs)
    split_lookup = {
        (str(row.task_id), int(row.fold_index)): str(row.split_id)
        for row in w1_split.itertuples()
        if row.ood_mode == "pure_ood" and row.strategy == "loco"
    }
    selected_jobs = [job for job in jobs if job_task_id(job) in UNIQUE_X_TASKS]
    selected_jobs.sort(key=lambda job: (UNIQUE_X_TASKS.index(job_task_id(job)), job.fold_index))
    if len(selected_jobs) != 25:
        raise AssertionError(f"expected 25 independent X-space jobs, found {len(selected_jobs)}")

    source_frames: list[pd.DataFrame] = []
    cluster_frames: list[pd.DataFrame] = []
    audit_frames: list[pd.DataFrame] = []
    for job in selected_jobs:
        task_id = job_task_id(job)
        heldout_cluster = int(job.fold_index)
        train, test = load_split_frames(job)
        train_ids = _ids(train, "train")
        test_ids = _ids(test, "test")
        cache = _load_required_cache(config, job, train_ids)
        role_available, role_arrays = _role_arrays(job, cache)
        split_id = split_lookup[(task_id, heldout_cluster)]
        reference = canonical_cluster[
            canonical_cluster["task_id"].eq(task_id)
            & canonical_cluster["heldout_cluster"].astype(int).eq(heldout_cluster)
        ]
        source, cluster, audit = _build_fold_tables(
            analysis_id=config.analysis_id,
            x_space_id=task_id,
            x_space_label=X_SPACE_LABELS[task_id],
            shared_task_ids=X_SPACE_TASKS[task_id],
            split_id=split_id,
            heldout_cluster=heldout_cluster,
            test_n=len(test_ids),
            source_sample_ids=cache.source_sample_ids,
            source_clusters=mappings[task_id],
            source_relevance=cache.source_relevance,
            source_role_relevance=role_arrays,
            role_available=role_available,
            wax_distance=cache.distance,
            cache_key=cache.cache_key,
            reference_cluster=reference,
        )
        source_frames.append(source)
        cluster_frames.append(cluster)
        audit_frames.append(audit)
    return {
        "source_sample_role_wax": pd.concat(source_frames, ignore_index=True),
        "cluster_role_wax": pd.concat(cluster_frames, ignore_index=True),
        "cluster_role_audit": pd.concat(audit_frames, ignore_index=True),
    }


def validate_role_subgroup_tables(tables: dict[str, pd.DataFrame]) -> dict[str, Any]:
    source = tables["source_sample_role_wax"]
    cluster = tables["cluster_role_wax"]
    audit = tables["cluster_role_audit"]
    if len(cluster) != 200:
        raise AssertionError(f"cluster_role_wax must contain 200 rows, found {len(cluster)}")
    key_columns = ["x_space_id", "heldout_cluster", "source_cluster", "role"]
    if cluster[key_columns].duplicated().any():
        raise AssertionError("cluster_role_wax contains duplicate role cells")
    composition = cluster[cluster["role"].eq("composition")]
    process = cluster[cluster["role"].eq("process")]
    if len(composition) != 100 or not composition["role_available"].all():
        raise AssertionError("composition must contain 100 available cluster cells")
    if int(process["role_available"].sum()) != 60:
        raise AssertionError("processing must contain 60 available cluster cells")
    if int((~process["role_available"]).sum()) != 40:
        raise AssertionError("processing must contain 40 unavailable cluster cells")
    if not process.loc[~process["role_available"], "role_relevance"].isna().all():
        raise AssertionError("unavailable processing relevance must be displayed as N/A")
    if not process.loc[~process["role_available"], "role_transport_burden"].isna().all():
        raise AssertionError("unavailable processing burden must be displayed as N/A")

    max_source_residual = float(source["sample_role_conservation_residual"].abs().max())
    max_cell_residual = float(cluster["cluster_role_conservation_residual"].abs().max())
    max_fold_source_residual = float(audit["source_role_conservation_residual"].abs().max())
    max_fold_cluster_residual = float(audit["cluster_role_conservation_residual"].abs().max())
    if max(max_source_residual, max_cell_residual, max_fold_source_residual) > CONSERVATION_ATOL:
        raise AssertionError("role subgroup source or cluster conservation failed")
    if max_fold_cluster_residual > CONSERVATION_ATOL:
        raise AssertionError("role subgroup fold conservation failed")
    np.testing.assert_allclose(
        audit["cluster_contribution_to_total_wx_sum"], 1.0, atol=1e-8, rtol=1e-8
    )
    np.testing.assert_allclose(
        audit["composition_within_role_share_sum"], 1.0, atol=1e-8, rtol=1e-8
    )
    np.testing.assert_allclose(
        audit["composition_mass_weighted_burden"], 1.0, atol=1e-8, rtol=1e-8
    )
    process_audit = audit[audit["process_available"]]
    np.testing.assert_allclose(
        process_audit["process_within_role_share_sum"], 1.0, atol=1e-8, rtol=1e-8
    )
    np.testing.assert_allclose(
        process_audit["process_mass_weighted_burden"], 1.0, atol=1e-8, rtol=1e-8
    )
    if len(audit) != 25 or not audit["cache_hit"].all():
        raise AssertionError("all 25 independent X-space folds must be cache hits")
    return {
        "status": "complete",
        "x_space_count": int(cluster["x_space_id"].nunique()),
        "fold_count": int(len(audit)),
        "source_sample_role_row_count": int(len(source)),
        "cluster_role_row_count": int(len(cluster)),
        "composition_available_cell_count": int(composition["role_available"].sum()),
        "process_available_cell_count": int(process["role_available"].sum()),
        "process_unavailable_cell_count": int((~process["role_available"]).sum()),
        "cache_hit_count": int(audit["cache_hit"].sum()),
        "max_source_sample_conservation_residual": max_source_residual,
        "max_cluster_cell_conservation_residual": max_cell_residual,
        "max_fold_source_conservation_residual": max_fold_source_residual,
        "max_fold_cluster_conservation_residual": max_fold_cluster_residual,
        "burden_definition": "within-role relevance share / source training mass share",
        "contribution_definition": "cluster-role relevance / fold W_x",
        "analysis_boundary": "fixed optimal coupling; not causal or predictive utility",
        "table_names": json.dumps(sorted(tables)),
    }

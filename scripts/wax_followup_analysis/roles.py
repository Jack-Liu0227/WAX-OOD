from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from scripts.ood_wax_analysis.predictions import normalize_sample_id
from scripts.ood_wax_analysis.splits import discover_split_jobs, load_split_frames
from scripts.ood_wax_analysis.task_scope import job_task_id
from wax import AttributionConfig, OTConfig, PreprocessConfig, UWaXConfig, WaxPipeline

from .config import FollowupConfig, TASK_IDS, UNIQUE_X_TASKS, X_SPACE_LABELS, X_SPACE_TASKS


def _formal_task_id(job) -> str | None:
    if job.alloy not in {"Al", "HEA", "Steel", "Ti", "MatbenchSteels"}:
        return None
    try:
        return job_task_id(job)
    except ValueError:
        return None


def _bootstrap_weighted_share(
    frame: pd.DataFrame,
    role: str,
    *,
    draws: int,
    seed: int,
) -> tuple[float, float]:
    if frame.empty or not frame[f"{role}_available"].all():
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    relevance = frame[f"{role}_relevance_raw"].to_numpy(dtype=float)
    distance = frame["wax_distance"].to_numpy(dtype=float)
    values = np.empty(draws, dtype=float)
    for index in range(draws):
        selected = rng.integers(0, len(frame), len(frame))
        denominator = float(distance[selected].sum())
        values[index] = relevance[selected].sum() / denominator if denominator > 0 else np.nan
    finite = values[np.isfinite(values)]
    if not finite.size:
        return float("nan"), float("nan")
    low, high = np.quantile(finite, [0.025, 0.975])
    return float(low), float(high)


def build_loco_cluster_role_table(split: pd.DataFrame) -> pd.DataFrame:
    """Return one audited composition/process record per independent X space and LOCO fold."""
    loco = split[
        split["ood_mode"].eq("pure_ood") & split["strategy"].eq("loco")
    ].copy()
    if len(loco) != 40:
        raise AssertionError(f"expected 40 formal Pure LOCO rows, found {len(loco)}")

    comparison_columns = (
        "wax_distance",
        "composition_relevance_raw",
        "process_relevance_raw",
        "composition_share_raw",
        "process_share_raw",
        "composition_feature_count",
        "process_feature_count",
        "process_available",
    )
    records: list[dict[str, object]] = []
    for canonical_task in UNIQUE_X_TASKS:
        task_ids = X_SPACE_TASKS[canonical_task]
        canonical = (
            loco[loco["task_id"].eq(canonical_task)]
            .sort_values("fold_index")
            .reset_index(drop=True)
        )
        if canonical["fold_index"].astype(int).tolist() != list(range(5)):
            raise AssertionError(f"{canonical_task} does not contain LOCO clusters C0-C4")

        for task_id in task_ids:
            candidate = (
                loco[loco["task_id"].eq(task_id)]
                .sort_values("fold_index")
                .reset_index(drop=True)
            )
            if candidate["fold_index"].astype(int).tolist() != list(range(5)):
                raise AssertionError(f"{task_id} does not contain LOCO clusters C0-C4")
            np.testing.assert_allclose(
                candidate.loc[:, comparison_columns].to_numpy(dtype=float),
                canonical.loc[:, comparison_columns].to_numpy(dtype=float),
                atol=2e-8,
                rtol=1e-10,
                err_msg=f"tasks sharing the {canonical_task} X space disagree",
            )
        for row in canonical.itertuples(index=False):
            process_available = bool(row.process_available)
            records.append(
                {
                    "analysis_id": row.analysis_id,
                    "distance_definition": row.distance_definition,
                    "x_space_id": canonical_task,
                    "x_space_label": X_SPACE_LABELS[canonical_task],
                    "shared_task_ids": ";".join(task_ids),
                    "source_task_id": canonical_task,
                    "split_id": row.split_id,
                    "heldout_cluster": int(row.fold_index),
                    "train_n": int(row.train_n),
                    "test_n": int(row.test_n),
                    "wax_distance": float(row.wax_distance),
                    "composition_relevance_raw": float(row.composition_relevance_raw),
                    "process_relevance_raw": float(row.process_relevance_raw),
                    "composition_share": float(row.composition_share_raw),
                    "process_share_raw": float(row.process_share_raw),
                    "process_share": (
                        float(row.process_share_raw) if process_available else np.nan
                    ),
                    "process_available": process_available,
                    "conservation_residual": float(row.conservation_residual),
                }
            )
    output = pd.DataFrame.from_records(records)
    if len(output) != 25 or output[["x_space_id", "heldout_cluster"]].duplicated().any():
        raise AssertionError("cluster-resolved role table must contain 5 X spaces x 5 clusters")
    return output


def load_w1_role_tables(config: FollowupConfig) -> dict[str, pd.DataFrame]:
    connection = duckdb.connect(str(config.source_database), read_only=True)
    try:
        split = connection.execute(
            """
            SELECT
                sw.split_id,
                s.task_id,
                t.alloy,
                t.dataset,
                t.target,
                s.ood_mode,
                s.strategy,
                s.strategy_family,
                s.fold_label,
                s.fold_index,
                s.train_n,
                s.test_n,
                MAX(sw.wax_distance) AS wax_distance,
                SUM(sw.composition_wax_relevance) AS composition_relevance_raw,
                SUM(sw.process_wax_relevance) AS process_relevance_raw
            FROM sample_wax sw
            JOIN splits s USING (split_id)
            JOIN tasks t USING (task_id)
            WHERE sw.analysis_id = ?
            GROUP BY ALL
            """,
            [config.analysis_id],
        ).fetchdf()
        feature_audit = connection.execute(
            """
            SELECT
                fp.split_id,
                s.task_id,
                t.alloy,
                t.target,
                s.ood_mode,
                s.strategy,
                s.fold_index,
                fp.feature_name,
                fp.role,
                fp.active,
                fp.exclusion_reason,
                fp.training_std,
                fp.variance_floor
            FROM feature_preprocessing fp
            JOIN splits s USING (split_id)
            JOIN tasks t USING (task_id)
            WHERE fp.analysis_id = ?
            ORDER BY s.task_id, fp.split_id, fp.feature_name
            """,
            [config.analysis_id],
        ).fetchdf()
    finally:
        connection.close()

    counts = (
        feature_audit.groupby(["split_id", "role"], observed=True)
        .agg(feature_count=("feature_name", "nunique"), active_feature_count=("active", "sum"))
        .reset_index()
    )
    feature_counts = counts.pivot(index="split_id", columns="role", values="feature_count").fillna(0)
    active_counts = counts.pivot(
        index="split_id", columns="role", values="active_feature_count"
    ).fillna(0)
    for role in ("composition", "process"):
        split[f"{role}_feature_count"] = split["split_id"].map(
            feature_counts[role] if role in feature_counts else pd.Series(dtype=float)
        ).fillna(0).astype(int)
        split[f"{role}_active_feature_count"] = split["split_id"].map(
            active_counts[role] if role in active_counts else pd.Series(dtype=float)
        ).fillna(0).astype(int)
        split[f"{role}_available"] = split[f"{role}_feature_count"] > 0
        split[f"{role}_share_raw"] = np.divide(
            split[f"{role}_relevance_raw"],
            split["wax_distance"],
            out=np.zeros(len(split), dtype=float),
            where=split["wax_distance"].to_numpy(dtype=float) > 0,
        )
    split["conservation_residual"] = (
        split["composition_relevance_raw"]
        + split["process_relevance_raw"]
        - split["wax_distance"]
    )
    split["analysis_id"] = config.analysis_id
    split["distance_definition"] = "W1(p=1,q=2)"

    long_records: list[dict[str, object]] = []
    for row in split.to_dict(orient="records"):
        for role in ("composition", "process"):
            available = bool(row[f"{role}_available"])
            long_records.append(
                {
                    "analysis_id": config.analysis_id,
                    "distance_definition": "W1(p=1,q=2)",
                    "split_id": row["split_id"],
                    "task_id": row["task_id"],
                    "alloy": row["alloy"],
                    "dataset": row["dataset"],
                    "target": row["target"],
                    "ood_mode": row["ood_mode"],
                    "strategy": row["strategy"],
                    "strategy_family": row["strategy_family"],
                    "fold_label": row["fold_label"],
                    "fold_index": row["fold_index"],
                    "role": role,
                    "role_available": available,
                    "feature_count": row[f"{role}_feature_count"],
                    "active_feature_count": row[f"{role}_active_feature_count"],
                    "wax_distance": row["wax_distance"],
                    "relevance_raw": row[f"{role}_relevance_raw"],
                    "relevance": row[f"{role}_relevance_raw"] if available else np.nan,
                    "share_raw": row[f"{role}_share_raw"],
                    "share": row[f"{role}_share_raw"] if available else np.nan,
                    "conservation_residual": row["conservation_residual"],
                }
            )
    role_split = pd.DataFrame.from_records(long_records)

    environments: list[dict[str, object]] = []
    group_columns = [
        "task_id", "alloy", "dataset", "target", "ood_mode", "strategy", "strategy_family"
    ]
    for keys, group in split.groupby(group_columns, sort=False, dropna=False):
        common = dict(zip(group_columns, keys, strict=True))
        for role in ("composition", "process"):
            available = bool(group[f"{role}_available"].all())
            total_distance = float(group["wax_distance"].sum())
            relevance = float(group[f"{role}_relevance_raw"].sum())
            share = relevance / total_distance if total_distance > 0 else np.nan
            environments.append(
                {
                    "analysis_id": config.analysis_id,
                    **common,
                    "environment_key": f"{common['ood_mode']}:{common['strategy']}",
                    "role": role,
                    "role_available": available,
                    "n_splits": len(group),
                    "distance_sum": total_distance,
                    "relevance_raw": relevance,
                    "share_raw": share,
                    "share": share if available else np.nan,
                    "fold_share_median": float(group[f"{role}_share_raw"].median()),
                    "fold_share_q25": float(group[f"{role}_share_raw"].quantile(0.25)),
                    "fold_share_q75": float(group[f"{role}_share_raw"].quantile(0.75)),
                }
            )
    role_environment = pd.DataFrame.from_records(environments)

    loco = split[(split["ood_mode"] == "pure_ood") & (split["strategy"] == "loco")]
    task_records: list[dict[str, object]] = []
    for task_id, group in loco.groupby("task_id", sort=False):
        for role_index, role in enumerate(("composition", "process")):
            available = bool(group[f"{role}_available"].all())
            relevance = float(group[f"{role}_relevance_raw"].sum())
            distance = float(group["wax_distance"].sum())
            share = relevance / distance if distance > 0 else np.nan
            low, high = _bootstrap_weighted_share(
                group,
                role,
                draws=config.bootstrap,
                seed=config.random_state + role_index,
            )
            first = group.iloc[0]
            task_records.append(
                {
                    "analysis_id": config.analysis_id,
                    "task_id": task_id,
                    "alloy": first["alloy"],
                    "target": first["target"],
                    "role": role,
                    "role_available": available,
                    "n_folds": len(group),
                    "distance_sum": distance,
                    "relevance_raw": relevance,
                    "share_raw": share,
                    "share": share if available else np.nan,
                    "ci_low": low if available else np.nan,
                    "ci_high": high if available else np.nan,
                }
            )
    task_loco = pd.DataFrame.from_records(task_records)
    role_loco_cluster = build_loco_cluster_role_table(split)
    return {
        "role_split_attribution": role_split,
        "role_environment_summary": role_environment,
        "role_task_loco_summary": task_loco,
        "role_loco_cluster_attribution": role_loco_cluster,
        "feature_role_audit": feature_audit,
        "role_split_wide": split,
    }


def _numeric_with_ids(frame: pd.DataFrame, features: tuple[str, ...], label: str) -> pd.DataFrame:
    if "ID" not in frame.columns:
        raise ValueError(f"{label} split has no ID column")
    output = frame.copy()
    output["ID"] = output["ID"].map(normalize_sample_id)
    if output["ID"].duplicated().any():
        raise ValueError(f"{label} split contains duplicate IDs")
    output.index = pd.Index(output["ID"], name="sample_id")
    output.loc[:, features] = output.loc[:, features].apply(pd.to_numeric, errors="coerce")
    return output


def compute_w2_uwax(config: FollowupConfig, w1_split: pd.DataFrame) -> pd.DataFrame:
    output_path = config.source_data_dir / "uwax_role_attribution.csv"
    if output_path.is_file() and not config.force:
        cached = pd.read_csv(output_path)
        if set(cached["task_id"]) == set(TASK_IDS) and len(cached) == 40:
            return cached

    jobs = discover_split_jobs(
        config.splits_root,
        project_root=config.project_root,
        modes=["pure_ood"],
        strategies=["loco"],
        folds=[0, 1, 2, 3, 4],
    )
    jobs = [job for job in jobs if _formal_task_id(job) in TASK_IDS]
    if len(jobs) != 40:
        raise RuntimeError(f"expected 40 formal LOCO jobs, found {len(jobs)}")
    split_lookup = {
        (str(row.task_id), int(row.fold_index)): str(row.split_id)
        for row in w1_split.itertuples()
        if row.ood_mode == "pure_ood" and row.strategy == "loco"
    }
    records: list[dict[str, object]] = []
    pipeline = WaxPipeline(
        preprocess=PreprocessConfig(
            scaler="standard",
            missing="median",
            fit_scope="train",
            variance_floor_abs=0.0,
            variance_floor_rel=1e-8,
        ),
        ot=OTConfig(solver="exact", p=2.0, q=2.0, max_iter=1_000_000),
        attribution=AttributionConfig(mode="gradient"),
        uwax=UWaXConfig(enabled=True, random_state=config.random_state),
        device="cpu",
    )
    for index, job in enumerate(jobs, start=1):
        task_id = _formal_task_id(job)
        if task_id is None:
            raise RuntimeError(f"formal task mapping unexpectedly missing for {job.key}")
        train, test = load_split_frames(job)
        source = _numeric_with_ids(train, job.feature_columns, "train")
        target = _numeric_with_ids(test, job.feature_columns, "test")
        result = pipeline.analyze(source, target, feature_cols=job.feature_columns)
        active_features = tuple(result.feature_relevance.index.astype(str))
        groups = {
            role: [feature for feature in active_features if job.feature_roles[feature] == role]
            for role in ("composition", "process")
        }
        groups = {role: values for role, values in groups.items() if values}
        uwax = result.uwax(groups)
        comp = float(uwax.subspace_relevance.get("composition", 0.0))
        proc = float(uwax.subspace_relevance.get("process", 0.0))
        process_available = any(role == "process" for role in job.feature_roles.values())
        split_id = split_lookup[(task_id, int(job.fold_index))]
        records.append(
            {
                "analysis_id": config.w2_analysis_id,
                "split_id": split_id,
                "task_id": task_id,
                "alloy": job.alloy,
                "target": job.target,
                "fold_index": int(job.fold_index),
                "p": 2.0,
                "q": 2.0,
                "wax_distance": float(result.distance),
                "composition_relevance": comp,
                "process_relevance_raw": proc,
                "process_relevance": proc if process_available else np.nan,
                "composition_share": comp / result.distance if result.distance > 0 else 0.0,
                "process_share_raw": proc / result.distance if result.distance > 0 else 0.0,
                "process_share": (
                    proc / result.distance if process_available and result.distance > 0 else np.nan
                ),
                "process_available": process_available,
                "active_feature_count": len(active_features),
                "composition_active_feature_count": len(groups.get("composition", [])),
                "process_active_feature_count": len(groups.get("process", [])),
                "conservation_residual": comp + proc - float(result.distance),
                "orthogonality_error": float(uwax.orthogonality_error),
            }
        )
        print(f"W2 U-WaX {index:02d}/{len(jobs)}: {task_id} fold {job.fold_index}")
    return pd.DataFrame.from_records(records)


def compare_w1_w2(w1_split: pd.DataFrame, w2: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    w1 = w1_split[
        (w1_split["ood_mode"] == "pure_ood") & (w1_split["strategy"] == "loco")
    ][["split_id", "task_id", "fold_index", "composition_share_raw"]]
    comparison = w1.merge(
        w2[["split_id", "composition_share", "process_available"]],
        on="split_id",
        validate="one_to_one",
    ).rename(
        columns={
            "composition_share_raw": "w1_composition_share",
            "composition_share": "w2_composition_share",
        }
    )
    difference = comparison["w2_composition_share"] - comparison["w1_composition_share"]
    rho, p_value = spearmanr(
        comparison["w1_composition_share"], comparison["w2_composition_share"]
    )
    statistics = {
        "n_loco_folds": int(len(comparison)),
        "spearman_r": float(rho),
        "spearman_p": float(p_value),
        "mean_absolute_share_difference": float(np.mean(np.abs(difference))),
        "max_absolute_share_difference": float(np.max(np.abs(difference))),
    }
    return comparison, statistics

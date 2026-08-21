from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from scripts.ood_wax_analysis.predictions import normalize_sample_id
from scripts.ood_wax_analysis.splits import SplitJob, load_split_frames
from scripts.ood_wax_analysis.task_scope import job_task_id

from .models import TrainOnlyPreprocessor, stable_hash
from .policies import (
    compute_wax_diagnostics,
    random_scores,
    select_highest,
    wax_contribution_scores,
)
from .schema import ModelComparisonConfig, PartitionSpec


def _rank(seed: int, purpose: str, sample_id: str) -> str:
    return hashlib.sha256(f"{purpose}|{seed}|{sample_id}".encode("utf-8")).hexdigest()


def _ordered_ids(ids: Iterable[str], seed: int, purpose: str) -> list[str]:
    return sorted(map(str, ids), key=lambda value: (_rank(seed, purpose, value), value))


def _normalize_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if "ID" not in frame:
        raise ValueError(f"{label} split has no ID column")
    output = frame.copy()
    output["ID"] = output["ID"].map(normalize_sample_id)
    if output["ID"].duplicated().any():
        raise ValueError(f"{label} contains duplicate IDs")
    return output.set_index("ID", drop=False)


def _held_out_cluster(job: SplitJob) -> int:
    payload = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    for entry in payload.get("folds", []):
        if int(entry.get("fold_index", -1)) == int(job.fold_index):
            return int(entry.get("held_out_cluster_id", job.fold_index))
    if job.fold_index is None:
        raise ValueError("acquisition requires a LOCO fold")
    return int(job.fold_index)


@dataclass(frozen=True, slots=True)
class AcquisitionManifest:
    manifest_id: str
    task_id: str
    alloy: str
    target: str
    loco_cluster: int
    partition_seed: int
    randcv_seed: int
    feature_columns: tuple[str, ...]
    t0_ids: tuple[str, ...]
    pool_ids: tuple[str, ...]
    evaluation_ids: tuple[str, ...]
    randcv_ids: tuple[str, ...]
    source_manifest: str

    def assert_disjoint(self) -> None:
        roles = {
            "t0": set(self.t0_ids),
            "pool": set(self.pool_ids),
            "evaluation": set(self.evaluation_ids),
            "randcv": set(self.randcv_ids),
        }
        names = tuple(roles)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                overlap = roles[left] & roles[right]
                if overlap:
                    raise ValueError(f"manifest roles {left}/{right} overlap: {sorted(overlap)[:5]}")


@dataclass(slots=True)
class ManifestBundle:
    manifest: AcquisitionManifest
    t0: pd.DataFrame
    pool: pd.DataFrame
    evaluation: pd.DataFrame
    randcv: pd.DataFrame

    def __post_init__(self) -> None:
        self.manifest.assert_disjoint()
        expected = (
            set(self.manifest.t0_ids), set(self.manifest.pool_ids),
            set(self.manifest.evaluation_ids), set(self.manifest.randcv_ids),
        )
        actual = (set(self.t0.index), set(self.pool.index), set(self.evaluation.index), set(self.randcv.index))
        if expected != actual:
            raise ValueError("materialized frames do not match manifest IDs")

    def features(self, frame: pd.DataFrame) -> pd.DataFrame:
        missing = [column for column in self.manifest.feature_columns if column not in frame]
        if missing:
            raise KeyError(f"missing acquisition features: {missing}")
        output = frame.loc[:, self.manifest.feature_columns].apply(pd.to_numeric, errors="coerce")
        if self.manifest.target in output:
            raise RuntimeError("target leaked into acquisition feature view")
        return output

    def target_values(self, frame: pd.DataFrame, *, label: str) -> np.ndarray:
        if self.manifest.target not in frame:
            raise KeyError(f"{label} is missing target {self.manifest.target}")
        values = pd.to_numeric(frame[self.manifest.target], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{label} targets must be finite")
        return values


def build_manifest_bundle(job: SplitJob, partition: PartitionSpec, partition_seed: int) -> ManifestBundle:
    if job.strategy != "loco":
        raise ValueError("model comparison requires LOCO jobs")
    train_raw, heldout_raw = load_split_frames(job)
    train = _normalize_frame(train_raw, "LOCO train")
    heldout = _normalize_frame(heldout_raw, "LOCO heldout")
    if set(train.index) & set(heldout.index) or min(len(train), len(heldout)) < 2:
        raise ValueError("LOCO train/heldout must be disjoint and contain at least two rows")
    rand_count = max(1, min(len(train) - 1, math.ceil(len(train) * partition.randcv_fraction)))
    ordered_train = _ordered_ids(train.index, partition.randcv_seed, f"{job.key}|randcv")
    rand_ids = tuple(ordered_train[:rand_count])
    t0_ids = tuple(sample_id for sample_id in train.index if sample_id not in set(rand_ids))
    pool_count = max(1, min(len(heldout) - 1, math.ceil(len(heldout) * partition.pool_fraction)))
    ordered_heldout = _ordered_ids(heldout.index, partition_seed, f"{job.key}|pool")
    pool_ids = tuple(ordered_heldout[:pool_count])
    evaluation_ids = tuple(sample_id for sample_id in heldout.index if sample_id not in set(pool_ids))
    identity = {
        "schema_version": 1,
        "job_key": job.key,
        "train_identity": job.train_identity,
        "test_identity": job.test_identity,
        "partition_seed": int(partition_seed),
        "randcv_seed": partition.randcv_seed,
        "pool_fraction": partition.pool_fraction,
        "randcv_fraction": partition.randcv_fraction,
        "t0_ids": list(t0_ids),
        "pool_ids": list(pool_ids),
        "evaluation_ids": list(evaluation_ids),
        "randcv_ids": list(rand_ids),
    }
    manifest = AcquisitionManifest(
        manifest_id=stable_hash(identity), task_id=job_task_id(job), alloy=job.alloy,
        target=job.target, loco_cluster=_held_out_cluster(job), partition_seed=int(partition_seed),
        randcv_seed=partition.randcv_seed, feature_columns=job.feature_columns,
        t0_ids=t0_ids, pool_ids=pool_ids, evaluation_ids=evaluation_ids,
        randcv_ids=rand_ids, source_manifest=str(job.manifest_path),
    )
    return ManifestBundle(
        manifest, train.loc[list(t0_ids)].copy(), heldout.loc[list(pool_ids)].copy(),
        heldout.loc[list(evaluation_ids)].copy(), train.loc[list(rand_ids)].copy(),
    )


def canonical_selection_rows(
    source_path: str | Path,
    bundles: Iterable[ManifestBundle],
) -> list[dict[str, Any]]:
    """Audit RF-seed invariance and return one model-independent WaX/random sequence."""

    source_path = Path(source_path)
    frame = pd.read_csv(source_path)
    required = {
        "run_id", "manifest_id", "task_id", "loco_cluster", "partition_seed",
        "acquisition_seed", "model_seed", "policy", "round", "budget_count",
        "selection_rank", "sample_id", "score", "score_definition", "wax_raw_relevance",
        "wax_share", "wax_intensity",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"historical selection source is missing columns: {missing}")
    frame = frame[frame["policy"].isin(["wax_contribution", "random"])].copy()
    sort_columns = ["round", "selection_rank", "sample_id"]
    keys = ["manifest_id", "policy", "acquisition_seed"]
    sequences = (
        frame.sort_values(sort_columns)
        .groupby(keys + ["model_seed"], dropna=False)["sample_id"]
        .apply(tuple)
        .reset_index()
    )
    variability = sequences.groupby(keys)["sample_id"].nunique()
    if not variability.eq(1).all():
        offenders = variability[variability.ne(1)].index.tolist()[:5]
        raise RuntimeError(f"canonical selection audit failed for {offenders}")
    bundle_by_id = {bundle.manifest.manifest_id: bundle for bundle in bundles}
    expected = set(bundle_by_id)
    if set(frame["manifest_id"].unique()) != expected:
        missing_ids = sorted(expected - set(frame["manifest_id"].unique()))
        extra_ids = sorted(set(frame["manifest_id"].unique()) - expected)
        raise RuntimeError(f"historical/current manifest mismatch: missing={missing_ids[:3]}, extra={extra_ids[:3]}")
    source_hash = hashlib.sha256(source_path.read_bytes()).hexdigest()
    chosen = frame[frame["model_seed"] == frame["model_seed"].min()].copy()
    chosen["budget_before"] = chosen["budget_count"] - chosen.groupby(
        ["manifest_id", "policy", "acquisition_seed", "round"]
    )["sample_id"].transform("size")
    rows: list[dict[str, Any]] = []
    for record in chosen.to_dict(orient="records"):
        canonical_id = stable_hash(
            {key: record[key] for key in ["manifest_id", "policy", "acquisition_seed", "round", "sample_id"]}
        )
        rows.append(
            {
                "canonical_id": canonical_id,
                "manifest_id": record["manifest_id"], "task_id": record["task_id"],
                "loco_cluster": int(record["loco_cluster"]),
                "partition_seed": int(record["partition_seed"]), "policy": record["policy"],
                "acquisition_seed": int(record["acquisition_seed"]), "round": int(record["round"]),
                "budget_before": int(record["budget_before"]), "budget_count": int(record["budget_count"]),
                "selection_rank": int(record["selection_rank"]), "sample_id": str(record["sample_id"]),
                "score": float(record["score"]), "score_definition": str(record["score_definition"]),
                "wax_raw_relevance": float(record["wax_raw_relevance"]),
                "wax_share": float(record["wax_share"]), "wax_intensity": float(record["wax_intensity"]),
                "source_model_seed": int(record["model_seed"]), "source_run_id": str(record["run_id"]),
                "source_sha256": source_hash,
            }
        )
    return rows


def _canonical_budget_targets(pool_size: int, fractions: Iterable[float]) -> tuple[int, ...]:
    targets = {
        0 if fraction == 0 else min(pool_size, int(math.ceil(pool_size * fraction)))
        for fraction in fractions
    }
    targets.add(0)
    return tuple(sorted(targets))


def _canonical_preprocessor(config: ModelComparisonConfig) -> TrainOnlyPreprocessor:
    return TrainOnlyPreprocessor(
        missing=config.preprocessing.missing,
        variance_floor_abs=config.preprocessing.variance_floor_abs,
        variance_floor_rel=config.preprocessing.variance_floor_rel,
    )


def recompute_canonical_selection_rows(
    bundles: Iterable[ManifestBundle],
    config: ModelComparisonConfig,
) -> list[dict[str, Any]]:
    """Build model-independent WaX/random sequences without accessing labels."""

    records: list[dict[str, Any]] = []
    policies = (
        ("wax_contribution", (config.seeds.acquisition_seed,)),
        ("random", config.seeds.random_acquisition_seeds),
    )
    provenance = stable_hash(
        {
            "schema_version": config.schema_version,
            "mode": "recompute",
            "budgets": config.budgets.fractions,
            "preprocessing": {
                "missing": config.preprocessing.missing,
                "variance_floor_abs": config.preprocessing.variance_floor_abs,
                "variance_floor_rel": config.preprocessing.variance_floor_rel,
            },
            "wax": {
                "solver": config.wax.solver,
                "reg": config.wax.reg,
                "tol": config.wax.tol,
                "max_iter": config.wax.max_iter,
                "p": 1,
                "q": 2,
            },
        }
    )
    for bundle in bundles:
        manifest = bundle.manifest
        targets = _canonical_budget_targets(len(bundle.pool), config.budgets.fractions)
        for policy, seeds in policies:
            for acquisition_seed in seeds:
                selected_ids: list[str] = []
                for round_index, target_budget in enumerate(targets[1:], start=1):
                    # Selection scores are computed from the state before this acquisition
                    # round. The legacy workflow therefore used state round 0 for the
                    # samples recorded as round 1, state round 1 for recorded round 2, etc.
                    state_round_index = round_index - 1
                    remaining = [
                        sample_id
                        for sample_id in manifest.pool_ids
                        if sample_id not in set(selected_ids)
                    ]
                    count = target_budget - len(selected_ids)
                    if policy == "wax_contribution":
                        selected_frame = (
                            bundle.pool.loc[selected_ids]
                            if selected_ids
                            else bundle.pool.iloc[:0]
                        )
                        train_raw = pd.concat([bundle.t0, selected_frame], axis=0)
                        preprocessor = _canonical_preprocessor(config)
                        train_x = preprocessor.fit_transform(bundle.features(train_raw))
                        candidate_x = preprocessor.transform(
                            bundle.features(bundle.pool.loc[remaining])
                        )
                        scores = wax_contribution_scores(
                            compute_wax_diagnostics(train_x, candidate_x, config.wax),
                            candidate_x.index,
                        )
                    else:
                        scores = random_scores(
                            pd.Index(remaining), acquisition_seed, state_round_index
                        )
                    selected_batch = select_highest(
                        scores,
                        count,
                        acquisition_seed=acquisition_seed,
                        round_index=state_round_index,
                    )
                    budget_before = len(selected_ids)
                    for selection_rank, sample_id in enumerate(selected_batch, start=1):
                        score = scores.loc[sample_id]
                        identity = {
                            "manifest_id": manifest.manifest_id,
                            "policy": policy,
                            "acquisition_seed": acquisition_seed,
                            "round": round_index,
                            "sample_id": sample_id,
                        }
                        records.append(
                            {
                                "canonical_id": stable_hash(identity),
                                "manifest_id": manifest.manifest_id,
                                "task_id": manifest.task_id,
                                "loco_cluster": manifest.loco_cluster,
                                "partition_seed": manifest.partition_seed,
                                "policy": policy,
                                "acquisition_seed": acquisition_seed,
                                "round": round_index,
                                "budget_before": budget_before,
                                "budget_count": target_budget,
                                "selection_rank": selection_rank,
                                "sample_id": sample_id,
                                "score": float(score["score"]),
                                "score_definition": str(score["score_definition"]),
                                "wax_raw_relevance": float(score["wax_raw_relevance"]),
                                "wax_share": float(score["wax_share"]),
                                "wax_intensity": float(score["wax_intensity"]),
                                "source_model_seed": -1,
                                "source_run_id": "recomputed_from_manifest",
                                "source_sha256": provenance,
                            }
                        )
                    selected_ids.extend(selected_batch)
                if len(selected_ids) != targets[-1] or len(selected_ids) != len(set(selected_ids)):
                    raise RuntimeError("recomputed canonical selection is incomplete or duplicated")
    if not records:
        raise ValueError("cannot recompute canonical selections without manifest bundles")
    return records

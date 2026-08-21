from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

import pandas as pd

from .models import MODEL_NAMES


POLICY_NAMES = ("wax_contribution", "uncertainty", "random")
MODEL_COMPARISON_SCHEMA_VERSION = 3


def _tuple(raw: Any, cast: type = str) -> tuple:
    return tuple(cast(value) for value in (raw or ()))


@dataclass(frozen=True, slots=True)
class PartitionSpec:
    pool_fraction: float = 0.5
    partition_seeds: tuple[int, ...] = (17, 29, 43)
    randcv_fraction: float = 0.2
    randcv_seed: int = 314159

    def __post_init__(self) -> None:
        if not 0 < self.pool_fraction < 1 or not 0 < self.randcv_fraction < 1:
            raise ValueError("pool and RandCV fractions must be strictly between zero and one")
        if not self.partition_seeds:
            raise ValueError("partition seeds must not be empty")


@dataclass(frozen=True, slots=True)
class BudgetSpec:
    fractions: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4)

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.fractions))) != self.fractions or self.fractions[0] != 0.0:
            raise ValueError("budgets must be sorted, unique, and start at zero")
        if any(value < 0 or value > 1 for value in self.fractions):
            raise ValueError("budget fractions must lie in [0, 1]")


@dataclass(frozen=True, slots=True)
class CommitteeSpec:
    seeds: tuple[int, ...] = tuple(range(42, 52))

    def __post_init__(self) -> None:
        if len(self.seeds) != 10 or len(set(self.seeds)) != 10:
            raise ValueError("formal committees require ten unique seeds")


@dataclass(frozen=True, slots=True)
class SeedSpec:
    acquisition_seed: int = 101
    random_acquisition_seeds: tuple[int, ...] = (101, 211, 307)

    def __post_init__(self) -> None:
        if len(self.random_acquisition_seeds) != 3:
            raise ValueError("formal random acquisition requires three seeds")


@dataclass(frozen=True, slots=True)
class PreprocessSpec:
    missing: str = "median"
    variance_floor_abs: float = 0.0
    variance_floor_rel: float = 1e-8


@dataclass(frozen=True, slots=True)
class WaxSpec:
    solver: str = "exact"
    reg: float | None = None
    tol: float = 1e-8
    max_iter: int = 1_000_000

    def __post_init__(self) -> None:
        if self.solver != "exact":
            raise ValueError("formal model comparison requires exact OT")
        if self.tol <= 0 or self.max_iter <= 0:
            raise ValueError("WaX tolerance and iteration limit must be positive")


@dataclass(frozen=True, slots=True)
class RuntimeSpec:
    resume: bool = True
    fail_fast: bool = False
    max_workers: int = 4
    estimator_threads: int = 1
    max_retries: int = 2

    def __post_init__(self) -> None:
        if min(self.max_workers, self.estimator_threads) <= 0 or self.max_retries < 0:
            raise ValueError("runtime workers/threads must be positive and retries non-negative")


@dataclass(frozen=True, slots=True)
class ModelComparisonConfig:
    project_root: Path
    splits_root: Path
    output_dir: Path
    historical_selection_source: Path | None
    task_ids: tuple[str, ...]
    folds: tuple[int, ...]
    models: tuple[str, ...] = MODEL_NAMES
    policies: tuple[str, ...] = POLICY_NAMES
    partition: PartitionSpec = field(default_factory=PartitionSpec)
    budgets: BudgetSpec = field(default_factory=BudgetSpec)
    committee: CommitteeSpec = field(default_factory=CommitteeSpec)
    seeds: SeedSpec = field(default_factory=SeedSpec)
    preprocessing: PreprocessSpec = field(default_factory=PreprocessSpec)
    wax: WaxSpec = field(default_factory=WaxSpec)
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)
    tuning_seed: int = 314159
    canonical_selection_mode: str = "recompute"
    schema_version: int = MODEL_COMPARISON_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MODEL_COMPARISON_SCHEMA_VERSION:
            raise ValueError("unsupported model-comparison schema version")
        if set(self.models) != set(MODEL_NAMES) or len(self.models) != len(MODEL_NAMES):
            raise ValueError(f"formal model list must be exactly {MODEL_NAMES}")
        if set(self.policies) != set(POLICY_NAMES) or len(self.policies) != len(POLICY_NAMES):
            raise ValueError(f"formal policy list must be exactly {POLICY_NAMES}")
        if len(self.task_ids) != 8 or self.folds != tuple(range(5)):
            raise ValueError("formal scope requires eight tasks and LOCO folds 0-4")
        if self.tuning_seed != 314159:
            raise ValueError("formal T0-only tuning seed must be 314159")
        if self.canonical_selection_mode not in {"recompute", "historical"}:
            raise ValueError("canonical selection mode must be recompute or historical")
        if self.canonical_selection_mode == "historical" and self.historical_selection_source is None:
            raise ValueError("historical canonical selection mode requires a source CSV")

    @property
    def trajectories_per_block(self) -> int:
        return 2 + len(self.seeds.random_acquisition_seeds)

    @property
    def expected_trajectory_count(self) -> int:
        return (
            len(self.models)
            * len(self.task_ids)
            * len(self.folds)
            * len(self.partition.partition_seeds)
            * self.trajectories_per_block
        )

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ("project_root", "splits_root", "output_dir"):
            payload[key] = str(payload[key])
        source = payload["historical_selection_source"]
        payload["historical_selection_source"] = None if source is None else str(source)
        return payload

    @property
    def config_hash(self) -> str:
        text = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve(root: Path, raw: Any) -> Path:
    path = Path(str(raw))
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_model_comparison_config(path: str | Path) -> ModelComparisonConfig:
    config_path = Path(path).resolve()
    try:
        import yaml
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyYAML is required for acquisition configuration") from exc
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("model-comparison config root must be a mapping")
    base = config_path.parent.parent if config_path.parent.name == "configs" else Path.cwd()
    project = _resolve(base, raw.get("project_root", "."))
    partition_raw = dict(raw.get("partition", {}))
    budget_raw = dict(raw.get("budgets", {}))
    committee_raw = dict(raw.get("committee", {}))
    seed_raw = dict(raw.get("seeds", {}))
    prep_raw = dict(raw.get("preprocessing", {}))
    wax_raw = dict(raw.get("wax", {}))
    runtime_raw = dict(raw.get("runtime", {}))
    historical_raw = raw.get("historical_selection_source")
    return ModelComparisonConfig(
        project_root=project,
        splits_root=_resolve(project, raw.get("splits_root", "output/ood_splits")),
        output_dir=_resolve(project, raw.get("output_dir", "output/acquisition/model_comparison")),
        historical_selection_source=(
            None if historical_raw is None else _resolve(project, historical_raw)
        ),
        task_ids=_tuple(raw.get("task_ids")),
        folds=_tuple(raw.get("folds"), int),
        models=_tuple(raw.get("models", MODEL_NAMES)),
        policies=_tuple(raw.get("policies", POLICY_NAMES)),
        partition=PartitionSpec(
            pool_fraction=float(partition_raw.get("pool_fraction", 0.5)),
            partition_seeds=_tuple(partition_raw.get("partition_seeds", (17, 29, 43)), int),
            randcv_fraction=float(partition_raw.get("randcv_fraction", 0.2)),
            randcv_seed=int(partition_raw.get("randcv_seed", 314159)),
        ),
        budgets=BudgetSpec(_tuple(budget_raw.get("fractions", (0, 0.05, 0.1, 0.2, 0.4)), float)),
        committee=CommitteeSpec(_tuple(committee_raw.get("seeds", range(42, 52)), int)),
        seeds=SeedSpec(
            acquisition_seed=int(seed_raw.get("acquisition", 101)),
            random_acquisition_seeds=_tuple(
                seed_raw.get("random_acquisition", (101, 211, 307)), int
            ),
        ),
        preprocessing=PreprocessSpec(
            missing=str(prep_raw.get("missing", "median")),
            variance_floor_abs=float(prep_raw.get("variance_floor_abs", 0.0)),
            variance_floor_rel=float(prep_raw.get("variance_floor_rel", 1e-8)),
        ),
        wax=WaxSpec(
            solver=str(wax_raw.get("solver", "exact")),
            reg=wax_raw.get("reg"),
            tol=float(wax_raw.get("tol", 1e-8)),
            max_iter=int(wax_raw.get("max_iter", 1_000_000)),
        ),
        runtime=RuntimeSpec(
            resume=bool(runtime_raw.get("resume", True)),
            fail_fast=bool(runtime_raw.get("fail_fast", False)),
            max_workers=int(runtime_raw.get("max_workers", 4)),
            estimator_threads=int(runtime_raw.get("estimator_threads", 1)),
            max_retries=int(runtime_raw.get("max_retries", 2)),
        ),
        tuning_seed=int(raw.get("tuning_seed", 314159)),
        canonical_selection_mode=str(raw.get("canonical_selection_mode", "recompute")),
        schema_version=int(raw.get("schema_version", MODEL_COMPARISON_SCHEMA_VERSION)),
    )


TABLE_SCHEMAS: dict[str, list[str]] = {
    "model_tuning": [
        "task_id", "loco_cluster", "model_name", "t0_ids_hash", "feature_hash",
        "target_name", "grid_hash", "tuning_seed", "n_splits", "best_params",
        "best_cv_mae", "candidate_count", "fold_scores", "cache_key", "parameter_hash",
    ],
    "canonical_selection_manifest": [
        "canonical_id", "manifest_id", "task_id", "loco_cluster", "partition_seed",
        "policy", "acquisition_seed", "round", "budget_before", "budget_count",
        "selection_rank", "sample_id", "score", "score_definition",
        "wax_raw_relevance", "wax_share", "wax_intensity", "source_model_seed",
        "source_run_id", "source_sha256",
    ],
    "model_acquisition_runs": [
        "trajectory_id", "manifest_id", "task_id", "alloy", "target", "loco_cluster",
        "partition_seed", "model_name", "policy", "acquisition_seed", "round",
        "budget_count", "budget_fraction", "pool_size_initial", "train_size",
        "evaluation_size", "randcv_size", "mae", "rmse", "randcv_mae",
        "relative_mae", "relative_evaluation_mae", "relative_randcv_mae",
        "t0_nmae", "t0_scale", "t0_scale_method",
        "ood_degradation_ratio", "ood_gap", "ood_gap_closure",
        "wx_evaluation_reference", "wx_evaluation_closure",
        "wx_randcv_reference", "wx_randcv_closure",
        "wx_reference", "wx_closure", "local_support_reference",
        "preprocess_fit_ids_hash",
        "reference_scaler_hash", "model_parameter_hash", "committee_hash",
        "selected_batch_ids", "selected_ids_hash", "status",
    ],
    "model_metric_summary": [
        "trajectory_id", "manifest_id", "task_id", "loco_cluster", "partition_seed",
        "model_name", "policy", "acquisition_seed", "round", "budget_count",
        "budget_fraction", "evaluation_split", "metric", "value", "n_samples",
        "direction",
    ],
    "model_selection_events": [
        "trajectory_id", "manifest_id", "task_id", "loco_cluster", "partition_seed",
        "model_name", "policy", "acquisition_seed", "round", "budget_before",
        "budget_count", "selection_rank", "sample_id", "score", "score_definition",
        "wax_raw_relevance", "wax_share", "wax_intensity", "prediction_sd",
        "revealed_after_selection",
    ],
    "failure_log": [
        "failure_id", "trajectory_id", "manifest_id", "task_id", "loco_cluster",
        "partition_seed", "model_name", "policy", "acquisition_seed", "round",
        "error_type", "message", "traceback", "attempt", "retryable",
    ],
}

TABLE_KEYS = {
    "model_tuning": ["task_id", "loco_cluster", "model_name"],
    "canonical_selection_manifest": [
        "manifest_id", "policy", "acquisition_seed", "round", "sample_id"
    ],
    "model_acquisition_runs": ["trajectory_id", "budget_count"],
    "model_metric_summary": [
        "trajectory_id", "budget_count", "evaluation_split", "metric"
    ],
    "model_selection_events": ["trajectory_id", "round", "sample_id"],
    "failure_log": ["failure_id"],
}


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


class CsvResultStore:
    def __init__(self, config: ModelComparisonConfig, environment: Mapping[str, Any]) -> None:
        self.config = config
        self.output_dir = config.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(exist_ok=True)
        self._lock = threading.RLock()
        run_config = self.output_dir / "run_config.json"
        if run_config.is_file():
            existing = json.loads(run_config.read_text(encoding="utf-8"))
            if existing.get("config_hash") != config.config_hash:
                raise ValueError("output directory contains a different model-comparison config")
            if not config.runtime.resume:
                raise FileExistsError("output exists and resume is disabled")
        else:
            atomic_json(run_config, {"config_hash": config.config_hash, "config": config.as_dict()})
        atomic_json(self.output_dir / "environment.json", dict(environment))
        atomic_json(
            self.output_dir / "schema.json",
            {"schema_version": MODEL_COMPARISON_SCHEMA_VERSION, "tables": TABLE_SCHEMAS, "keys": TABLE_KEYS},
        )
        self._keys: dict[str, set[tuple[str, ...]]] = {}
        for table, columns in TABLE_SCHEMAS.items():
            table_path = self.path(table)
            if not table_path.exists():
                pd.DataFrame(columns=columns).to_csv(table_path, index=False)
            existing = pd.read_csv(table_path, usecols=TABLE_KEYS[table], dtype=str)
            self._keys[table] = {
                tuple(str(row[key]) for key in TABLE_KEYS[table])
                for row in existing.to_dict(orient="records")
            }

    def path(self, table: str) -> Path:
        if table not in TABLE_SCHEMAS:
            raise KeyError(f"unknown model-comparison table: {table}")
        return self.output_dir / f"{table}.csv"

    def upsert(self, table: str, rows: Iterable[Mapping[str, Any]]) -> int:
        with self._lock:
            frame = pd.DataFrame.from_records(list(rows))
            if frame.empty:
                return 0
            missing = [column for column in TABLE_SCHEMAS[table] if column not in frame]
            if missing:
                raise ValueError(f"{table} rows are missing columns: {missing}")
            frame = frame.loc[:, TABLE_SCHEMAS[table]]
            keys = TABLE_KEYS[table]
            known = self._keys[table]
            pending: set[tuple[str, ...]] = set()
            keep = []
            for row in frame.to_dict(orient="records"):
                identity = tuple(str(row[key]) for key in keys)
                fresh = identity not in known and identity not in pending
                keep.append(fresh)
                if fresh:
                    pending.add(identity)
            frame = frame.loc[keep]
            if frame.empty:
                return 0
            frame.to_csv(self.path(table), mode="a", header=False, index=False)
            known.update(pending)
            return len(frame)

    def checkpoint_path(self, trajectory_id: str) -> Path:
        return self.checkpoint_dir / f"{trajectory_id}.json"

    def load_checkpoint(self, trajectory_id: str) -> dict[str, Any] | None:
        path = self.checkpoint_path(trajectory_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None

    def save_checkpoint(self, trajectory_id: str, payload: Mapping[str, Any]) -> None:
        with self._lock:
            atomic_json(self.checkpoint_path(trajectory_id), {"trajectory_id": trajectory_id, **payload})

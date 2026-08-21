from __future__ import annotations

import argparse
import json
import shutil
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_PROJECT_ROOT))
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from wax.acquisition.manifests import ManifestBundle  # noqa: E402
from wax.acquisition.models import TrainOnlyPreprocessor, ids_hash, stable_hash  # noqa: E402
from wax.acquisition.policies import wax_distance  # noqa: E402
from wax.acquisition.runner import discover_bundles  # noqa: E402
from wax.acquisition.schema import (  # noqa: E402
    MODEL_COMPARISON_SCHEMA_VERSION,
    TABLE_KEYS,
    TABLE_SCHEMAS,
    ModelComparisonConfig,
    atomic_json,
    load_model_comparison_config,
)


SOURCE_SCHEMA_VERSION = 2
OOD_RTOL = 1e-8
OOD_ATOL = 1e-10
CORE_TABLES = (
    "model_tuning",
    "canonical_selection_manifest",
    "model_acquisition_runs",
    "model_metric_summary",
    "model_selection_events",
    "failure_log",
)


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _preprocessor(config: ModelComparisonConfig) -> TrainOnlyPreprocessor:
    return TrainOnlyPreprocessor(
        missing=config.preprocessing.missing,
        variance_floor_abs=config.preprocessing.variance_floor_abs,
        variance_floor_rel=config.preprocessing.variance_floor_rel,
    )


def _parse_batch(value: object, *, trajectory_id: str, budget_count: int) -> list[str]:
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"trajectory {trajectory_id} budget {budget_count} has invalid selected_batch_ids"
        ) from exc
    if not isinstance(parsed, list):
        raise ValueError(
            f"trajectory {trajectory_id} budget {budget_count} selected_batch_ids is not a list"
        )
    return [str(sample_id) for sample_id in parsed]


def reconstruct_selected_states(
    runs: pd.DataFrame,
    bundles_by_manifest: Mapping[str, ManifestBundle],
) -> dict[tuple[str, str], tuple[str, ...]]:
    required = {
        "trajectory_id",
        "manifest_id",
        "round",
        "budget_count",
        "selected_batch_ids",
        "selected_ids_hash",
    }
    missing = sorted(required.difference(runs.columns))
    if missing:
        raise ValueError(f"source runs are missing columns: {missing}")
    states: dict[tuple[str, str], tuple[str, ...]] = {}
    for trajectory_id, group in runs.groupby("trajectory_id", sort=False):
        ordered = group.sort_values(["round", "budget_count"])
        manifest_ids = ordered["manifest_id"].astype(str).unique()
        if len(manifest_ids) != 1:
            raise ValueError(f"trajectory {trajectory_id} changes manifest_id")
        manifest_id = str(manifest_ids[0])
        if manifest_id not in bundles_by_manifest:
            raise ValueError(f"trajectory {trajectory_id} references unknown manifest {manifest_id}")
        bundle = bundles_by_manifest[manifest_id]
        pool_ids = set(bundle.manifest.pool_ids)
        selected: list[str] = []
        for row in ordered.itertuples(index=False):
            budget_count = int(row.budget_count)
            batch = _parse_batch(
                row.selected_batch_ids,
                trajectory_id=str(trajectory_id),
                budget_count=budget_count,
            )
            selected.extend(batch)
            if len(selected) != budget_count:
                raise ValueError(
                    f"trajectory {trajectory_id} budget {budget_count} reconstructs "
                    f"{len(selected)} selected IDs"
                )
            if len(selected) != len(set(selected)):
                raise ValueError(f"trajectory {trajectory_id} selects a sample more than once")
            if not set(selected).issubset(pool_ids):
                raise ValueError(f"trajectory {trajectory_id} selects IDs outside its pool")
            observed_hash = str(row.selected_ids_hash)
            expected_hash = ids_hash(selected)
            if observed_hash != expected_hash:
                raise ValueError(
                    f"trajectory {trajectory_id} budget {budget_count} selected_ids_hash mismatch"
                )
            key = (manifest_id, observed_hash)
            state = tuple(selected)
            existing = states.setdefault(key, state)
            if existing != state:
                raise ValueError(f"geometry state {key} maps to two selected-ID sequences")
    return states


def _manifest_geometry(
    bundle: ManifestBundle,
    states: Iterable[tuple[str, tuple[str, ...]]],
    config: ModelComparisonConfig,
) -> list[dict[str, object]]:
    preprocessor = _preprocessor(config)
    preprocessor.fit(bundle.features(bundle.t0))
    metadata = dict(preprocessor.metadata)
    metadata["active_names"] = list(preprocessor.active_names)
    scaler_hash = stable_hash(metadata)
    evaluation_x = preprocessor.transform(bundle.features(bundle.evaluation))
    randcv_x = preprocessor.transform(bundle.features(bundle.randcv))
    records: list[dict[str, object]] = []
    for selected_hash, selected_ids in states:
        selected_x = (
            bundle.features(bundle.pool.loc[list(selected_ids)])
            if selected_ids
            else bundle.features(bundle.t0).iloc[:0]
        )
        train_raw_x = pd.concat([bundle.features(bundle.t0), selected_x], axis=0)
        train_x = preprocessor.transform(train_raw_x)
        records.append(
            {
                "manifest_id": bundle.manifest.manifest_id,
                "selected_ids_hash": selected_hash,
                "selected_count": len(selected_ids),
                "wx_evaluation_reference_recomputed": wax_distance(
                    train_x, evaluation_x, config.wax
                ),
                "wx_randcv_reference_recomputed": wax_distance(train_x, randcv_x, config.wax),
                "reference_scaler_hash_recomputed": scaler_hash,
            }
        )
    return records


def recompute_geometry_states(
    states: Mapping[tuple[str, str], tuple[str, ...]],
    bundles_by_manifest: Mapping[str, ManifestBundle],
    config: ModelComparisonConfig,
    *,
    max_workers: int,
) -> pd.DataFrame:
    by_manifest: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for (manifest_id, selected_hash), selected_ids in states.items():
        by_manifest.setdefault(manifest_id, []).append((selected_hash, selected_ids))
    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _manifest_geometry,
                bundles_by_manifest[manifest_id],
                sorted(items, key=lambda item: (len(item[1]), item[0])),
                config,
            ): manifest_id
            for manifest_id, items in sorted(by_manifest.items())
        }
        for future in as_completed(futures):
            records.extend(future.result())
    output = pd.DataFrame.from_records(records).sort_values(
        ["manifest_id", "selected_count", "selected_ids_hash"]
    )
    if len(output) != len(states):
        raise RuntimeError("geometry recomputation did not return every unique state")
    if output.duplicated(["manifest_id", "selected_ids_hash"]).any():
        raise RuntimeError("geometry recomputation returned duplicate states")
    return output.reset_index(drop=True)


def attach_split_closure_metrics(
    runs: pd.DataFrame,
    geometry: pd.DataFrame,
    *,
    rtol: float = OOD_RTOL,
    atol: float = OOD_ATOL,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    merged = runs.merge(
        geometry,
        on=["manifest_id", "selected_ids_hash"],
        how="left",
        validate="many_to_one",
    )
    recomputed_columns = [
        "wx_evaluation_reference_recomputed",
        "wx_randcv_reference_recomputed",
        "reference_scaler_hash_recomputed",
    ]
    if merged[recomputed_columns].isna().any().any():
        raise RuntimeError("one or more run rows have no recomputed geometry state")
    old_ood = merged["wx_reference"].to_numpy(dtype=float)
    new_ood = merged["wx_evaluation_reference_recomputed"].to_numpy(dtype=float)
    absolute = np.abs(old_ood - new_ood)
    scale = np.maximum(np.abs(old_ood), np.abs(new_ood))
    relative = np.divide(absolute, scale, out=np.zeros_like(absolute), where=scale > 0)
    matches = np.isclose(old_ood, new_ood, rtol=rtol, atol=atol)
    if not matches.all():
        worst = int(np.argmax(absolute))
        row = merged.iloc[worst]
        raise RuntimeError(
            "stored OOD W_x failed strict reproduction: "
            f"trajectory={row['trajectory_id']}, budget={row['budget_count']}, "
            f"stored={old_ood[worst]:.17g}, recomputed={new_ood[worst]:.17g}, "
            f"rtol={rtol}, atol={atol}"
        )
    if "reference_scaler_hash" in merged and not merged["reference_scaler_hash"].eq(
        merged["reference_scaler_hash_recomputed"]
    ).all():
        raise RuntimeError("recomputed T0 reference scaler hash differs from stored metadata")
    baseline = geometry[geometry["selected_count"].eq(0)][
        [
            "manifest_id",
            "wx_evaluation_reference_recomputed",
            "wx_randcv_reference_recomputed",
        ]
    ].copy()
    if baseline["manifest_id"].nunique() != merged["manifest_id"].nunique():
        raise RuntimeError("every manifest must have exactly one budget-0 geometry state")
    baseline = baseline.rename(
        columns={
            "wx_evaluation_reference_recomputed": "wx_evaluation_budget0",
            "wx_randcv_reference_recomputed": "wx_randcv_budget0",
        }
    )
    if (baseline[["wx_evaluation_budget0", "wx_randcv_budget0"]].to_numpy() <= 0).any():
        raise RuntimeError("budget-0 W_x must be positive for both immutable test roles")
    merged = merged.merge(baseline, on="manifest_id", how="left", validate="many_to_one")
    merged["wx_evaluation_reference"] = merged["wx_evaluation_reference_recomputed"]
    merged["wx_evaluation_closure"] = (
        1.0 - merged["wx_evaluation_reference"] / merged["wx_evaluation_budget0"]
    )
    merged["wx_randcv_reference"] = merged["wx_randcv_reference_recomputed"]
    merged["wx_randcv_closure"] = (
        1.0 - merged["wx_randcv_reference"] / merged["wx_randcv_budget0"]
    )
    merged["wx_reference"] = merged["wx_evaluation_reference"]
    merged["wx_closure"] = merged["wx_evaluation_closure"]
    drop_columns = recomputed_columns + ["wx_evaluation_budget0", "wx_randcv_budget0"]
    output = merged.drop(columns=drop_columns)
    output = output.loc[:, TABLE_SCHEMAS["model_acquisition_runs"]]
    audit = geometry.merge(
        runs.groupby(["manifest_id", "selected_ids_hash"], as_index=False).agg(
            wx_evaluation_reference_stored=("wx_reference", "mean"),
            stored_row_count=("trajectory_id", "size"),
        ),
        on=["manifest_id", "selected_ids_hash"],
        how="left",
        validate="one_to_one",
    )
    audit["ood_absolute_difference"] = np.abs(
        audit["wx_evaluation_reference_stored"]
        - audit["wx_evaluation_reference_recomputed"]
    )
    return output, audit, {
        "max_ood_absolute_difference": float(absolute.max(initial=0.0)),
        "max_ood_relative_difference": float(relative.max(initial=0.0)),
    }


def _v3_trajectory_ids(runs: pd.DataFrame) -> dict[str, str]:
    identity_columns = [
        "trajectory_id",
        "manifest_id",
        "model_name",
        "policy",
        "acquisition_seed",
        "committee_hash",
    ]
    identities = runs[identity_columns].drop_duplicates()
    if identities["trajectory_id"].duplicated().any():
        raise ValueError("trajectory identity fields change across budget states")
    mapping = {
        str(row.trajectory_id): stable_hash(
            {
                "schema_version": MODEL_COMPARISON_SCHEMA_VERSION,
                "manifest_id": str(row.manifest_id),
                "model_name": str(row.model_name),
                "policy": str(row.policy),
                "acquisition_seed": int(row.acquisition_seed),
                "committee_hash": str(row.committee_hash),
            }
        )
        for row in identities.itertuples(index=False)
    }
    if len(mapping) != len(set(mapping.values())):
        raise RuntimeError("schema-v3 trajectory IDs are not unique")
    return mapping


def _metric_summary(runs: pd.DataFrame) -> pd.DataFrame:
    common = [
        "trajectory_id",
        "manifest_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "acquisition_seed",
        "round",
        "budget_count",
        "budget_fraction",
    ]
    definitions = (
        ("mae", "ood_evaluation", "mae", "evaluation_size", "lower"),
        ("rmse", "ood_evaluation", "rmse", "evaluation_size", "lower"),
        (
            "relative_evaluation_mae",
            "ood_evaluation",
            "relative_mae",
            "evaluation_size",
            "lower",
        ),
        ("randcv_mae", "randcv_test", "mae", "randcv_size", "lower"),
        (
            "relative_randcv_mae",
            "randcv_test",
            "relative_mae",
            "randcv_size",
            "lower",
        ),
        ("t0_nmae", "ood_evaluation", "t0_nmae", "evaluation_size", "lower"),
        (
            "ood_degradation_ratio",
            "paired",
            "ood_degradation_ratio",
            None,
            "lower",
        ),
        ("ood_gap", "paired", "ood_gap", None, "lower"),
        ("ood_gap_closure", "paired", "ood_gap_closure", None, "higher"),
        (
            "wx_evaluation_reference",
            "ood_support",
            "wx_reference",
            "evaluation_size",
            "lower",
        ),
        (
            "wx_evaluation_closure",
            "ood_support",
            "wx_closure",
            "evaluation_size",
            "higher",
        ),
        (
            "wx_randcv_reference",
            "randcv_support",
            "wx_reference",
            "randcv_size",
            "lower",
        ),
        (
            "wx_randcv_closure",
            "randcv_support",
            "wx_closure",
            "randcv_size",
            "higher",
        ),
        ("wx_reference", "support", "wx_reference", "evaluation_size", "lower"),
        ("wx_closure", "support", "wx_closure", "evaluation_size", "higher"),
        (
            "local_support_reference",
            "support",
            "local_support_reference",
            "evaluation_size",
            "lower",
        ),
    )
    frames = []
    for source, split, metric, size_column, direction in definitions:
        frame = runs[common + [source]].rename(columns={source: "value"})
        frame["evaluation_split"] = split
        frame["metric"] = metric
        frame["n_samples"] = (
            np.minimum(
                runs["evaluation_size"].to_numpy(dtype=int),
                runs["randcv_size"].to_numpy(dtype=int),
            )
            if size_column is None
            else runs[size_column].to_numpy(dtype=int)
        )
        frame["direction"] = direction
        frames.append(frame)
    output = pd.concat(frames, ignore_index=True)
    return output.loc[:, TABLE_SCHEMAS["model_metric_summary"]]


def _validate_source(source: Path) -> None:
    missing = [name for name in CORE_TABLES if not (source / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"source is missing core tables: {missing}")
    schema = json.loads((source / "schema.json").read_text(encoding="utf-8"))
    if int(schema.get("schema_version", -1)) != SOURCE_SCHEMA_VERSION:
        raise ValueError("split-closure backfill requires a schema-v2 source")
    failures = pd.read_csv(source / "failure_log.csv")
    if not failures.empty:
        raise RuntimeError("split-closure backfill requires an empty failure log")


def backfill_split_closure(
    source: str | Path,
    destination: str | Path,
    config: ModelComparisonConfig,
    *,
    max_workers: int = 4,
) -> Path:
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    if destination_path.exists():
        raise FileExistsError(f"destination already exists: {destination_path}")
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")
    _validate_source(source_path)
    bundles = discover_bundles(config)
    bundles_by_manifest = {bundle.manifest.manifest_id: bundle for bundle in bundles}
    runs = pd.read_csv(source_path / "model_acquisition_runs.csv", dtype={"selected_ids_hash": str})
    states = reconstruct_selected_states(runs, bundles_by_manifest)
    geometry = recompute_geometry_states(
        states,
        bundles_by_manifest,
        config,
        max_workers=max_workers,
    )
    migrated_runs, geometry_audit, mismatch = attach_split_closure_metrics(runs, geometry)
    trajectory_ids = _v3_trajectory_ids(migrated_runs)
    migrated_runs["trajectory_id"] = migrated_runs["trajectory_id"].astype(str).map(trajectory_ids)
    events = pd.read_csv(source_path / "model_selection_events.csv", dtype={"sample_id": str})
    events["trajectory_id"] = events["trajectory_id"].astype(str).map(trajectory_ids)
    if events["trajectory_id"].isna().any():
        raise RuntimeError("selection events contain an unknown trajectory ID")
    metrics = _metric_summary(migrated_runs)
    if migrated_runs["trajectory_id"].nunique() != config.expected_trajectory_count:
        raise RuntimeError("migrated run table does not contain all expected trajectories")
    if len(migrated_runs) != len(runs) or len(events) != len(
        pd.read_csv(source_path / "model_selection_events.csv", usecols=["trajectory_id"])
    ):
        raise RuntimeError("migration changed a core row count")

    temporary = destination_path.parent / f".{destination_path.name}.tmp-{uuid.uuid4().hex}"
    temporary.mkdir(parents=True)
    try:
        for table in ("model_tuning", "canonical_selection_manifest", "failure_log"):
            frame = pd.read_csv(source_path / f"{table}.csv")
            _atomic_csv(temporary / f"{table}.csv", frame.loc[:, TABLE_SCHEMAS[table]])
        _atomic_csv(
            temporary / "model_acquisition_runs.csv",
            migrated_runs.loc[:, TABLE_SCHEMAS["model_acquisition_runs"]],
        )
        _atomic_csv(
            temporary / "model_selection_events.csv",
            events.loc[:, TABLE_SCHEMAS["model_selection_events"]],
        )
        _atomic_csv(temporary / "model_metric_summary.csv", metrics)
        _atomic_csv(temporary / "split_closure_geometry_audit.csv", geometry_audit)
        source_run_config = json.loads(
            (source_path / "run_config.json").read_text(encoding="utf-8")
        )
        environment = json.loads((source_path / "environment.json").read_text(encoding="utf-8"))
        environment["schema_version"] = MODEL_COMPARISON_SCHEMA_VERSION
        environment["migration"] = "schema_v2_to_v3_split_closure"
        atomic_json(temporary / "environment.json", environment)
        atomic_json(
            temporary / "schema.json",
            {
                "schema_version": MODEL_COMPARISON_SCHEMA_VERSION,
                "tables": TABLE_SCHEMAS,
                "keys": TABLE_KEYS,
            },
        )
        atomic_json(
            temporary / "run_config.json",
            {"config_hash": config.config_hash, "config": config.as_dict()},
        )
        audit = {
            "status": "passed",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source": str(source_path),
            "destination": str(destination_path),
            "source_schema_version": SOURCE_SCHEMA_VERSION,
            "target_schema_version": MODEL_COMPARISON_SCHEMA_VERSION,
            "source_config_hash": source_run_config.get("config_hash"),
            "target_config_hash": config.config_hash,
            "ood_reproduction_rtol": OOD_RTOL,
            "ood_reproduction_atol": OOD_ATOL,
            "manifest_count": len(bundles_by_manifest),
            "geometry_state_count": len(geometry),
            "trajectory_count": int(migrated_runs["trajectory_id"].nunique()),
            "run_row_count": len(migrated_runs),
            "metric_row_count": len(metrics),
            "selection_event_count": len(events),
            **mismatch,
        }
        atomic_json(temporary / "split_closure_backfill_audit.json", audit)
        atomic_json(
            temporary / "workflow_summary.json",
            {
                "status": "complete",
                "migration": "schema_v2_to_v3_split_closure",
                "trajectory_count": int(migrated_runs["trajectory_id"].nunique()),
                "failure_count": 0,
                "config_hash": config.config_hash,
                "completed_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        temporary.replace(destination_path)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Backfill OOD and RandCV fixed-reference W_x closure into schema v3."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--max-workers", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_model_comparison_config(args.config)
    output = backfill_split_closure(
        args.source,
        args.destination,
        config,
        max_workers=args.max_workers,
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

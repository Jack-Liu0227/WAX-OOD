from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from scripts._shared.io import json_ready, save_json
from scripts.data_processing.types import PreparedFold, PreparedSplit
from scripts.plotting.split_trace import SPLIT_MANIFEST_NAME, write_trace_artifacts


def stable_hash(payload: Any, length: int | None = None) -> str:
    serialized = json.dumps(
        json_ready(payload), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return digest if length is None else digest[:length]


def canonical_row_hash(frame: pd.DataFrame) -> str:
    records = frame.where(pd.notna(frame), None).to_dict(orient="records")
    return stable_hash(records)


def extract_split_identity(frame: pd.DataFrame) -> dict[str, Any]:
    identity: dict[str, Any] = {"row_count": len(frame), "row_hash": canonical_row_hash(frame)}
    if "ID" in frame.columns:
        identity["ids"] = json_ready(frame["ID"].tolist())
    if "__source_index__" in frame.columns:
        identity["source_indices"] = [int(value) for value in frame["__source_index__"]]
    return identity


def dataset_name_from_path(data_file: str) -> str:
    dataset_name = Path(data_file).stem
    suffixes = ["_Processed_cleaned", "_with_ID", "_withID", "_cleaned", "_processed", "_Processed"]
    for suffix in suffixes:
        dataset_name = dataset_name.replace(suffix, "")
    return dataset_name


def safe_path_part(value: Any) -> str:
    text = str(value)
    for character in '<>:"/\\|?*':
        text = text.replace(character, "_")
    text = text.strip().strip(".")
    return text or "unnamed"


def build_split_output_dir(
    output_root: str | Path,
    alloy_type: str,
    data_file: str,
    target_column: str,
    method_name: str,
    representation_id: str | None = None,
) -> Path:
    base = (
        Path(output_root)
        / safe_path_part(alloy_type)
        / safe_path_part(dataset_name_from_path(data_file))
        / safe_path_part(target_column)
    )
    if representation_id is not None and str(representation_id) != "native":
        base = base / safe_path_part(representation_id)
    return base / safe_path_part(method_name)


def write_prepared_split(prepared_split: PreparedSplit, output_dir: str | Path) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    train_path = output_path / f"{prepared_split.train_label}.csv"
    test_path = output_path / f"{prepared_split.test_label}.csv"
    summary_path = output_path / "split_summary.json"
    prepared_split.train_df.to_csv(train_path, index=False, encoding="utf-8")
    prepared_split.test_df.to_csv(test_path, index=False, encoding="utf-8")
    save_json(summary_path, prepared_split.summary)
    test_set_files: dict[str, str] = {}
    if prepared_split.test_sets:
        test_sets_dir = output_path / "test_sets"
        test_sets_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in prepared_split.test_sets.items():
            path = test_sets_dir / f"{name}.csv"
            frame.to_csv(path, index=False, encoding="utf-8")
            test_set_files[str(name)] = str(path)
    artifacts: dict[str, Any] = {
        "train_file": str(train_path),
        "test_file": str(test_path),
        "combined_test_file": str(test_path),
        "summary_file": str(summary_path),
    }
    if test_set_files:
        artifacts["test_set_files"] = test_set_files
    if prepared_split.trace is not None:
        trace_files = write_trace_artifacts(
            prepared_split.trace, output_path / "trace", prepared_split.target_col
        )
        artifacts["trace_dir"] = str(output_path / "trace")
        artifacts["trace_manifest"] = trace_files["split_manifest"]
    return artifacts


def _single_manifest_entry(artifacts: dict[str, Any], split: PreparedSplit) -> dict[str, Any]:
    train_frame = pd.read_csv(artifacts["train_file"])
    test_frame = pd.read_csv(artifacts["test_file"])
    test_set_files = {
        str(name): str(path) for name, path in artifacts.get("test_set_files", {}).items()
    }
    entry: dict[str, Any] = {
        "train_file": artifacts["train_file"],
        "test_file": artifacts["test_file"],
        "summary_file": artifacts["summary_file"],
        "trace_dir": artifacts.get("trace_dir"),
        "trace_manifest": artifacts.get("trace_manifest"),
        "train_label": split.train_label,
        "test_label": split.test_label,
        "split_summary": split.summary,
        "train_identity": extract_split_identity(train_frame),
        "test_identity": extract_split_identity(test_frame),
    }
    if test_set_files:
        entry["combined_test_file"] = artifacts.get("combined_test_file", artifacts["test_file"])
        entry["test_set_files"] = test_set_files
        entry["test_set_identities"] = {
            name: extract_split_identity(pd.read_csv(path)) for name, path in test_set_files.items()
        }
    return entry


def write_split_bundle(
    output_dir: str | Path,
    result: PreparedSplit | list[PreparedFold],
    *,
    alloy_type: str,
    data_file: str,
    target_column: str,
    method_name: str,
    method_params: dict[str, Any],
    random_state: int,
    skip_existing: bool = False,
    representation_id: str = "native",
    representation_kind: str = "native",
    embedding_model: str | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    manifest_path = output_path / SPLIT_MANIFEST_NAME
    if output_path.exists():
        if skip_existing and manifest_path.exists():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        raise FileExistsError(
            f"split output already exists: {output_path}; remove it explicitly or use --skip-existing"
        )
    common = {
        "schema_version": 1,
        "output_dir": str(output_path),
        "alloy_type": alloy_type,
        "data_file": str(data_file),
        "target_column": target_column,
        "split_strategy": method_name,
        "method_params": method_params,
        "random_state": int(random_state),
        "representation_id": representation_id,
        "representation_kind": representation_kind,
        "embedding_model": embedding_model,
        "task_id": task_id,
    }
    if isinstance(result, list):
        fold_entries: list[dict[str, Any]] = []
        for fold in result:
            split_dir = output_path / "folds" / f"fold_{fold.fold_index}" / "split_data"
            artifacts = write_prepared_split(fold.split, split_dir)
            fold_entries.append(
                {
                    "fold_index": int(fold.fold_index),
                    "held_out_cluster_id": int(fold.held_out_cluster_id),
                    "metadata": fold.metadata,
                    **_single_manifest_entry(artifacts, fold.split),
                }
            )
        manifest = {
            **common,
            "is_multi_fold": True,
            "fold_count": len(fold_entries),
            "folds": fold_entries,
        }
    else:
        artifacts = write_prepared_split(result, output_path / "split_data")
        manifest = {
            **common,
            "is_multi_fold": False,
            "split": _single_manifest_entry(artifacts, result),
        }
    save_json(manifest_path, manifest)
    return manifest


_dataset_name_from_path = dataset_name_from_path
_safe_path_part = safe_path_part


@dataclass(frozen=True, slots=True)
class PartitionFiles:
    fold_index: int | None
    train_file: Path
    test_file: Path
    train_label: str
    test_label: str


@dataclass(frozen=True, slots=True)
class SplitManifestGroup:
    manifest_path: Path
    alloy_type: str
    dataset_name: str
    data_file: str
    target_column: str
    split_strategy: str
    partitions: tuple[PartitionFiles, ...]


def _matches(value: str, selected: set[str] | None) -> bool:
    return selected is None or value in selected


def _resolve_artifact_path(
    raw_path: str, *, project_root: Path, manifest_path: Path, fallback_dir: Path
) -> Path:
    stored = Path(raw_path)
    candidates: list[Path] = []
    if stored.is_absolute():
        candidates.append(stored)
    else:
        candidates.extend(
            [project_root / stored, Path.cwd() / stored, manifest_path.parent / stored]
        )
    candidates.append(fallback_dir / stored.name)
    seen: set[Path] = set()
    for candidate in candidates:
        normalized = candidate.resolve(strict=False)
        if normalized in seen:
            continue
        seen.add(normalized)
        if normalized.is_file():
            return normalized
    raise FileNotFoundError(
        f"split artifact does not exist for manifest {manifest_path}: {raw_path}"
    )


def _partition_from_entry(
    entry: dict[str, Any],
    *,
    fold_index: int | None,
    project_root: Path,
    manifest_path: Path,
    fallback_dir: Path,
) -> PartitionFiles:
    required = {"train_file", "test_file", "train_label", "test_label"}
    missing = sorted(required.difference(entry))
    if missing:
        raise ValueError(f"manifest entry is missing {', '.join(missing)}: {manifest_path}")
    test_path = str(entry.get("combined_test_file", entry["test_file"]))
    return PartitionFiles(
        fold_index=fold_index,
        train_file=_resolve_artifact_path(
            str(entry["train_file"]),
            project_root=project_root,
            manifest_path=manifest_path,
            fallback_dir=fallback_dir,
        ),
        test_file=_resolve_artifact_path(
            test_path,
            project_root=project_root,
            manifest_path=manifest_path,
            fallback_dir=fallback_dir,
        ),
        train_label=str(entry["train_label"]),
        test_label=str(entry["test_label"]),
    )


def _parse_manifest(
    manifest_path: Path, payload: dict[str, Any], *, project_root: Path
) -> SplitManifestGroup:
    data_file = str(payload["data_file"])
    is_multi_fold = bool(payload["is_multi_fold"])
    partitions: list[PartitionFiles] = []
    if is_multi_fold:
        folds = payload.get("folds")
        if not isinstance(folds, list) or not folds:
            raise ValueError(f"multi-fold manifest contains no folds: {manifest_path}")
        for entry in folds:
            if not isinstance(entry, dict) or "fold_index" not in entry:
                raise ValueError(f"invalid fold entry: {manifest_path}")
            fold_index = int(entry["fold_index"])
            fallback_dir = manifest_path.parent / "folds" / f"fold_{fold_index}" / "split_data"
            partitions.append(
                _partition_from_entry(
                    entry,
                    fold_index=fold_index,
                    project_root=project_root,
                    manifest_path=manifest_path,
                    fallback_dir=fallback_dir,
                )
            )
    else:
        entry = payload.get("split")
        if not isinstance(entry, dict):
            raise ValueError(f"single-split manifest contains no split entry: {manifest_path}")
        partitions.append(
            _partition_from_entry(
                entry,
                fold_index=None,
                project_root=project_root,
                manifest_path=manifest_path,
                fallback_dir=manifest_path.parent / "split_data",
            )
        )
    return SplitManifestGroup(
        manifest_path=manifest_path,
        alloy_type=str(payload["alloy_type"]),
        dataset_name=dataset_name_from_path(data_file),
        data_file=data_file,
        target_column=str(payload["target_column"]),
        split_strategy=str(payload["split_strategy"]),
        partitions=tuple(sorted(partitions, key=lambda item: item.fold_index or -1)),
    )


def discover_split_manifests(
    input_root: Path,
    *,
    project_root: Path,
    alloys: Iterable[str] | None = None,
    targets: Iterable[str] | None = None,
    strategies: Iterable[str] | None = None,
) -> list[SplitManifestGroup]:
    input_root = Path(input_root)
    if not input_root.is_dir():
        raise FileNotFoundError(f"split input root does not exist: {input_root}")
    selected_alloys = set(alloys) if alloys else None
    selected_targets = set(targets) if targets else None
    selected_strategies = set(strategies) if strategies else None
    required_keys = {"alloy_type", "data_file", "target_column", "split_strategy", "is_multi_fold"}
    groups: list[SplitManifestGroup] = []
    for manifest_path in sorted(input_root.rglob("split_manifest.json")):
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read manifest {manifest_path}: {exc}") from exc
        if not isinstance(payload, dict) or not required_keys.issubset(payload):
            continue
        alloy_type = str(payload["alloy_type"])
        target_column = str(payload["target_column"])
        split_strategy = str(payload["split_strategy"])
        if not (
            _matches(alloy_type, selected_alloys)
            and _matches(target_column, selected_targets)
            and _matches(split_strategy, selected_strategies)
        ):
            continue
        groups.append(
            _parse_manifest(manifest_path.resolve(), payload, project_root=project_root.resolve())
        )
    if not groups:
        raise ValueError("no split manifests matched the requested filters")
    return groups

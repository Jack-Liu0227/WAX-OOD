from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .artifact_writer import dataset_name_from_path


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
    raw_path: str,
    *,
    project_root: Path,
    manifest_path: Path,
    fallback_dir: Path,
) -> Path:
    stored = Path(raw_path)
    candidates: list[Path] = []
    if stored.is_absolute():
        candidates.append(stored)
    else:
        candidates.extend(
            [
                project_root / stored,
                Path.cwd() / stored,
                manifest_path.parent / stored,
            ]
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
        raise ValueError(
            f"manifest entry is missing {', '.join(missing)}: {manifest_path}"
        )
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
    manifest_path: Path,
    payload: dict[str, Any],
    *,
    project_root: Path,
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
            fallback_dir = (
                manifest_path.parent / "folds" / f"fold_{fold_index}" / "split_data"
            )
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
    required_keys = {
        "alloy_type",
        "data_file",
        "target_column",
        "split_strategy",
        "is_multi_fold",
    }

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
            _parse_manifest(
                manifest_path.resolve(),
                payload,
                project_root=project_root.resolve(),
            )
        )

    if not groups:
        raise ValueError("no split manifests matched the requested filters")
    return groups

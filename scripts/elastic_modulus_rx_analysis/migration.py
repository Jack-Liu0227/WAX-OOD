"""Fail-safe schema-v3 artifact relocation and legacy archive transactions."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import pandas as pd

from severity_map.artifacts import atomic_write_json, atomic_write_text, sha256_file


@dataclass(frozen=True, slots=True)
class RelocationResult:
    """Inventory of a staged immutable-tree relocation."""

    inventory: pd.DataFrame
    hardlink_count: int
    copy_count: int
    rewritten_json_count: int


def _normalised_absolute(value: str) -> str:
    return os.path.normcase(os.path.normpath(value))


def _replace_root(value: str, source_root: Path, published_root: Path) -> Path | None:
    """Map an absolute legacy path under source_root to its published location."""

    source_text = _normalised_absolute(str(source_root.resolve(strict=False)))
    candidate_text = _normalised_absolute(value)
    if candidate_text == source_text:
        return published_root.resolve(strict=False)
    prefix = source_text + os.sep
    if candidate_text.startswith(prefix):
        relative = Path(candidate_text[len(prefix) :])
        return published_root.resolve(strict=False) / relative
    return None


def _as_absolute_path(value: str) -> Path | None:
    path = Path(value)
    if path.is_absolute():
        return path
    windows = PureWindowsPath(value)
    if windows.is_absolute():
        return Path(str(windows))
    return None


def _portable_path(value: str, source_root: Path, published_root: Path, project_root: Path) -> str:
    mapped = _replace_root(value, source_root, published_root)
    candidate = mapped if mapped is not None else _as_absolute_path(value)
    if candidate is None:
        return value
    resolved_project = project_root.resolve(strict=False)
    resolved_candidate = candidate.resolve(strict=False)
    try:
        return resolved_candidate.relative_to(resolved_project).as_posix()
    except ValueError:
        return value


def _rewrite_json_value(
    value: Any,
    source_root: Path,
    published_root: Path,
    project_root: Path,
) -> Any:
    if isinstance(value, dict):
        return {
            key: _rewrite_json_value(item, source_root, published_root, project_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            _rewrite_json_value(item, source_root, published_root, project_root)
            for item in value
        ]
    if isinstance(value, str):
        return _portable_path(value, source_root, published_root, project_root)
    return value


def rewrite_json_paths(
    source: str | Path,
    destination: str | Path,
    *,
    source_root: str | Path,
    published_root: str | Path,
    project_root: str | Path,
) -> Path:
    """Copy one JSON file while rewriting project-local paths portably."""

    source_path = Path(source)
    payload = json.loads(source_path.read_text(encoding="utf-8-sig"))
    rewritten = _rewrite_json_value(
        payload,
        Path(source_root),
        Path(published_root),
        Path(project_root),
    )
    return atomic_write_json(destination, rewritten)


def normalize_json_paths(
    root: str | Path,
    *,
    project_root: str | Path,
) -> int:
    """Rewrite project-local absolute paths in an existing generated tree in place."""

    resolved_root = Path(root).resolve(strict=True)
    count = 0
    for path in sorted(resolved_root.rglob("*.json")):
        rewrite_json_paths(
            path,
            path,
            source_root=resolved_root,
            published_root=resolved_root,
            project_root=project_root,
        )
        count += 1
    return count


def _link_or_copy(source: Path, destination: Path, prefer_hardlinks: bool) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if prefer_hardlinks:
        try:
            os.link(source, destination)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(source, destination)
    return "copy2"


def materialize_relocated_tree(
    source_root: str | Path,
    staging_root: str | Path,
    *,
    published_root: str | Path,
    project_root: str | Path,
    prefer_hardlinks: bool = True,
) -> RelocationResult:
    """Materialize an immutable source tree in a new staged path.

    Non-JSON payloads retain byte hashes. JSON files are copied and path strings
    are rewritten from the legacy root to the future published root.
    """

    source = Path(source_root).resolve(strict=True)
    staging = Path(staging_root).resolve(strict=False)
    published = Path(published_root).resolve(strict=False)
    project = Path(project_root).resolve(strict=False)
    if staging.exists():
        raise FileExistsError(f"relocation staging root already exists: {staging}")
    if source == staging or source == published:
        raise ValueError("source, staging, and published roots must be distinct")
    staging.mkdir(parents=True)
    rows: list[dict[str, Any]] = []
    hardlinks = 0
    copies = 0
    rewritten = 0
    try:
        for source_path in sorted(source.rglob("*")):
            if not source_path.is_file():
                continue
            relative = source_path.relative_to(source)
            destination = staging / relative
            source_hash = sha256_file(source_path)
            if source_path.suffix.lower() == ".json":
                rewrite_json_paths(
                    source_path,
                    destination,
                    source_root=source,
                    published_root=published,
                    project_root=project,
                )
                method = "rewritten_json"
                rewritten += 1
            else:
                method = _link_or_copy(source_path, destination, prefer_hardlinks)
                hardlinks += int(method == "hardlink")
                copies += int(method == "copy2")
            destination_hash = sha256_file(destination)
            if method != "rewritten_json" and destination_hash != source_hash:
                raise ValueError(f"relocated payload hash mismatch: {relative.as_posix()}")
            rows.append(
                {
                    "path": relative.as_posix(),
                    "method": method,
                    "source_size_bytes": source_path.stat().st_size,
                    "destination_size_bytes": destination.stat().st_size,
                    "source_sha256": source_hash,
                    "destination_sha256": destination_hash,
                    "payload_hash_preserved": method == "rewritten_json"
                    or source_hash == destination_hash,
                }
            )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    inventory = pd.DataFrame.from_records(rows)
    return RelocationResult(inventory, hardlinks, copies, rewritten)


def _resolve_manifest_path(value: str, project_root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def validate_relocated_json_paths(
    root: str | Path,
    *,
    project_root: str | Path,
    published_root: str | Path | None = None,
) -> None:
    """Require every known path-bearing JSON field to resolve after relocation.

    During staging, paths already name the future published root. ``published_root``
    maps those paths back into the staged tree for pre-commit validation.
    """

    resolved_root = Path(root).resolve(strict=True)
    project = Path(project_root).resolve(strict=False)
    published = None if published_root is None else Path(published_root).resolve(strict=False)
    path_keys = {
        "output_dir",
        "train_file",
        "test_file",
        "summary_file",
        "trace_dir",
        "trace_manifest",
        "cache_path",
        "x_space_features",
        "projection_2d",
        "candidate_pool",
        "cluster_assignments",
        "density_scores",
        "neighbor_map",
        "row_assignments",
        "selected_test_rows",
    }

    def walk(value: Any, key: str | None = None) -> None:
        if isinstance(value, dict):
            for child_key, child in value.items():
                walk(child, str(child_key))
        elif isinstance(value, list):
            for child in value:
                walk(child, key)
        elif isinstance(value, str) and key in path_keys:
            candidate = _resolve_manifest_path(value, project).resolve(strict=False)
            if not candidate.exists() and published is not None:
                try:
                    relative = candidate.relative_to(published)
                except ValueError:
                    pass
                else:
                    candidate = resolved_root / relative
            if not candidate.exists():
                raise FileNotFoundError(f"rewritten manifest path does not resolve: {value}")

    for path in sorted(resolved_root.rglob("*.json")):
        walk(json.loads(path.read_text(encoding="utf-8-sig")))


def publish_composition_split_stage(
    staging_root: str | Path,
    splits_root: str | Path,
    *,
    representation_id: str = "composition_fraction_v1",
) -> tuple[Path, ...]:
    """Transactionally merge staged representation directories into a split root."""

    staging = Path(staging_root).resolve(strict=True)
    destination_root = Path(splits_root).resolve(strict=True)
    representation_dirs = sorted(
        path for path in staging.rglob(representation_id) if path.is_dir()
    )
    if len(representation_dirs) != 2:
        raise ValueError(
            f"expected two staged {representation_id} directories, found {len(representation_dirs)}"
        )
    moves: list[tuple[Path, Path]] = []
    for source in representation_dirs:
        relative = source.relative_to(staging)
        destination = destination_root / relative
        if destination.exists():
            raise FileExistsError(f"composition split destination already exists: {destination}")
        moves.append((source, destination))
    cache_source = staging / "_representation_cache"
    cache_destination = destination_root / "_representation_cache"
    if cache_source.exists() and cache_destination.exists():
        for path in cache_source.rglob("*"):
            if path.is_file() and (cache_destination / path.relative_to(cache_source)).exists():
                raise FileExistsError(f"representation cache destination exists: {path.name}")
    completed: list[tuple[Path, Path]] = []
    copied_cache: list[Path] = []
    try:
        for source, destination in moves:
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.replace(source, destination)
            completed.append((source, destination))
        if cache_source.exists():
            cache_destination.mkdir(parents=True, exist_ok=True)
            for source in sorted(cache_source.rglob("*")):
                if not source.is_file():
                    continue
                destination = cache_destination / source.relative_to(cache_source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(source, destination)
                copied_cache.append(destination)
    except Exception:
        for destination in reversed(copied_cache):
            if destination.exists():
                source = cache_source / destination.relative_to(cache_destination)
                source.parent.mkdir(parents=True, exist_ok=True)
                os.replace(destination, source)
        for source, destination in reversed(completed):
            if destination.exists():
                source.parent.mkdir(parents=True, exist_ok=True)
                os.replace(destination, source)
        raise
    shutil.rmtree(staging, ignore_errors=True)
    return tuple(destination for _source, destination in moves)


def tree_inventory(roots: Mapping[str, str | Path]) -> pd.DataFrame:
    """Hash every file in named trees before an archive transaction."""

    rows: list[dict[str, Any]] = []
    for root_name, raw_root in roots.items():
        root = Path(raw_root).resolve(strict=True)
        for path in sorted(root.rglob("*")):
            if path.is_file():
                rows.append(
                    {
                        "root": str(root_name),
                        "path": path.relative_to(root).as_posix(),
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                )
    return pd.DataFrame.from_records(rows)


def _write_archive_metadata(archive_root: Path, inventory: pd.DataFrame) -> None:
    atomic_write_json(
        archive_root / "archive_manifest.json",
        {
            "schema_version": 3,
            "archive_type": "pre_v3_merge_legacy_snapshot",
            "legacy_files": inventory.to_dict(orient="records"),
        },
    )
    atomic_write_text(
        archive_root / "README.md",
        "# Pre-schema-v3 Elastic Rx legacy archive\n\n"
        "The two legacy result roots were moved here byte-for-byte after the schema-v3 "
        "staging bundle passed all gates. Absolute paths embedded in historical manifests "
        "remain historical snapshot values and are intentionally not rewritten.\n",
    )


def _move_children(
    source: Path,
    destination: Path,
    completed: list[tuple[Path, Path]],
    *,
    destination_may_exist: bool = False,
) -> None:
    if destination.exists():
        if not destination_may_exist or any(destination.iterdir()):
            raise FileExistsError(f"content-swap destination is not empty: {destination}")
    else:
        destination.mkdir(parents=True)
    for child in sorted(source.iterdir(), key=lambda path: path.name.lower()):
        target = destination / child.name
        os.replace(child, target)
        completed.append((child, target))


def _commit_legacy_archive_by_contents(
    *,
    legacy_elastic: Path,
    legacy_random: Path,
    staging: Path,
    archive: Path,
    inventory: pd.DataFrame,
) -> Path:
    """Fallback transaction for Windows roots held open by a directory handle."""

    archive_staging = archive.with_name(f".{archive.name}_staging")
    if archive_staging.exists():
        raise FileExistsError(f"archive staging target already exists: {archive_staging}")
    archive_staging.mkdir()
    archived_elastic = archive_staging / "elastic_modulus_rx_analysis"
    archived_random = archive_staging / "random_cv_rx_analysis"
    elastic_moves: list[tuple[Path, Path]] = []
    random_moves: list[tuple[Path, Path]] = []
    promoted_moves: list[tuple[Path, Path]] = []
    removed_staging = False
    removed_random_root = False
    try:
        _move_children(legacy_elastic, archived_elastic, elastic_moves)
        _move_children(legacy_random, archived_random, random_moves)
        _move_children(
            staging,
            legacy_elastic,
            promoted_moves,
            destination_may_exist=True,
        )
        staging.rmdir()
        removed_staging = True
        legacy_random.rmdir()
        removed_random_root = True
        _write_archive_metadata(archive_staging, inventory)
        os.replace(archive_staging, archive)
    except Exception:
        if removed_random_root and not legacy_random.exists():
            legacy_random.mkdir(parents=True)
        if removed_staging and not staging.exists():
            staging.mkdir(parents=True)
        for original, promoted in reversed(promoted_moves):
            if promoted.exists():
                original.parent.mkdir(parents=True, exist_ok=True)
                os.replace(promoted, original)
        for original, archived in reversed(random_moves):
            if archived.exists():
                original.parent.mkdir(parents=True, exist_ok=True)
                os.replace(archived, original)
        for original, archived in reversed(elastic_moves):
            if archived.exists():
                original.parent.mkdir(parents=True, exist_ok=True)
                os.replace(archived, original)
        shutil.rmtree(archive_staging, ignore_errors=True)
        raise
    return archive


def commit_legacy_archive(
    *,
    legacy_elastic_root: str | Path,
    legacy_random_cv_root: str | Path,
    new_output_staging: str | Path,
    canonical_output_root: str | Path,
    archive_root: str | Path,
    inventory: pd.DataFrame,
) -> Path:
    """Atomically promote schema-v3 output while archiving both legacy roots."""

    legacy_elastic = Path(legacy_elastic_root).resolve(strict=True)
    legacy_random = Path(legacy_random_cv_root).resolve(strict=True)
    staging = Path(new_output_staging).resolve(strict=True)
    canonical = Path(canonical_output_root).resolve(strict=False)
    archive = Path(archive_root).resolve(strict=False)
    if canonical != legacy_elastic:
        raise ValueError("canonical output must replace the configured legacy elastic root")
    if archive.exists():
        raise FileExistsError(f"archive target already exists: {archive}")
    if archive.parent.exists() and not archive.parent.is_dir():
        raise NotADirectoryError(archive.parent)
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive_staging = archive.with_name(f".{archive.name}_staging")
    if archive_staging.exists():
        raise FileExistsError(f"archive staging target already exists: {archive_staging}")
    archive_staging.mkdir()
    archived_elastic = archive_staging / "elastic_modulus_rx_analysis"
    archived_random = archive_staging / "random_cv_rx_analysis"
    moved_elastic = False
    moved_random = False
    promoted = False
    try:
        os.replace(legacy_elastic, archived_elastic)
        moved_elastic = True
        os.replace(legacy_random, archived_random)
        moved_random = True
        os.replace(staging, canonical)
        promoted = True
        _write_archive_metadata(archive_staging, inventory)
        os.replace(archive_staging, archive)
    except PermissionError:
        if promoted and canonical.exists() and not staging.exists():
            os.replace(canonical, staging)
        if moved_random and archived_random.exists() and not legacy_random.exists():
            os.replace(archived_random, legacy_random)
        if moved_elastic and archived_elastic.exists() and not legacy_elastic.exists():
            os.replace(archived_elastic, legacy_elastic)
        shutil.rmtree(archive_staging, ignore_errors=True)
        if moved_elastic or moved_random or promoted:
            raise
        return _commit_legacy_archive_by_contents(
            legacy_elastic=legacy_elastic,
            legacy_random=legacy_random,
            staging=staging,
            archive=archive,
            inventory=inventory,
        )
    except Exception:
        if promoted and canonical.exists() and not staging.exists():
            os.replace(canonical, staging)
        if moved_random and archived_random.exists() and not legacy_random.exists():
            os.replace(archived_random, legacy_random)
        if moved_elastic and archived_elastic.exists() and not legacy_elastic.exists():
            os.replace(archived_elastic, legacy_elastic)
        shutil.rmtree(archive_staging, ignore_errors=True)
        raise
    return archive

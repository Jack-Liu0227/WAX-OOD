"""Atomic, content-addressed artifact helpers for analysis bundles."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

FORBIDDEN_FIGURE_SUFFIXES = frozenset({".pdf", ".svg", ".tif", ".tiff", ".eps"})


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 digest of a file without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _temporary_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    return Path(name)


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Atomically write UTF-8 text."""

    output = Path(path)
    temporary = _temporary_path(output)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def atomic_write_json(path: str | Path, payload: Any) -> Path:
    """Atomically write strict, human-readable JSON."""

    return atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False, default=str),
    )


def atomic_write_csv(path: str | Path, frame: pd.DataFrame) -> Path:
    """Atomically write a CSV table with stable column order."""

    output = Path(path)
    temporary = _temporary_path(output)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def atomic_write_parquet(path: str | Path, frame: pd.DataFrame) -> Path:
    """Atomically write a Parquet table."""

    output = Path(path)
    temporary = _temporary_path(output)
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


def relative_path(path: str | Path, root: str | Path) -> str:
    """Return a portable bundle-relative path, rejecting paths outside the root."""

    resolved_root = Path(root).resolve(strict=False)
    resolved = Path(path).resolve(strict=False)
    try:
        return resolved.relative_to(resolved_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"artifact path is outside bundle root: {resolved}") from exc


def build_manifest(
    output_dir: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
    exclude: Iterable[str | Path] = ("manifest.json",),
    schema_version: int = 2,
) -> Path:
    """Write a content manifest for every retained file in ``output_dir``."""

    if schema_version not in {2, 3}:
        raise ValueError(f"unsupported manifest schema_version: {schema_version}")
    root = Path(output_dir).resolve(strict=True)
    excluded = {Path(item).as_posix() for item in exclude}
    forbidden = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in FORBIDDEN_FIGURE_SUFFIXES
    ]
    if forbidden:
        raise ValueError(f"forbidden generated figure formats found: {forbidden}")
    files: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        if relative in excluded:
            continue
        files.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    payload = {"schema_version": schema_version, **dict(metadata or {}), "files": files}
    return atomic_write_json(root / "manifest.json", payload)


def validate_manifest(path: str | Path, *, schema_version: int | None = None) -> None:
    """Validate paths, sizes, and hashes in a schema-v2 or schema-v3 manifest."""

    manifest_path = Path(path).resolve(strict=True)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed_schema = payload.get("schema_version")
    if observed_schema not in {2, 3} or not isinstance(payload.get("files"), list):
        raise ValueError("manifest must use schema_version 2 or 3 and contain a files list")
    if schema_version is not None and observed_schema != schema_version:
        raise ValueError(
            f"manifest schema mismatch: expected {schema_version}, found {observed_schema}"
        )
    root = manifest_path.parent
    seen: set[str] = set()
    for entry in payload["files"]:
        relative = str(entry["path"])
        if relative in seen:
            raise ValueError(f"duplicate manifest path: {relative}")
        seen.add(relative)
        candidate = (root / relative).resolve(strict=True)
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"manifest path escapes bundle root: {relative}") from exc
        if candidate.stat().st_size != int(entry["size_bytes"]):
            raise ValueError(f"manifest size mismatch: {relative}")
        if sha256_file(candidate) != str(entry["sha256"]):
            raise ValueError(f"manifest hash mismatch: {relative}")

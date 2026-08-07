from __future__ import annotations

import hashlib
import os
import shutil
import threading
from pathlib import Path
from typing import Any

from .catalog import Entry


def path_for_io(path: Path) -> str:
    absolute = str(path.resolve())
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        return "\\\\?\\" + absolute
    return absolute


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path_for_io(path), "rb") as handle:
        while True:
            chunk = handle.read(4 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def copy_entry(entry: Entry) -> dict[str, Any]:
    result: dict[str, Any] = {
        "source_path": str(entry.source),
        "target_path": str(entry.target),
        "target_relative": entry.target_relative,
        "bundle": entry.bundle_name,
        "mode": entry.mode,
        "model": entry.model,
        "scenario": entry.scenario,
        "size": entry.size,
        "mtime_ns": entry.mtime_ns,
        "sha256": "",
        "status": "",
        "error": "",
    }
    temporary: Path | None = None
    try:
        current = entry.source.stat()
        if current.st_size != entry.size or current.st_mtime_ns != entry.mtime_ns:
            raise RuntimeError("Source file changed after preflight scan.")
        os.makedirs(path_for_io(entry.target.parent), exist_ok=True)
        if entry.target.exists():
            source_hash = sha256_file(entry.source)
            target_hash = sha256_file(entry.target)
            if source_hash != target_hash or entry.target.stat().st_size != entry.size:
                raise RuntimeError(
                    "Destination exists with different content; no overwrite performed."
                )
            result["sha256"] = source_hash
            result["status"] = "skipped_same_hash"
            return result

        temporary = entry.target.with_name(
            f".{entry.target.name}.copying-{os.getpid()}-{threading.get_ident()}"
        )
        source_hash = hashlib.sha256()
        with (
            open(path_for_io(entry.source), "rb") as source_handle,
            open(path_for_io(temporary), "xb") as target_handle,
        ):
            while True:
                chunk = source_handle.read(4 * 1024 * 1024)
                if not chunk:
                    break
                source_hash.update(chunk)
                target_handle.write(chunk)
        shutil.copystat(
            path_for_io(entry.source),
            path_for_io(temporary),
            follow_symlinks=False,
        )
        os.replace(path_for_io(temporary), path_for_io(entry.target))
        temporary = None
        digest = source_hash.hexdigest()
        if entry.target.stat().st_size != entry.size or sha256_file(entry.target) != digest:
            raise RuntimeError("Destination size or SHA-256 mismatch after copy.")
        final_source = entry.source.stat()
        if final_source.st_size != entry.size or final_source.st_mtime_ns != entry.mtime_ns:
            raise RuntimeError("Source file changed during copy.")
        result["sha256"] = digest
        result["status"] = "copied"
    except Exception as exc:  # noqa: BLE001
        result["status"] = "error"
        result["error"] = str(exc)
        if temporary is not None:
            try:
                os.remove(path_for_io(temporary))
            except OSError:
                pass
    return result

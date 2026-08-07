from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .catalog import Bundle, Entry, map_target


def iter_source_files(source: Path) -> Iterable[Path]:
    for directory, dirnames, filenames in os.walk(source, followlinks=False):
        directory_path = Path(directory)
        retained: list[str] = []
        for dirname in dirnames:
            candidate = directory_path / dirname
            if candidate.is_symlink():
                raise RuntimeError(f"Directory symlink/reparse point is not supported: {candidate}")
            retained.append(dirname)
        dirnames[:] = retained
        for filename in filenames:
            candidate = directory_path / filename
            if candidate.is_symlink():
                raise RuntimeError(f"File symlink is not supported: {candidate}")
            yield candidate


def open_inventory(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA journal_mode = DELETE")
    connection.execute("PRAGMA synchronous = OFF")
    connection.execute(
        """
        CREATE TABLE entries (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            target_relative TEXT NOT NULL COLLATE NOCASE UNIQUE,
            bundle TEXT NOT NULL,
            mode TEXT NOT NULL,
            model TEXT NOT NULL,
            scenario TEXT NOT NULL,
            size INTEGER NOT NULL,
            mtime_ns INTEGER NOT NULL
        )
        """
    )
    return connection


def scan(
    target: Path,
    bundles: list[Bundle],
    inventory: sqlite3.Connection,
) -> tuple[list[dict[str, Any]], list[str]]:
    bundle_rows: list[dict[str, Any]] = []
    errors: list[str] = []
    total_files = 0
    total_bytes = 0
    insert_sql = (
        "INSERT INTO entries(source,target_relative,bundle,mode,model,scenario,size,mtime_ns) "
        "VALUES(?,?,?,?,?,?,?,?)"
    )

    for index, bundle in enumerate(bundles, start=1):
        count = 0
        size_sum = 0
        if not bundle.source.is_dir():
            errors.append(f"Missing source bundle: {bundle.name} | {bundle.source}")
            status = "missing"
        else:
            status = "present"
            try:
                for source_file in iter_source_files(bundle.source):
                    stat = source_file.stat()
                    relative = source_file.relative_to(bundle.source)
                    mapped_model, target_path = map_target(bundle, relative)
                    target_relative = target_path.as_posix()
                    try:
                        inventory.execute(
                            insert_sql,
                            (
                                str(source_file),
                                target_relative,
                                bundle.name,
                                bundle.mode,
                                mapped_model,
                                bundle.scenario,
                                stat.st_size,
                                stat.st_mtime_ns,
                            ),
                        )
                    except sqlite3.IntegrityError:
                        errors.append(
                            f"Destination collision for {source_file} -> {target_relative}"
                        )
                        continue
                    count += 1
                    size_sum += stat.st_size
                    total_files += 1
                    total_bytes += stat.st_size
                    if total_files % 10000 == 0:
                        inventory.commit()
                        print(
                            f"SCAN_PROGRESS files={total_files} bytes={total_bytes}",
                            flush=True,
                        )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Scan failed for {bundle.name}: {exc}")
        if count == 0 and status == "present":
            status = "empty"
        bundle_rows.append(
            {
                "bundle": bundle.name,
                "source": str(bundle.source),
                "target_pattern": str(bundle.target_root),
                "mode": bundle.mode,
                "model": bundle.model,
                "scenario": bundle.scenario,
                "kind": bundle.kind,
                "status": status,
                "file_count": count,
                "bytes": size_sum,
            }
        )
        inventory.commit()
        print(
            f"BUNDLE_SCAN {index}/{len(bundles)} {bundle.name} files={count} bytes={size_sum}",
            flush=True,
        )
    return bundle_rows, errors


def inventory_stats(inventory: sqlite3.Connection) -> tuple[int, int]:
    row = inventory.execute("SELECT COUNT(*), COALESCE(SUM(size), 0) FROM entries").fetchone()
    return int(row[0]), int(row[1])


def entries_from_inventory(
    inventory: sqlite3.Connection,
    target: Path,
) -> Iterable[Entry]:
    cursor = inventory.execute(
        "SELECT source,target_relative,bundle,mode,model,scenario,size,mtime_ns "
        "FROM entries ORDER BY id"
    )
    for source, target_relative, bundle, mode, model, scenario, size, mtime_ns in cursor:
        yield Entry(
            source=Path(source),
            target=target / Path(target_relative),
            target_relative=target_relative,
            bundle_name=bundle,
            mode=mode,
            model=model,
            scenario=scenario,
            size=int(size),
            mtime_ns=int(mtime_ns),
        )

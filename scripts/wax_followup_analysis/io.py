from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import duckdb
import pandas as pd

from .config import FollowupConfig


def ensure_output_dirs(config: FollowupConfig) -> None:
    for directory in (
        config.output_root,
        config.data_dir,
        config.source_data_dir,
        config.figure_dir,
        config.cache_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git(root: Path, *args: str) -> str | None:
    result = subprocess.run(
        ["git", *args], cwd=root, check=False, capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def environment_manifest(config: FollowupConfig) -> dict[str, Any]:
    packages: dict[str, str | None] = {}
    for name in ("alloy-wax", "duckdb", "matplotlib", "numpy", "pandas", "POT", "scipy", "torch"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "git_head": _git(config.project_root, "rev-parse", "HEAD"),
        "git_status": _git(config.project_root, "status", "--short"),
        "source_database": str(config.source_database),
        "source_database_sha256": sha256_file(config.source_database),
        "analysis_id": config.analysis_id,
        "w2_analysis_id": config.w2_analysis_id,
        "bootstrap": config.bootstrap,
        "random_state": config.random_state,
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def write_tables(
    config: FollowupConfig,
    tables: Mapping[str, pd.DataFrame],
    *,
    source_data_dir: Path | None = None,
) -> None:
    output_dir = source_data_dir or config.source_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    connection = duckdb.connect(str(config.derived_database))
    try:
        for name, frame in tables.items():
            connection.register("incoming_frame", frame)
            connection.execute(f'CREATE OR REPLACE TABLE "{name}" AS SELECT * FROM incoming_frame')
            connection.unregister("incoming_frame")
            output = output_dir / f"{name}.csv"
            temporary = output.with_suffix(".csv.tmp")
            frame.to_csv(temporary, index=False)
            temporary.replace(output)
    finally:
        connection.close()

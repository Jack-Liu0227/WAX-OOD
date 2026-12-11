"""Verify a renamed historical Set-Ry table bundle and add its source manifest."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from scripts._shared.io import atomic_json, sha256
from scripts.reproduce._campaign_merge import RUN_KEY, TABLE_PATHS, read_table


def _verify_table(source: Path, renamed: Path, *, policy_column: bool) -> int:
    target_chunks = iter(pd.read_csv(renamed, chunksize=50000, dtype=str, low_memory=False))
    target = next(target_chunks, pd.DataFrame())
    offset = count = 0
    for chunk in pd.read_csv(source, chunksize=50000, dtype=str, low_memory=False):
        if policy_column:
            chunk = chunk.loc[chunk.policy.eq("set_ry")].copy()
            chunk["policy"] = "set_ry_grid"
        cursor = 0
        while cursor < len(chunk):
            if offset == len(target):
                target = next(target_chunks, pd.DataFrame())
                offset = 0
            if target.empty:
                raise ValueError(f"Grid reference has fewer rows than the historical table: {renamed}")
            size = min(len(chunk) - cursor, len(target) - offset)
            expected = chunk.iloc[cursor:cursor + size].reset_index(drop=True)
            actual = target.iloc[offset:offset + size].reset_index(drop=True)
            if list(expected) != list(actual):
                raise ValueError(f"Grid reference column order differs from its source: {renamed}")
            for name in expected:
                left, right = expected[name], actual[name]
                if not left.isna().eq(right.isna()).all():
                    raise ValueError(f"Grid reference missing values differ in {name}: {renamed}")
                try:
                    a = pd.to_numeric(left).to_numpy(dtype=float)
                    b = pd.to_numeric(right).to_numpy(dtype=float)
                except (TypeError, ValueError):
                    if not left.fillna("").eq(right.fillna("")).all():
                        raise ValueError(f"Grid reference text differs in {name}: {renamed}")
                else:
                    if not np.allclose(a, b, rtol=1e-13, atol=1e-13, equal_nan=True):
                        raise ValueError(f"Grid reference numeric values differ in {name}: {renamed}")
            cursor += size
            offset += size
            count += size
    if offset != len(target) or any(not item.empty for item in target_chunks):
        raise ValueError(f"Grid reference has unexpected additional rows: {renamed}")
    return count


def prepare_reference(reference: Path, directory: Path) -> None:
    source_manifest = reference / "manifest.json"
    historical = json.loads(source_manifest.read_text(encoding="utf-8"))
    historical_provenance = reference / "provenance.json"
    execution = (json.loads(historical_provenance.read_text(encoding="utf-8"))
                 if historical_provenance.is_file() else {})
    if (historical.get("status") != "complete"
            or historical["finished_runs"] != historical["expected_runs"]):
        raise ValueError("Historical grid reference is incomplete")
    hashes = {name: sha256(directory / name) for name in TABLE_PATHS.values()}
    for filename in TABLE_PATHS.values():
        if sha256(reference / filename) != historical.get("artifacts_sha256", {}).get(filename):
            raise ValueError(f"Historical reference table differs from its manifest: {filename}")
    target_manifest = directory / "manifest.json"
    if target_manifest.is_file():
        existing = json.loads(target_manifest.read_text(encoding="utf-8"))
        if (existing.get("reference_manifest_sha256") == sha256(source_manifest)
                and existing.get("artifacts_sha256") == hashes
                and existing.get("verification") == "tables_equal_except_policy_rename"):
            return
        raise ValueError("Existing grid reference manifest differs; preserve it and inspect the source")
    verified = {}
    for name, filename in TABLE_PATHS.items():
        verified[filename] = _verify_table(
            reference / filename, directory / filename, policy_column=name != "initial",
        )
    rounds = read_table(directory / TABLE_PATHS["rounds"])
    if set(rounds.policy) != {"set_ry_grid"}:
        raise ValueError("Grid reference contains unexpected policies")
    total = len(rounds[RUN_KEY].drop_duplicates())
    manifest = {
        "schema_version": 4, "result_schema_version": 8, "status": "complete",
        "expected_runs": total, "finished_runs": total,
        "fingerprint": historical["fingerprint"], "cases": historical["cases"],
        "execution_fingerprint": execution.get("fingerprint"),
        "reference_provenance_sha256": (sha256(historical_provenance)
                                        if historical_provenance.is_file() else None),
        "seeds": historical["seeds"], "models": historical["models"],
        "reference_bundle": str(reference.resolve()),
        "reference_manifest_sha256": sha256(source_manifest),
        "policy_rename": {"set_ry": "set_ry_grid"},
        "verification": "tables_equal_except_policy_rename",
        "float_roundtrip_tolerance": {"relative": 1e-13, "absolute": 1e-13},
        "verified_table_rows": verified, "artifacts_sha256": hashes,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(target_manifest, manifest)
    print(f"Verified {total:,} historical Set-Ry runs renamed to set_ry_grid", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare_reference(args.reference, args.output)


if __name__ == "__main__":
    main()

"""Validate raw or merged Set-SA-BO bundle hashes and complete configured run identities."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd
import yaml

from scripts._shared.io import sha256
from scripts.reproduce._campaign_merge import (
    INITIAL_KEY,
    RUN_KEY,
    TABLE_PATHS,
    expected_run_keys,
    validate_complete_runs,
)
from scripts.reproduce._campaign_solver_recovery import read_recovery
from scripts.reproduce.update_campaign import _resolved_initial_design


def validate_bundle(campaign: Path, config: Path | None = None) -> dict:
    manifest = json.loads((campaign / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 4 or manifest.get("status") != "complete"
            or manifest["expected_runs"] != manifest["finished_runs"]):
        raise ValueError("Validation requires a completed Set-SA-BO schema-4 bundle")
    matrix = (yaml.safe_load(config.read_text(encoding="utf-8-sig")) if config is not None
              else json.loads((campaign / "effective_config.json").read_text(encoding="utf-8")))
    required = [*TABLE_PATHS.values(), "diagnostics/metrics.csv", "diagnostics/frontier_coverage.csv"]
    for filename in required:
        expected = manifest.get("artifacts_sha256", {}).get(filename)
        if sha256(campaign / filename) != expected:
            raise ValueError(f"Completed bundle artifact hash mismatch: {filename}")
    if (campaign / "execution_recovery").is_dir() and not manifest.get("execution_recovery"):
        raise ValueError("Raw source solver recovery has not been finalized")
    read_recovery(campaign, manifest)
    resolved_initial, settings = _resolved_initial_design(matrix)
    initial = pd.read_csv(campaign / "data/initial_design.csv",
                          dtype={"task_id": str, "case": str, "initial_ids_sha256": str})
    identity_columns = [*INITIAL_KEY, "scenario", "initial_ids_sha256"]
    identities = resolved_initial.merge(initial[identity_columns], on=identity_columns,
                                        how="outer", indicator=True)
    if identities._merge.ne("both").any():
        raise ValueError("Stored initial sample identities differ from the configured input data")
    expected = expected_run_keys(resolved_initial, matrix)
    rounds = pd.read_csv(campaign / "data/rounds.csv", low_memory=False)
    validate_complete_runs(rounds, expected, initial, settings)
    metrics = pd.read_csv(campaign / "diagnostics/metrics.csv", usecols=[*RUN_KEY, "scenario"])
    if metrics.duplicated(RUN_KEY).any() or len(metrics) != len(expected):
        raise ValueError("Metric run identities disagree with the configured matrix")
    comparison = expected.merge(metrics, on=[*RUN_KEY, "scenario"], how="outer", indicator=True)
    if comparison._merge.ne("both").any() or len(expected) != manifest["expected_runs"]:
        raise ValueError("Manifest or metric run identities differ from the resolved configuration")
    database = campaign / "data/campaign.sqlite"
    if database.is_file():
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            count = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        if count != len(expected):
            raise ValueError("Raw SQLite run count differs from its complete manifest")
    if manifest.get("merge_schema_version"):
        if sha256(campaign / "data/run_sources.csv") != manifest["artifacts_sha256"].get(
            "data/run_sources.csv"
        ):
            raise ValueError("Merged run source map differs from its completed manifest")
        owners = pd.read_csv(campaign / "data/run_sources.csv")
        if owners.duplicated(RUN_KEY).any() or len(owners) != len(expected):
            raise ValueError("Merged source map must identify every run exactly once")
        for path in owners.source_path.unique():
            if not Path(path).is_dir():
                raise ValueError(f"Preserved source bundle is missing: {path}")
        recoveries = manifest.get("execution_recovery_sources", [])
        if recoveries:
            expected_fits = sum(item["recovered_fits"] for item in recoveries)
            if owners.solver_recovery_fits.sum() != expected_fits:
                raise ValueError("Merged solver recovery count differs from its source ledgers")
            for filename, expected_hash in manifest["artifacts_sha256"].items():
                if (filename.startswith("sources/") and "/execution_recovery/" in filename
                        and sha256(campaign / filename) != expected_hash):
                    raise ValueError(f"Merged solver recovery snapshot changed: {filename}")
    return {"status": "valid", "runs": len(expected), "initial_designs": len(initial),
            "schema_version": 4, "merged": bool(manifest.get("merge_schema_version"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    print(json.dumps(validate_bundle(args.campaign, args.config)), flush=True)


if __name__ == "__main__":
    main()

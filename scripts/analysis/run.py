"""Compute WaX from explicitly specified train/test tables and feature roles."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scripts._shared.contracts import validate_table
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts.analysis.attribution import WaxSettings, build_wax_tables, compute_or_load_wax
from scripts.data_processing.partitions import SplitJob
from scripts.data_processing.prepare import ROOT, output_path


def analyze(specification: Path, output: Path, settings_path: Path) -> dict:
    spec = yaml.safe_load(specification.read_text(encoding="utf-8"))
    required = {"task_id", "dataset", "target", "features", "train", "test"}
    if not isinstance(spec, dict) or required.difference(spec):
        raise ValueError(f"Analysis specification requires {sorted(required)}")
    features = tuple(spec["features"])
    roles = dict(spec["features"])
    target = str(spec["target"])
    if (
        not features
        or target in features
        or "ID" in features
        or any(not role for role in roles.values())
    ):
        raise ValueError("Declare nonempty feature roles, excluding the target and ID")
    paths = [(specification.parent / spec[side]).resolve() for side in ("train", "test")]
    train, test = [pd.read_csv(path, dtype={"ID": str}) for path in paths]
    for label, frame in (("train", train), ("test", test)):
        validate_table(frame, required=[target, *features], numeric=[target], keys=["ID"])
        if (frame.ID == "").any():
            raise ValueError(f"Empty {label} sample IDs")
        numeric = frame[list(features)].apply(pd.to_numeric, errors="raise").to_numpy(float)
        if np.isinf(numeric).any():
            raise ValueError(f"Infinite {label} feature values")
    if set(train.ID).intersection(test.ID):
        raise ValueError("Train and test sample identities overlap")
    output = output_path(output)
    if any(path == output or path.is_relative_to(output) for path in paths):
        raise ValueError("Analysis output overlaps its source tables")
    config = yaml.safe_load(settings_path.read_text(encoding="utf-8"))
    settings = WaxSettings(**config["wax"])
    job = SplitJob(
        manifest_path=specification,
        mode="explicit",
        alloy=str(spec.get("family", "specified")),
        dataset=str(spec["dataset"]),
        target=target,
        strategy=str(spec.get("strategy", "specified")),
        scenario=str(spec["task_id"]),
        fold_index=None,
        train_path=paths[0],
        test_path=paths[1],
        feature_columns=features,
        feature_roles=roles,
        train_identity={"row_hash": sha256(paths[0])},
        test_identity={"row_hash": sha256(paths[1])},
        test_subsets={},
    )
    result = compute_or_load_wax(job, train, test, settings, cache_dir=output / "cache")
    samples, contributions = build_wax_tables(job, test, result)
    atomic_csv(output / "sample_contributions.csv", samples)
    atomic_csv(output / "feature_contributions.csv", contributions)
    record = {
        "schema_version": 1,
        "task_id": spec["task_id"],
        "dataset": spec["dataset"],
        "settings": settings.as_dict(),
        "input_sha256": dict(zip(("train", "test"), map(sha256, paths))),
        "features": list(features),
        "roles": roles,
        "preprocessing": result.preprocess_metadata,
        "distance": float(samples.wax_distance.iloc[0]),
    }
    atomic_json(output / "manifest.json", record)
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--settings", type=Path, default=ROOT / "configs/wax.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "Model_Results/analysis")
    args = parser.parse_args(argv)
    print(json.dumps(analyze(args.spec, args.output, args.settings), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

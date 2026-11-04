"""Consolidate the imported model evaluations without invoking model training."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts._shared.contracts import InputBundle, validate_table
from scripts._shared.io import atomic_csv, atomic_json, sha256

CATEGORIES = ("pure_ood", "hybrid_ood/k5", "training_size_ood", "ti_leakage_matched")


def summarize_model_results(bundle: InputBundle, destination: Path) -> dict:
    """One CSV per experiment category, retaining every model/fold/evaluation ID.

    Source paths remain provenance strings; no path recorded inside a CSV is opened.
    Per-sample predictions and non-model evaluations remain in the input bundle.
    """
    destination = destination.resolve()
    if destination == bundle.root or destination.is_relative_to(bundle.root):
        raise ValueError("Summaries cannot overwrite the imported release")
    files = []
    for category in CATEGORIES:
        sources = sorted((bundle.root / category).glob("*/metrics.csv"))
        if not sources:
            raise FileNotFoundError(f"Missing imported model category: {category}")
        frames = []
        for path in sources:
            frame = bundle.table(
                path.relative_to(bundle.root).as_posix(), dtype=str, keep_default_na=False
            )
            frame.insert(0, "source_family", path.parent.name)
            frame.insert(0, "experiment_category", category)
            frames.append(frame)
        table = pd.concat(frames, ignore_index=True)
        validate_table(table, keys=["evaluation_id"])
        if (table.evaluation_id == "").any():
            raise ValueError(f"Empty evaluation identity in {category}")
        name = category.replace("/", "_") + ".csv"
        atomic_csv(destination / name, table)
        files.append(
            {
                "path": name,
                "rows": len(table),
                "sha256": sha256(destination / name),
                "source_tables": [p.relative_to(bundle.root).as_posix() for p in sources],
            }
        )
    report = {
        "schema_version": 1,
        "status": "pass",
        "kind": "imported_model_evaluations",
        "input_manifest_sha256": bundle.manifest_sha256,
        "files": files,
        "prediction_inputs": "v1/predictions",
        "scope": "Four model-result categories; this does not replace the source data for all paper panels.",
    }
    atomic_json(destination / "manifest.json", report)
    return report

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from data_processing.ood_types import PreparedFold, PreparedSplit

from .artifact_utils import json_ready, save_json
from .trace_plotting import SPLIT_MANIFEST_NAME, write_trace_artifacts


def stable_hash(payload: Any, length: int | None = None) -> str:
    serialized = json.dumps(
        json_ready(payload),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    return digest if length is None else digest[:length]


def canonical_row_hash(frame: pd.DataFrame) -> str:
    records = frame.where(pd.notna(frame), None).to_dict(orient="records")
    return stable_hash(records)


def extract_split_identity(frame: pd.DataFrame) -> dict[str, Any]:
    identity: dict[str, Any] = {
        "row_count": int(len(frame)),
        "row_hash": canonical_row_hash(frame),
    }
    if "ID" in frame.columns:
        identity["ids"] = json_ready(frame["ID"].tolist())
    if "__source_index__" in frame.columns:
        identity["source_indices"] = [int(value) for value in frame["__source_index__"]]
    return identity


def dataset_name_from_path(data_file: str) -> str:
    dataset_name = Path(data_file).stem
    suffixes = [
        "_Processed_cleaned",
        "_with_ID",
        "_withID",
        "_cleaned",
        "_processed",
        "_Processed",
    ]
    for suffix in suffixes:
        dataset_name = dataset_name.replace(suffix, "")
    return dataset_name


def safe_path_part(value: Any) -> str:
    text = str(value)
    for character in '<>:"/\\|?*':
        text = text.replace(character, "_")
    text = text.strip().strip(".")
    return text or "unnamed"


def build_split_output_dir(
    output_root: str | Path,
    alloy_type: str,
    data_file: str,
    target_column: str,
    method_name: str,
    representation_id: str | None = None,
) -> Path:
    base = (
        Path(output_root)
        / safe_path_part(alloy_type)
        / safe_path_part(dataset_name_from_path(data_file))
        / safe_path_part(target_column)
    )
    # Preserve the historical native layout so existing split roots remain
    # discoverable (and manifests generated before representation support keep
    # their paths).  Non-native representations get an explicit namespace to
    # allow composition/OFM/text artifacts for the same task to coexist.
    if representation_id is not None and str(representation_id) != "native":
        base = base / safe_path_part(representation_id)
    return base / safe_path_part(method_name)


def write_prepared_split(
    prepared_split: PreparedSplit,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    train_path = output_path / f"{prepared_split.train_label}.csv"
    test_path = output_path / f"{prepared_split.test_label}.csv"
    summary_path = output_path / "split_summary.json"
    prepared_split.train_df.to_csv(train_path, index=False, encoding="utf-8")
    prepared_split.test_df.to_csv(test_path, index=False, encoding="utf-8")
    save_json(summary_path, prepared_split.summary)

    test_set_files: dict[str, str] = {}
    if prepared_split.test_sets:
        test_sets_dir = output_path / "test_sets"
        test_sets_dir.mkdir(parents=True, exist_ok=True)
        for name, frame in prepared_split.test_sets.items():
            path = test_sets_dir / f"{name}.csv"
            frame.to_csv(path, index=False, encoding="utf-8")
            test_set_files[str(name)] = str(path)

    artifacts: dict[str, Any] = {
        "train_file": str(train_path),
        "test_file": str(test_path),
        "combined_test_file": str(test_path),
        "summary_file": str(summary_path),
    }
    if test_set_files:
        artifacts["test_set_files"] = test_set_files
    if prepared_split.trace is not None:
        trace_files = write_trace_artifacts(
            prepared_split.trace,
            output_path / "trace",
            prepared_split.target_col,
        )
        artifacts["trace_dir"] = str(output_path / "trace")
        artifacts["trace_manifest"] = trace_files["split_manifest"]
    return artifacts


def _single_manifest_entry(
    artifacts: dict[str, Any],
    split: PreparedSplit,
) -> dict[str, Any]:
    train_frame = pd.read_csv(artifacts["train_file"])
    test_frame = pd.read_csv(artifacts["test_file"])
    test_set_files = {
        str(name): str(path) for name, path in artifacts.get("test_set_files", {}).items()
    }
    entry: dict[str, Any] = {
        "train_file": artifacts["train_file"],
        "test_file": artifacts["test_file"],
        "summary_file": artifacts["summary_file"],
        "trace_dir": artifacts.get("trace_dir"),
        "trace_manifest": artifacts.get("trace_manifest"),
        "train_label": split.train_label,
        "test_label": split.test_label,
        "split_summary": split.summary,
        "train_identity": extract_split_identity(train_frame),
        "test_identity": extract_split_identity(test_frame),
    }
    if test_set_files:
        entry["combined_test_file"] = artifacts.get(
            "combined_test_file",
            artifacts["test_file"],
        )
        entry["test_set_files"] = test_set_files
        entry["test_set_identities"] = {
            name: extract_split_identity(pd.read_csv(path))
            for name, path in test_set_files.items()
        }
    return entry


def write_split_bundle(
    output_dir: str | Path,
    result: PreparedSplit | list[PreparedFold],
    *,
    alloy_type: str,
    data_file: str,
    target_column: str,
    method_name: str,
    method_params: dict[str, Any],
    random_state: int,
    skip_existing: bool = False,
    representation_id: str = "native",
    representation_kind: str = "native",
    embedding_model: str | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    manifest_path = output_path / SPLIT_MANIFEST_NAME
    if output_path.exists():
        if skip_existing and manifest_path.exists():
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        raise FileExistsError(
            f"split output already exists: {output_path}; remove it explicitly or use --skip-existing"
        )

    common = {
        "schema_version": 1,
        "output_dir": str(output_path),
        "alloy_type": alloy_type,
        "data_file": str(data_file),
        "target_column": target_column,
        "split_strategy": method_name,
        "method_params": method_params,
        "random_state": int(random_state),
        "representation_id": representation_id,
        "representation_kind": representation_kind,
        "embedding_model": embedding_model,
        "task_id": task_id,
    }
    if isinstance(result, list):
        fold_entries: list[dict[str, Any]] = []
        for fold in result:
            split_dir = output_path / "folds" / f"fold_{fold.fold_index}" / "split_data"
            artifacts = write_prepared_split(fold.split, split_dir)
            fold_entries.append(
                {
                    "fold_index": int(fold.fold_index),
                    "held_out_cluster_id": int(fold.held_out_cluster_id),
                    "metadata": fold.metadata,
                    **_single_manifest_entry(artifacts, fold.split),
                }
            )
        manifest = {
            **common,
            "is_multi_fold": True,
            "fold_count": len(fold_entries),
            "folds": fold_entries,
        }
    else:
        artifacts = write_prepared_split(result, output_path / "split_data")
        manifest = {
            **common,
            "is_multi_fold": False,
            "split": _single_manifest_entry(artifacts, result),
        }
    save_json(manifest_path, manifest)
    return manifest


# Backward-compatible private aliases used by the previous script module.
_dataset_name_from_path = dataset_name_from_path
_safe_path_part = safe_path_part

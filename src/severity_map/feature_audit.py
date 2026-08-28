"""Symmetric, deduplicated representation feature-audit exports."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .artifacts import atomic_write_csv, atomic_write_json, atomic_write_parquet, sha256_file


@dataclass(frozen=True, slots=True)
class FeatureAuditResult:
    """Paths and index for one symmetric two-representation audit bundle."""

    index: pd.DataFrame
    manifest_path: Path


def _frame_digest(frame: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update("\x1f".join(map(str, frame.columns)).encode("utf-8"))
    digest.update("\x1f".join(map(str, frame.dtypes)).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return digest.hexdigest()


def _validate_matrix(frame: pd.DataFrame, label: str) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty or "sample_id" not in frame:
        raise ValueError(f"{label} is empty or lacks sample_id")
    ids = frame["sample_id"].astype(str)
    if ids.duplicated().any() or ids.str.strip().eq("").any():
        raise ValueError(f"{label} contains duplicate or blank sample IDs")
    if frame.columns.has_duplicates:
        raise ValueError(f"{label} contains duplicate columns")


def export_feature_audit(
    *,
    canonical_matrices: Mapping[str, pd.DataFrame],
    transformed_tests: Mapping[tuple[str, str, str, str], pd.DataFrame],
    target_table: pd.DataFrame,
    fold_membership: pd.DataFrame,
    feature_catalog: pd.DataFrame,
    model_manifest: pd.DataFrame,
    output_dir: str | Path,
) -> FeatureAuditResult:
    """Export one full raw matrix per representation plus fold test transforms.

    Full training matrices are intentionally not repeated. Exact training and test
    membership, saved preprocessors, raw canonical matrices, and transformed test
    matrices are sufficient to replay every prediction.
    """

    if not canonical_matrices or not transformed_tests:
        raise ValueError("feature audit requires canonical matrices and transformed tests")
    root = Path(output_dir).resolve(strict=False)
    matrix_dir = root / "canonical_matrices"
    object_dir = root / "transformed_test_objects"
    records: list[dict[str, Any]] = []

    canonical_ids: dict[str, set[str]] = {}
    for representation_id, frame in sorted(canonical_matrices.items()):
        _validate_matrix(frame, f"canonical matrix {representation_id}")
        path = matrix_dir / f"{representation_id}.parquet"
        atomic_write_parquet(path, frame)
        canonical_ids[representation_id] = set(frame["sample_id"].astype(str))
        records.append(
            {
                "artifact_type": "canonical_raw_matrix",
                "task_id": "",
                "protocol": "",
                "fold": "",
                "representation_id": representation_id,
                "row_count": len(frame),
                "column_count": len(frame.columns),
                "feature_order": "\x1f".join(map(str, frame.columns[1:])),
                "content_digest": _frame_digest(frame),
                "path": path.relative_to(root).as_posix(),
                "sha256": sha256_file(path),
            }
        )

    written: dict[str, Path] = {}
    for key in sorted(transformed_tests):
        if len(key) != 4 or any(not str(value).strip() for value in key):
            raise ValueError(f"invalid transformed-test key: {key}")
        task_id, protocol, fold, representation_id = key
        if representation_id not in canonical_ids:
            raise ValueError(f"transformed test has no canonical matrix: {representation_id}")
        frame = transformed_tests[key]
        _validate_matrix(frame, f"transformed test {key}")
        if not set(frame["sample_id"].astype(str)).issubset(canonical_ids[representation_id]):
            raise ValueError(f"transformed test IDs are outside canonical matrix: {key}")
        digest = _frame_digest(frame)
        path = object_dir / f"{digest}.parquet"
        if digest not in written:
            atomic_write_parquet(path, frame)
            written[digest] = path
        records.append(
            {
                "artifact_type": "model_input_test",
                "task_id": task_id,
                "protocol": protocol,
                "fold": fold,
                "representation_id": representation_id,
                "row_count": len(frame),
                "column_count": len(frame.columns),
                "feature_order": "\x1f".join(map(str, frame.columns[1:])),
                "content_digest": digest,
                "path": path.relative_to(root).as_posix(),
                "sha256": sha256_file(path),
            }
        )

    canonical_sets = list(canonical_ids.values())
    if any(values != canonical_sets[0] for values in canonical_sets[1:]):
        raise ValueError("canonical representations do not contain the same sample universe")

    required_membership = {
        "task_id",
        "protocol",
        "fold",
        "representation_id",
        "sample_id",
        "role",
    }
    if required_membership.difference(fold_membership.columns):
        raise ValueError("fold membership is missing required identity columns")
    if set(fold_membership["role"].astype(str)) != {"train", "test"}:
        raise ValueError("fold membership roles must be exactly train and test")
    if target_table.empty or "sample_id" not in target_table:
        raise ValueError("target table must contain shared sample_id")
    target_ids = target_table["sample_id"].astype(str)
    if target_ids.duplicated().any() or set(target_ids) != canonical_sets[0]:
        raise ValueError("target table does not match the canonical sample universe")
    for representation_id, group in fold_membership.groupby("representation_id", sort=False):
        if representation_id in canonical_ids and not set(group["sample_id"].astype(str)).issubset(
            canonical_ids[str(representation_id)]
        ):
            raise ValueError(f"fold membership IDs are outside {representation_id} canonical matrix")
    if feature_catalog.empty or not {
        "representation_id",
        "feature_index",
        "feature_name",
    }.issubset(feature_catalog.columns):
        raise ValueError("feature catalog is incomplete")
    if model_manifest.empty:
        raise ValueError("model manifest must not be empty")

    atomic_write_csv(root / "targets.csv", target_table)
    atomic_write_csv(root / "fold_membership.csv", fold_membership)
    atomic_write_csv(root / "feature_catalog.csv", feature_catalog)
    atomic_write_csv(root / "model_preprocessor_manifest.csv", model_manifest)
    index = pd.DataFrame.from_records(records)
    atomic_write_csv(root / "feature_audit_index.csv", index)
    manifest_path = root / "feature_audit_manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "schema_version": 2,
            "scientific_contract": (
                "one full raw matrix per representation; exact fold membership and saved "
                "train-only preprocessors reconstruct training inputs; only transformed test "
                "matrices are retained for direct prediction replay"
            ),
            "canonical_representation_count": len(canonical_matrices),
            "transformed_test_reference_count": len(transformed_tests),
            "unique_transformed_test_object_count": len(written),
            "records": index.to_dict(orient="records"),
        },
    )
    return FeatureAuditResult(index=index, manifest_path=manifest_path)


# Deliberately fail old four-full-matrix usage instead of silently recreating repeated train matrices.
def export_deduplicated_feature_audit(*args: Any, **kwargs: Any) -> tuple[pd.DataFrame, Path]:
    raise RuntimeError(
        "export_deduplicated_feature_audit was removed in schema v2; use export_feature_audit "
        "with canonical matrices, fold membership, and transformed test matrices"
    )

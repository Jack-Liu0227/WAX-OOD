"""Compact, fit-free replay artifacts for task-level publication outputs.

Replay bundles are intentionally not prediction models.  They preserve the exact
core result tables plus compact numerical state supplied by the fitting workflow,
and may only be replayed against the identical scientific configuration and inputs.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .config import AnalysisConfig
from .data import threshold_paths

REPLAY_SCHEMA_VERSION = 1
REPLAY_FILENAME = "replay_v1.joblib"
CORE_TABLE_FILENAMES = (
    "candidate_trace.csv",
    "wax_persistence_summary.csv",
    "causal_effect_summary.csv",
    "dose_response_summary.csv",
)


class ReplayValidationError(ValueError):
    """Raised when a replay artifact does not match its inputs or configuration."""


@dataclass(frozen=True)
class ReplayResult:
    """Files materialized by one fit-free task replay."""

    task_id: str
    output_dir: Path
    files: tuple[Path, ...]
    checked: bool


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative_file(path: Path, root: Path) -> tuple[Path, str]:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    try:
        relative = resolved_path.relative_to(resolved_root)
    except ValueError as exc:
        raise ReplayValidationError(
            f"replay inputs must be inside project_root: {resolved_path}"
        ) from exc
    if not resolved_path.is_file():
        raise ReplayValidationError(f"replay input is not a file: {resolved_path}")
    return resolved_path, relative.as_posix()


def _normalise_config_value(value: Any, root: Path) -> Any:
    if isinstance(value, Path):
        resolved = value.resolve()
        try:
            return resolved.relative_to(root.resolve()).as_posix()
        except ValueError as exc:
            raise ReplayValidationError(
                f"configured scientific paths must be inside project_root: {resolved}"
            ) from exc
    if isinstance(value, Mapping):
        return {
            str(key): _normalise_config_value(item, root)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_normalise_config_value(item, root) for item in value]
    return value


def scientific_config_payload(config: AnalysisConfig) -> dict[str, Any]:
    """Return the canonical, output-location-independent scientific configuration."""
    payload = asdict(config)
    payload.pop("project_root", None)
    payload.pop("output_root", None)
    payload.pop("model_root", None)
    return _normalise_config_value(payload, config.project_root)


def scientific_config_sha256(config: AnalysisConfig) -> str:
    """Hash the scientific configuration while allowing a different replay output."""
    encoded = json.dumps(
        scientific_config_payload(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return _sha256_bytes(encoded)


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    buffer = io.StringIO(newline="")
    frame.to_csv(buffer, index=False, lineterminator=os.linesep)
    return b"\xef\xbb\xbf" + buffer.getvalue().encode("utf-8")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_joblib(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        descriptor, name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        os.close(descriptor)
        temporary = Path(name)
        joblib.dump(dict(payload), temporary, compress=3, protocol=5)
        with temporary.open("rb+") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in ("joblib", "numpy", "pandas", "scikit-learn", "scipy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unavailable"
    return versions


def _reject_fitted_objects(value: Any, location: str = "model_state") -> None:
    if callable(getattr(value, "fit", None)) or callable(getattr(value, "predict", None)):
        raise ReplayValidationError(
            f"{location} contains an estimator; store compact numerical state instead"
        )
    if value is None or isinstance(value, (str, bytes, bool, int, float, complex, np.generic)):
        return
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject or value.dtype.kind not in "biufc":
            raise ReplayValidationError(
                f"{location} must contain only compact numerical state; "
                f"array dtype {value.dtype} is not allowed"
            )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, (str, bytes, bool, int, float, np.generic)):
                raise ReplayValidationError(
                    f"{location} must contain only compact numerical state; "
                    f"mapping key type {type(key).__name__} is not allowed"
                )
            _reject_fitted_objects(item, f"{location}.{key}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _reject_fitted_objects(item, f"{location}[{index}]")
    else:
        raise ReplayValidationError(
            f"{location} must contain only compact numerical state; "
            f"type {type(value).__name__} is not allowed"
        )


def _expected_task_inputs(
    config: AnalysisConfig,
    dataset_id: str,
    task_id: str,
) -> set[str]:
    dataset = next(
        (item for item in config.datasets if item.dataset_id == dataset_id),
        None,
    )
    if dataset is None:
        raise ReplayValidationError(f"unknown dataset_id for replay: {dataset_id!r}")
    if task_id not in {task.task_id for task in dataset.tasks}:
        raise ReplayValidationError(
            f"task_id {task_id!r} does not belong to dataset {dataset_id!r}"
        )
    paths = [dataset.path]
    for threshold in config.discovery.thresholds:
        paths.extend(threshold_paths(config.discovery, task_id, threshold))
    return {
        _relative_file(path, config.project_root)[1]
        for path in paths
    }


def _validate_identity(
    config: AnalysisConfig,
    dataset_id: str,
    task_id: str,
    sample_ids: Sequence[str],
    feature_order: Sequence[str],
    control_order: Sequence[str],
    treatment_order: Sequence[str],
) -> dict[str, Any]:
    datasets = [dataset for dataset in config.datasets if dataset.dataset_id == dataset_id]
    if len(datasets) != 1:
        raise ReplayValidationError(f"unknown dataset_id for replay: {dataset_id!r}")
    if task_id not in {task.task_id for task in datasets[0].tasks}:
        raise ReplayValidationError(
            f"task_id {task_id!r} does not belong to dataset {dataset_id!r}"
        )

    def ordered_strings(values: Sequence[str], name: str) -> tuple[str, ...]:
        output = tuple(str(value) for value in values)
        if len(output) != len(set(output)):
            raise ReplayValidationError(f"{name} contains duplicates")
        return output

    samples = ordered_strings(sample_ids, "sample_ids")
    if not samples:
        raise ReplayValidationError("sample_ids must not be empty")
    return {
        "dataset_id": dataset_id,
        "task_id": task_id,
        "sample_ids": samples,
        "feature_order": ordered_strings(feature_order, "feature_order"),
        "control_order": ordered_strings(control_order, "control_order"),
        "treatment_order": ordered_strings(treatment_order, "treatment_order"),
    }


def write_task_replay(
    path: str | Path,
    *,
    config: AnalysisConfig,
    dataset_id: str,
    task_id: str,
    sample_ids: Sequence[str],
    feature_order: Sequence[str],
    control_order: Sequence[str],
    treatment_order: Sequence[str],
    tables: Mapping[str, pd.DataFrame],
    input_paths: Sequence[str | Path],
    model_state: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Write one compact replay artifact atomically.

    Only the four publication-core tables are accepted.  All configured inputs are
    represented by project-relative paths and SHA-256 hashes.
    """
    artifact = Path(path).resolve()
    if artifact.name != REPLAY_FILENAME:
        raise ReplayValidationError(f"replay artifact must be named {REPLAY_FILENAME!r}")
    if set(tables) != set(CORE_TABLE_FILENAMES):
        raise ReplayValidationError(
            "tables must contain exactly: " + ", ".join(CORE_TABLE_FILENAMES)
        )
    encoded_tables: dict[str, dict[str, Any]] = {}
    for filename in CORE_TABLE_FILENAMES:
        frame = tables[filename]
        if not isinstance(frame, pd.DataFrame):
            raise ReplayValidationError(f"table {filename!r} is not a pandas DataFrame")
        if frame.columns.has_duplicates:
            raise ReplayValidationError(f"table {filename!r} has duplicate columns")
        csv_payload = _csv_bytes(frame)
        encoded_tables[filename] = {
            "csv_bytes": csv_payload,
            "sha256": _sha256_bytes(csv_payload),
            "rows": int(len(frame)),
            "columns": tuple(str(column) for column in frame.columns),
            "dtypes": tuple(str(dtype) for dtype in frame.dtypes),
        }

    state = {} if model_state is None else dict(model_state)
    _reject_fitted_objects(state)
    input_records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_path in input_paths:
        resolved, relative = _relative_file(Path(raw_path), config.project_root)
        if relative in seen:
            raise ReplayValidationError(f"duplicate replay input: {relative}")
        seen.add(relative)
        input_records.append(
            {
                "path": relative,
                "sha256": _sha256_file(resolved),
                "size_bytes": resolved.stat().st_size,
            }
        )
    if not input_records:
        raise ReplayValidationError("input_paths must not be empty")
    input_records.sort(key=lambda item: item["path"])

    expected_inputs = _expected_task_inputs(config, dataset_id, task_id)
    missing_inputs = sorted(expected_inputs - seen)
    unexpected_inputs = sorted(seen - expected_inputs)
    dataset_spec = next(
        dataset for dataset in config.datasets if dataset.dataset_id == dataset_id
    )
    raw_dataset_relative = _relative_file(dataset_spec.path, config.project_root)[1]
    if raw_dataset_relative in missing_inputs:
        raise ReplayValidationError(
            "the configured raw dataset must be included in input_paths: "
            f"{raw_dataset_relative}"
        )
    if missing_inputs or unexpected_inputs:
        details: list[str] = []
        if missing_inputs:
            details.append("missing=" + ",".join(missing_inputs))
        if unexpected_inputs:
            details.append("unexpected=" + ",".join(unexpected_inputs))
        raise ReplayValidationError(
            "input_paths must contain exactly the configured task inputs: "
            + "; ".join(details)
        )

    identity = _validate_identity(
        config,
        dataset_id,
        task_id,
        sample_ids,
        feature_order,
        control_order,
        treatment_order,
    )
    recorded_provenance = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
    }
    if provenance:
        recorded_provenance.update(dict(provenance))
    bundle = {
        "schema_version": REPLAY_SCHEMA_VERSION,
        "artifact_type": "wax_causal_discovery_task_replay",
        "identity": identity,
        "scientific_config": scientific_config_payload(config),
        "scientific_config_sha256": scientific_config_sha256(config),
        "inputs": tuple(input_records),
        "tables": encoded_tables,
        "model_state": state,
        "provenance": recorded_provenance,
    }
    _atomic_joblib(artifact, bundle)
    return artifact


def _validate_loaded_bundle(bundle: Any) -> dict[str, Any]:
    if not isinstance(bundle, dict):
        raise ReplayValidationError("replay artifact root must be a mapping")
    if bundle.get("schema_version") != REPLAY_SCHEMA_VERSION:
        raise ReplayValidationError(
            f"unsupported replay schema version: {bundle.get('schema_version')!r}"
        )
    if bundle.get("artifact_type") != "wax_causal_discovery_task_replay":
        raise ReplayValidationError("not a WaX causal-discovery replay artifact")
    identity = bundle.get("identity")
    if not isinstance(identity, dict) or not identity.get("task_id"):
        raise ReplayValidationError("replay artifact has no task identity")
    tables = bundle.get("tables")
    if not isinstance(tables, dict) or set(tables) != set(CORE_TABLE_FILENAMES):
        raise ReplayValidationError("replay artifact does not contain the four core tables")
    for filename in CORE_TABLE_FILENAMES:
        record = tables[filename]
        if not isinstance(record, dict) or not isinstance(record.get("csv_bytes"), bytes):
            raise ReplayValidationError(f"invalid replay table record: {filename}")
        if _sha256_bytes(record["csv_bytes"]) != record.get("sha256"):
            raise ReplayValidationError(f"stored replay table hash mismatch: {filename}")
    _reject_fitted_objects(bundle.get("model_state", {}))
    return bundle


def _validate_against_config(bundle: Mapping[str, Any], config: AnalysisConfig) -> None:
    expected = bundle.get("scientific_config_sha256")
    actual = scientific_config_sha256(config)
    if expected != actual:
        raise ReplayValidationError(
            f"scientific configuration hash mismatch: expected {expected}, got {actual}"
        )
    identity = bundle.get("identity", {})
    expected_inputs = _expected_task_inputs(
        config,
        str(identity.get("dataset_id", "")),
        str(identity.get("task_id", "")),
    )
    observed_inputs = {str(record.get("path", "")) for record in bundle.get("inputs", ())}
    if observed_inputs != expected_inputs:
        raise ReplayValidationError(
            "stored replay inputs do not match the configured task inputs: "
            f"missing={sorted(expected_inputs - observed_inputs)!r}; "
            f"unexpected={sorted(observed_inputs - expected_inputs)!r}"
        )
    root = config.project_root.resolve()
    for record in bundle.get("inputs", ()):
        relative = Path(str(record.get("path", "")))
        candidate = (root / relative).resolve()
        try:
            candidate.relative_to(root)
        except ValueError as exc:
            raise ReplayValidationError(f"unsafe replay input path: {relative}") from exc
        if not candidate.is_file():
            raise ReplayValidationError(f"replay input is missing: {relative.as_posix()}")
        actual_hash = _sha256_file(candidate)
        if actual_hash != record.get("sha256"):
            raise ReplayValidationError(
                "replay input hash mismatch for "
                f"{relative.as_posix()}: expected {record.get('sha256')}, got {actual_hash}"
            )


def load_replay_bundle(
    path: str | Path,
    *,
    config: AnalysisConfig | None = None,
) -> dict[str, Any]:
    """Load and validate a trusted local replay artifact."""
    artifact = Path(path).resolve()
    if not artifact.is_file():
        raise ReplayValidationError(f"replay artifact is missing: {artifact}")
    try:
        loaded = joblib.load(artifact)
    except Exception as exc:
        raise ReplayValidationError(f"unable to load replay artifact: {artifact}") from exc
    bundle = _validate_loaded_bundle(loaded)
    if config is not None:
        _validate_against_config(bundle, config)
    return bundle


def update_task_replay_model_state(
    path: str | Path,
    *,
    config: AnalysisConfig,
    model_state: Mapping[str, Any],
    provenance_updates: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically update compact state while preserving the exact replayed CSV bytes."""
    artifact = Path(path).resolve()
    bundle = load_replay_bundle(artifact, config=config)
    state = dict(model_state)
    _reject_fitted_objects(state)
    updated = dict(bundle)
    updated["model_state"] = state
    provenance = dict(bundle.get("provenance", {}))
    provenance["model_state_updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    if provenance_updates:
        provenance.update(dict(provenance_updates))
    updated["provenance"] = provenance
    _atomic_joblib(artifact, updated)
    load_replay_bundle(artifact, config=config)
    return artifact


def replay_task(
    path: str | Path,
    *,
    config: AnalysisConfig,
    output_dir: str | Path,
    check: bool = False,
    expected_dataset_id: str | None = None,
    expected_task_id: str | None = None,
) -> ReplayResult:
    """Materialize one task's core CSVs without invoking any estimator."""
    bundle = load_replay_bundle(path, config=config)
    identity = bundle["identity"]
    observed = (str(identity["dataset_id"]), str(identity["task_id"]))
    expected = (
        observed[0] if expected_dataset_id is None else str(expected_dataset_id),
        observed[1] if expected_task_id is None else str(expected_task_id),
    )
    if observed != expected:
        raise ReplayValidationError(
            "task identity mismatch: "
            f"expected dataset/task {expected!r}, bundle contains {observed!r}"
        )
    destination = Path(output_dir).resolve()
    files: list[Path] = []
    for filename in CORE_TABLE_FILENAMES:
        record = bundle["tables"][filename]
        target = destination / filename
        _atomic_bytes(target, record["csv_bytes"])
        if check and _sha256_file(target) != record["sha256"]:
            raise ReplayValidationError(f"materialized replay table hash mismatch: {target}")
        files.append(target)
    return ReplayResult(
        task_id=observed[1],
        output_dir=destination,
        files=tuple(files),
        checked=check,
    )


__all__ = [
    "CORE_TABLE_FILENAMES",
    "REPLAY_FILENAME",
    "REPLAY_SCHEMA_VERSION",
    "ReplayResult",
    "ReplayValidationError",
    "load_replay_bundle",
    "replay_task",
    "scientific_config_payload",
    "scientific_config_sha256",
    "update_task_replay_model_state",
    "write_task_replay",
]

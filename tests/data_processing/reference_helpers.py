from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def canonical_row_hash(frame: pd.DataFrame) -> str:
    records = frame.where(pd.notna(frame), None).to_dict(orient="records")
    serialized = json.dumps(
        json_ready(records), sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def csv_roundtrip(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes exactly as persisted split CSV artifacts are reloaded."""
    return pd.read_csv(io.StringIO(frame.to_csv(index=False)))


def load_reference_manifest(
    reference_root: Path, alloy_type: str, dataset_name: str, target_col: str, strategy: str
) -> tuple[Path, dict[str, Any]]:
    strategy_root = reference_root / alloy_type / dataset_name / target_col / strategy
    manifests = sorted(strategy_root.glob("*/split_manifest.json"))
    if len(manifests) != 1:
        raise AssertionError(
            f"expected exactly one reference manifest under {strategy_root}, found {len(manifests)}"
        )
    path = manifests[0]
    return (path, json.loads(path.read_text(encoding="utf-8")))


def resolve_reference_artifact(reference_root: Path, manifest_path: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidates = [reference_root.parents[1] / path, manifest_path.parent / path, Path.cwd() / path]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"could not resolve reference artifact: {raw_path}")


def assert_frame_identity(frame: pd.DataFrame, expected: dict[str, Any]) -> None:
    normalized = csv_roundtrip(frame)
    assert len(normalized) == expected["row_count"]
    assert canonical_row_hash(normalized) == expected["row_hash"]
    if "ids" in expected:
        assert json_ready(normalized["ID"].tolist()) == expected["ids"]


def assert_frames_identical(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    normalized_actual = csv_roundtrip(actual)
    normalized_expected = csv_roundtrip(expected)
    assert list(normalized_actual.columns) == list(normalized_expected.columns)
    assert len(normalized_actual) == len(normalized_expected)
    assert canonical_row_hash(normalized_actual) == canonical_row_hash(normalized_expected)
    if "ID" in normalized_actual.columns:
        assert json_ready(normalized_actual["ID"].tolist()) == json_ready(
            normalized_expected["ID"].tolist()
        )

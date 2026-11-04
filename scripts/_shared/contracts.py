from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts._shared.io import sha256


def safe_path(root: Path, relative: str) -> Path:
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"Expected an input-relative path: {relative}")
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes input bundle: {relative}")
    return candidate


def validate_table(
    frame: pd.DataFrame,
    *,
    required: Sequence[str] = (),
    numeric: Sequence[str] = (),
    keys: Sequence[str] = (),
) -> None:
    missing = {*required, *numeric, *keys}.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if numeric:
        values = frame[list(numeric)].apply(pd.to_numeric, errors="raise").to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite numeric inputs in {list(numeric)}")
    if keys and (frame[list(keys)].isna().any().any() or frame.duplicated(list(keys)).any()):
        raise ValueError(f"Missing or duplicate sample/evaluation identities: {list(keys)}")


@dataclass
class InputBundle:
    root: Path
    reads: dict[str, str] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.root = self.root.resolve()
        manifest = self.root / "manifest.json"
        payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
        if payload.get("schema_version") != 1:
            raise ValueError("Unsupported Model_Results manifest schema")
        self._files = {entry["path"]: entry for entry in payload["files"]}
        if len(self._files) != len(payload["files"]):
            raise ValueError("Duplicate paths in input manifest")
        self.manifest_sha256 = sha256(manifest)

    def path(self, relative: str) -> Path:
        if relative not in self._files:
            raise ValueError(f"Input is not declared in the release manifest: {relative}")
        path = safe_path(self.root, relative)
        expected = self._files[relative]
        actual = sha256(path)
        if actual != expected["sha256"] or path.stat().st_size != expected["size_bytes"]:
            raise ValueError(f"Input hash mismatch: {relative}")
        self.reads[relative] = actual
        return path

    def table(
        self,
        relative: str,
        *,
        required: Sequence[str] = (),
        numeric: Sequence[str] = (),
        keys: Sequence[str] = (),
        **kwargs: Any,
    ) -> pd.DataFrame:
        kwargs.setdefault("float_precision", "round_trip")
        frame = pd.read_csv(self.path(relative), **kwargs)
        validate_table(frame, required=required, numeric=numeric, keys=keys)
        return frame

    def verify(self) -> dict[str, Any]:
        for relative in self._files:
            self.path(relative)
        report = json.loads(self.path("validation_report.json").read_text(encoding="utf-8"))
        if report["status"] != "pass":
            raise ValueError("The source input export did not pass validation")
        return {
            "status": "pass",
            "files": len(self._files),
            "manifest_sha256": self.manifest_sha256,
        }

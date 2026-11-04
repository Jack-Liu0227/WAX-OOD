import json
from pathlib import Path

import pandas as pd
import pytest

from scripts._shared.contracts import InputBundle, validate_table
from scripts._shared.io import sha256


def test_bundle_rejects_modified_input_and_undeclared_files(tmp_path: Path) -> None:
    path = tmp_path / "measurements.csv"
    path.write_text("sample,viscosity\nbatch-001,3.2\n", encoding="utf-8")
    payload = {
        "schema_version": 1,
        "files": [{"path": path.name, "sha256": sha256(path), "size_bytes": path.stat().st_size}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(payload), encoding="utf-8")
    bundle = InputBundle(tmp_path)
    assert (
        bundle.table(path.name, keys=["sample"], numeric=["viscosity"])["sample"].iloc[0]
        == "batch-001"
    )
    with pytest.raises(ValueError, match="not declared"):
        bundle.path("../secret.csv")
    path.write_text("sample,viscosity\nbatch-001,99\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        bundle.table(path.name)


def test_invalid_scientific_records_are_not_silently_dropped() -> None:
    with pytest.raises(ValueError, match="Nonfinite"):
        validate_table(pd.DataFrame({"flux": [1.0, float("nan")]}), numeric=["flux"])
    with pytest.raises(ValueError, match="duplicate"):
        validate_table(pd.DataFrame({"sample": ["001", "001"]}), keys=["sample"])

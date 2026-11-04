from __future__ import annotations

import pandas as pd

from scripts.data_processing.artifacts import extract_split_identity
from scripts.data_processing.validation import _compare_identity


def test_identity_comparison_reports_dtype_only_hash_drift_as_warning() -> None:
    expected = extract_split_identity(pd.DataFrame({"ID": [1, 2], "reference_id": [71, 72]}))
    actual = pd.DataFrame({"ID": [1, 2], "reference_id": ["71", "72"]})
    differences, warnings = _compare_identity(actual, expected, "test_identity")
    assert differences == []
    assert warnings == ["test_identity:row_hash_dtype_only"]


def test_identity_comparison_keeps_membership_changes_as_mismatch() -> None:
    expected = extract_split_identity(pd.DataFrame({"ID": [1, 2], "value": [3.0, 4.0]}))
    actual = pd.DataFrame({"ID": [1, 3], "value": [3.0, 4.0]})
    differences, warnings = _compare_identity(actual, expected, "test_identity")
    assert differences == ["test_identity"]
    assert warnings == []

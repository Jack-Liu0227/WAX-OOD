"""Portable numeric estimator state, with no dependency on a Python pickle namespace."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from scripts._shared.io import sha256

ESTIMATORS = {cls.__name__: cls for cls in (StandardScaler, PCA, TSNE)}


def save_estimators(path: Path, estimators: dict[str, Any]) -> dict[str, Any]:
    arrays: dict[str, np.ndarray] = {}
    records: dict[str, Any] = {}
    for name, estimator in estimators.items():
        if type(estimator).__name__ not in ESTIMATORS:
            raise TypeError(f"Unsupported numeric estimator: {type(estimator).__name__}")
        state = {}
        for attribute, value in vars(estimator).items():
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    raise TypeError(f"Non-numeric estimator state: {name}.{attribute}")
                key = f"{name}__{attribute}"
                arrays[key] = value
                state[attribute] = {"array": key}
            elif isinstance(value, np.generic):
                state[attribute] = value.item()
            elif value is None or isinstance(value, (str, int, float, bool, list, tuple, dict)):
                state[attribute] = value
            else:
                raise TypeError(f"Unsupported estimator state: {name}.{attribute}")
        records[name] = {"type": type(estimator).__name__, "state": state}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
    return records


def load_estimators(path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    expected = manifest["portable_files"].get(path.name)
    if not expected or sha256(path) != expected:
        raise ValueError(f"Numeric state checksum mismatch: {path}")
    result = {}
    with np.load(path, allow_pickle=False) as arrays:
        for name, record in manifest["estimators"].items():
            if record["type"] not in ESTIMATORS:
                raise ValueError(f"Unsupported estimator: {record['type']}")
            estimator = ESTIMATORS[record["type"]]()
            for attribute, value in record["state"].items():
                if isinstance(value, dict) and "array" in value:
                    value = arrays[value["array"]].copy()
                elif isinstance(value, dict) and "informational_repr" in value:
                    raise ValueError(f"Incomplete numerical state: {name}.{attribute}")
                setattr(estimator, attribute, value)
            result[name] = estimator
    return result

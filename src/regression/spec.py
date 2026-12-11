"""Declarative specifications and input preparation for relational regression."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def _require_columns(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"missing required columns: {missing}")


def _numeric(frame: pd.DataFrame, columns: Sequence[str]) -> None:
    if not columns:
        return
    _require_columns(frame, columns)
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError(f"columns must contain finite numeric values: {list(columns)}")


def normalize_interactions(
    interactions: Mapping[str, tuple[str, str]] | Sequence[tuple[str, str]] | None,
) -> dict[str, tuple[str, str]]:
    """Normalize interaction specifications into `{output_column: (left, right)}`."""

    if interactions is None:
        return {}
    if isinstance(interactions, Mapping):
        normalized: dict[str, tuple[str, str]] = {}
        for name, pair in interactions.items():
            if len(pair) != 2:
                raise ValueError(f"interaction pair must have length 2: {name!r}")
            normalized[str(name)] = (str(pair[0]), str(pair[1]))
        return normalized
    normalized = {}
    for pair in interactions:
        if len(pair) != 2:
            raise ValueError(f"interaction pair must have length 2: {pair!r}")
        left, right = str(pair[0]), str(pair[1])
        normalized[f"{left}_x_{right}"] = (left, right)
    return normalized


@dataclass(frozen=True)
class RelationSpec:
    """Dataset-agnostic specification linking predictors, controls, and a target."""

    target: str
    predictors: tuple[str, ...] = ()
    effects: Mapping[str, str] | None = None
    interactions: Mapping[str, tuple[str, str]] | tuple[tuple[str, str], ...] = ()
    standardize_fields: tuple[str, ...] = ()
    environment_col: str | None = None
    weights_col: str | None = None
    blocks: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    nested_blocks: Mapping[str, Mapping[str, tuple[str, ...]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not str(self.target).strip():
            raise ValueError("target column name must be non-empty")
        object.__setattr__(self, "target", str(self.target))
        object.__setattr__(self, "predictors", tuple(str(col) for col in self.predictors))
        object.__setattr__(
            self,
            "effects",
            {str(k): str(v) for k, v in self.effects.items()} if self.effects else None,
        )
        object.__setattr__(
            self, "interactions", normalize_interactions(self.interactions)
        )
        object.__setattr__(
            self,
            "standardize_fields",
            tuple(str(col) for col in self.standardize_fields),
        )
        object.__setattr__(
            self,
            "environment_col",
            str(self.environment_col) if self.environment_col is not None else None,
        )
        object.__setattr__(
            self,
            "weights_col",
            str(self.weights_col) if self.weights_col is not None else None,
        )
        object.__setattr__(
            self,
            "blocks",
            {str(name): tuple(str(col) for col in cols) for name, cols in self.blocks.items()},
        )
        object.__setattr__(
            self,
            "nested_blocks",
            {
                str(parent): {
                    str(child): tuple(str(col) for col in cols)
                    for child, cols in children.items()
                }
                for parent, children in self.nested_blocks.items()
            },
        )


def standardize(
    frame: pd.DataFrame,
    fields: Sequence[str],
    *,
    environment: str | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Standardize predictors using one row per environment (or all rows if ungrouped)."""

    fields = tuple(str(field) for field in fields)
    _numeric(frame, fields)
    if environment is not None:
        _require_columns(frame, [environment])
        if frame.groupby(environment, dropna=False)[list(fields)].nunique().ne(1).any().any():
            raise ValueError("predictors vary within one environment identity")
        reference = frame.drop_duplicates(environment)
    else:
        reference = frame

    result = frame.copy()
    scaling: dict[str, dict[str, float]] = {}
    for field_name in fields:
        mean = float(reference[field_name].mean())
        sd = float(reference[field_name].std(ddof=0))
        if sd <= 0.0 or not np.isfinite(sd):
            raise ValueError(f"cannot standardize constant environment predictor: {field_name}")
        result[f"z_{field_name}"] = (result[field_name].astype(float) - mean) / sd
        scaling[field_name] = {"mean": mean, "population_sd": sd}
    return result, scaling


def prepare_frame(
    frame: pd.DataFrame,
    spec: RelationSpec,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]], tuple[str, ...]]:
    """Validate inputs, standardize requested fields, and build interaction terms."""

    prepared = frame.copy()
    scaling: dict[str, dict[str, float]] = {}
    if spec.standardize_fields:
        prepared, scaling = standardize(
            prepared,
            spec.standardize_fields,
            environment=spec.environment_col,
        )

    interaction_map = normalize_interactions(spec.interactions)
    for out_col, (left, right) in interaction_map.items():
        _numeric(prepared, [left, right])
        if out_col in prepared.columns:
            existing = pd.to_numeric(prepared[out_col], errors="coerce").to_numpy(float)
            computed = prepared[left].to_numpy(float) * prepared[right].to_numpy(float)
            if not np.allclose(existing, computed, atol=1e-12, rtol=1e-12):
                raise ValueError(f"interaction column {out_col!r} already exists with different values")
        else:
            prepared[out_col] = prepared[left].to_numpy(float) * prepared[right].to_numpy(float)

    ordered_predictors: list[str] = list(spec.predictors)
    for out_col in interaction_map:
        if out_col not in ordered_predictors:
            ordered_predictors.append(out_col)

    return prepared, scaling, tuple(ordered_predictors)


__all__ = [
    "RelationSpec",
    "normalize_interactions",
    "prepare_frame",
    "standardize",
]

"""Domain-agnostic column role definitions and schema validation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class DataRoleSchema:
    """Explicitly describes the structural role of each DataFrame column."""

    feature_columns: tuple[str, ...]
    target_columns: tuple[str, ...]
    composition_columns: tuple[str, ...] = ()
    text_columns: tuple[str, ...] = ()
    numeric_columns: tuple[str, ...] = ()

    @classmethod
    def create(
        cls,
        df: pd.DataFrame,
        target_columns: Sequence[str] | str,
        composition_columns: Sequence[str] | None = None,
        text_columns: Sequence[str] | None = None,
        feature_columns: Sequence[str] | None = None,
    ) -> DataRoleSchema:
        targets = (
            (str(target_columns),)
            if isinstance(target_columns, str)
            else tuple(str(c) for c in target_columns)
        )

        if feature_columns is not None:
            features = tuple(str(c) for c in feature_columns)
        else:
            features = tuple(str(c) for c in df.columns if c not in targets)

        compositions = (
            tuple(str(c) for c in composition_columns) if composition_columns is not None else ()
        )
        texts = tuple(str(c) for c in text_columns) if text_columns is not None else ()

        for col in compositions:
            if col not in features:
                raise ValueError(f"Declared composition column '{col}' is not among feature columns")
        for col in texts:
            if col not in features:
                raise ValueError(f"Declared text column '{col}' is not among feature columns")

        numeric_cols = tuple(
            col for col in features if col not in compositions and col not in texts
        )
        return cls(
            feature_columns=features,
            target_columns=targets,
            composition_columns=compositions,
            text_columns=texts,
            numeric_columns=numeric_cols,
        )

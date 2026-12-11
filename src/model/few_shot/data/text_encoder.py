"""Domain-agnostic row serialization to clean natural language text."""

from __future__ import annotations

import numbers

import pandas as pd

from .schema import DataRoleSchema


class TextEncoder:
    """Encodes tabular sample records into clean, natural-language structured blocks."""

    @staticmethod
    def _format_value(value: object) -> str:
        if isinstance(value, numbers.Real):
            val_float = float(value)
            if val_float.is_integer():
                return str(int(val_float))
            return f"{val_float:.4g}"
        return str(value)

    def encode_row(
        self,
        row: pd.Series,
        schema: DataRoleSchema,
        *,
        include_targets: bool = False,
    ) -> str:
        sections: list[str] = []

        if schema.composition_columns:
            comp_parts: list[str] = []
            for col in schema.composition_columns:
                val = row.get(col)
                if val is not None and isinstance(val, (int, float)) and val > 0:
                    comp_parts.append(f"{col}: {self._format_value(val)}")
            if comp_parts:
                sections.append(f"Composition: {', '.join(comp_parts)}")

        if schema.text_columns:
            desc_parts: list[str] = []
            for col in schema.text_columns:
                val = row.get(col)
                if val is not None and str(val).strip():
                    desc_parts.append(f"{col}: {str(val).strip()}")
            if desc_parts:
                sections.append(f"Description: {'; '.join(desc_parts)}")

        if schema.numeric_columns:
            feat_parts: list[str] = []
            for col in schema.numeric_columns:
                val = row.get(col)
                if val is not None and not pd.isna(val):
                    feat_parts.append(f"{col}: {self._format_value(val)}")
            if feat_parts:
                sections.append(f"Features: {', '.join(feat_parts)}")

        if include_targets:
            target_parts: list[str] = []
            for col in schema.target_columns:
                val = row.get(col)
                if val is not None and not pd.isna(val):
                    target_parts.append(f"{col}: {self._format_value(val)}")
            if target_parts:
                sections.append(f"Properties: {', '.join(target_parts)}")

        return "\n".join(sections) if sections else "Features: None"

    def encode_dataframe(
        self,
        df: pd.DataFrame,
        schema: DataRoleSchema,
        *,
        include_targets: bool = False,
    ) -> list[str]:
        return [
            self.encode_row(row, schema, include_targets=include_targets)
            for _, row in df.iterrows()
        ]

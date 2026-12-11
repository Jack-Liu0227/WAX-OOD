"""Dynamic JSON schema generation for strict structured prediction contracts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def build_prediction_json_schema(target_columns: Sequence[str]) -> dict[str, Any]:
    """Build a standard JSON Schema object for OpenAI response_format."""
    properties: dict[str, Any] = {}
    for col in target_columns:
        properties[col] = {
            "type": "number",
            "description": f"Predicted numerical value for property '{col}'",
        }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "property_prediction_response",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "predictions": {
                        "type": "object",
                        "properties": properties,
                        "required": list(target_columns),
                        "additionalProperties": False,
                    }
                },
                "required": ["predictions"],
                "additionalProperties": False,
            },
        },
    }


def format_schema_placeholder(target_columns: Sequence[str]) -> str:
    """Render schema body placeholder lines for prompt instructions."""
    lines = [f'    "{col}": <number>' for col in target_columns]
    return ",\n".join(lines)

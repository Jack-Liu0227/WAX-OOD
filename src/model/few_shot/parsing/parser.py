"""Robust parsing of structured JSON model predictions with fallback mechanisms."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any


class ResultParser:
    """Extracts target property predictions from structured JSON or fallback text."""

    def __init__(self, target_columns: Sequence[str]) -> None:
        self.target_columns = tuple(str(c) for c in target_columns)

    @staticmethod
    def _clean_number(val: Any) -> float | None:
        if val is None:
            return None
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, dict) and "value" in val:
            return ResultParser._clean_number(val["value"])
        if isinstance(val, str):
            cleaned = re.sub(r"[^\d.eE+-]", "", val.strip())
            try:
                return float(cleaned)
            except ValueError:
                return None
        return None

    def _extract_from_dict(self, data: dict[str, Any]) -> dict[str, float | None]:
        pred_block = data.get("predictions", data)
        if not isinstance(pred_block, dict):
            return {}
        extracted: dict[str, float | None] = {}
        for col in self.target_columns:
            if col in pred_block:
                extracted[col] = self._clean_number(pred_block[col])
        return extracted

    def _extract_json_candidates(self, text: str) -> list[str]:
        candidates: list[str] = []
        # 1. Look for markdown json codeblocks
        codeblocks = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        candidates.extend(cb.strip() for cb in codeblocks if cb.strip())

        # 2. Look for top-level balanced curly braces
        depth = 0
        start_idx = -1
        for i, char in enumerate(text):
            if char == "{":
                if depth == 0:
                    start_idx = i
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0 and start_idx != -1:
                    candidates.append(text[start_idx : i + 1].strip())
                    start_idx = -1

        return candidates

    def _regex_fallback(self, text: str) -> dict[str, float | None]:
        results: dict[str, float | None] = {}
        for col in self.target_columns:
            escaped = re.escape(col)
            pattern = rf'["\']?{escaped}["\']?\s*[:=]\s*["\']?([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)'
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                results[col] = float(match.group(1))
            else:
                results[col] = None
        return results

    def parse(self, response_text: str) -> dict[str, float | None]:
        """Parse raw response text into dictionary of target property numbers."""
        if not response_text or not response_text.strip():
            return {col: None for col in self.target_columns}

        candidates = self._extract_json_candidates(response_text)
        for candidate in candidates:
            try:
                data = json.loads(candidate)
                if isinstance(data, dict):
                    res = self._extract_from_dict(data)
                    if any(v is not None for v in res.values()):
                        return {col: res.get(col) for col in self.target_columns}
            except (json.JSONDecodeError, ValueError):
                continue

        # Fallback to regex extraction
        fallback = self._regex_fallback(response_text)
        return {col: fallback.get(col) for col in self.target_columns}

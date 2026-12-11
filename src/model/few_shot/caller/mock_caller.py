"""Deterministic, network-free mock caller for unit tests and local simulation."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence

from .base import AttemptRecord, BaseCaller, CallResult


class MockCaller(BaseCaller):
    """Predictable mock caller generating valid structured JSON responses."""

    def __init__(self, default_value: float = 42.0) -> None:
        self.default_value = default_value

    def call(
        self,
        prompt: str,
        system_prompt: str | None = None,
        target_columns: Sequence[str] = (),
    ) -> CallResult:
        start_time = time.perf_counter()
        predictions: dict[str, float] = {}

        for col in target_columns:
            # Look for values in reference examples to compute a simple mock average
            escaped = re.escape(col)
            pattern = rf"{escaped}\s*:\s*([+-]?\d+(?:\.\d+)?)"
            matches = re.findall(pattern, prompt)
            if matches:
                vals = [float(m) for m in matches]
                predictions[col] = float(sum(vals) / len(vals))
            else:
                predictions[col] = float(self.default_value)

        payload = {"predictions": predictions}
        content = json.dumps(payload, indent=2)
        elapsed = time.perf_counter() - start_time

        attempt = AttemptRecord(
            attempt_number=1,
            status="success",
            duration_seconds=elapsed,
            response_length=len(content),
        )
        return CallResult(
            content=content,
            attempts=[attempt],
            duration_seconds=elapsed,
        )

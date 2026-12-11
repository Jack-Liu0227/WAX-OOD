"""Audit logger for tracking LLM execution attempts and metadata."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from ..caller.base import AttemptRecord


class AttemptLogger:
    """Appends structured attempt records to persistent JSONL audit files."""

    def __init__(self, log_path: str | Path | None = None) -> None:
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log_attempts(
        self,
        sample_id: str,
        attempts: Sequence[AttemptRecord],
        extra: dict[str, object] | None = None,
    ) -> None:
        if not self.log_path:
            return
        entry = {
            "sample_id": sample_id,
            "attempts": [
                {
                    "attempt_number": a.attempt_number,
                    "status": a.status,
                    "duration_seconds": a.duration_seconds,
                    "error": a.error,
                }
                for a in attempts
            ],
            **(extra or {}),
        }
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

"""Saves raw prompts, model responses, and neighbor trace files atomically."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class ResponseSaver:
    """Atomic persistence for raw inputs, prompts, outputs, and neighbor traces."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        self.base_dir = Path(base_dir) if base_dir else None
        if self.base_dir:
            self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_sample_trace(
        self,
        sample_id: str,
        prompt: str,
        response: str,
        neighbors: list[dict[str, Any]],
    ) -> None:
        if not self.base_dir:
            return
        sample_dir = self.base_dir / "traces" / f"sample_{sample_id}"
        sample_dir.mkdir(parents=True, exist_ok=True)

        (sample_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        (sample_dir / "response.txt").write_text(response, encoding="utf-8")

        meta = {"sample_id": sample_id, "neighbors": neighbors}
        tmp_path = sample_dir / "neighbors.json.tmp"
        dest_path = sample_dir / "neighbors.json"
        tmp_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, dest_path)

"""Domain-agnostic prompt assembly with strict structured JSON constraints."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import PromptConfig
from .schema_builder import format_schema_placeholder

DEFAULT_TEMPLATE_PATH = Path(__file__).parent / "templates" / "structured_prediction.json"


class PromptBuilder:
    """Builds clean, structured prediction prompts without domain hardcoding."""

    def __init__(self, config: PromptConfig | None = None) -> None:
        self.config = config or PromptConfig()
        self.template = self._load_template()

    def _load_template(self) -> dict[str, Any]:
        path = (
            Path(self.config.template_path)
            if self.config.template_path
            else DEFAULT_TEMPLATE_PATH
        )
        if not path.is_file():
            raise FileNotFoundError(f"Prompt template file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def build_system_instruction(self) -> str:
        if self.config.system_prompt:
            return self.config.system_prompt
        return str(
            self.template.get(
                "system_instruction",
                "You are a scientific property prediction assistant. "
                "Predict target properties accurately as a valid JSON object.",
            )
        )

    def build_user_prompt(
        self,
        test_sample: str,
        reference_samples: Sequence[Mapping[str, Any]],
        target_columns: Sequence[str],
        initial_guesses: Mapping[str, float] | None = None,
    ) -> str:
        template_str = self.template.get("user_template", "{test_sample}")

        ref_lines: list[str] = []
        for i, ref in enumerate(reference_samples, start=1):
            text = ref.get("sample_text", "Features: None")
            score = ref.get("similarity", 0.0)
            props = ref.get("properties", {})
            prop_str = ", ".join(
                f"{col}: {props[col]}" for col in target_columns if col in props
            )
            ref_lines.append(
                f"--- Reference Sample {i} (Similarity: {score:.3f}) ---\n"
                f"{text}\n"
                f"Known Targets -> {prop_str}"
            )

        reference_examples = (
            "\n\n".join(ref_lines) if ref_lines else "No reference cases provided."
        )

        prior_section = ""
        if initial_guesses:
            guesses = ", ".join(f"{k}: {v:.4g}" for k, v in initial_guesses.items())
            prior_section = f"Baseline Prior Estimates:\n{guesses}\n\n"

        schema_placeholder = format_schema_placeholder(target_columns)

        prompt = template_str.replace("{reference_examples}", reference_examples)
        prompt = prompt.replace("{prior_section}", prior_section)
        prompt = prompt.replace("{test_sample}", test_sample)
        prompt = prompt.replace("{prediction_schema}", schema_placeholder)
        return prompt

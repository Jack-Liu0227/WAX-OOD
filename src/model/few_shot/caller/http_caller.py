"""Standard-library HTTP caller for OpenAI-compatible LLM endpoints."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence
from urllib import error as urlerror
from urllib import request as urlrequest

from ..config import LLMConfig
from ..prompting.schema_builder import build_prediction_json_schema
from .base import AttemptRecord, BaseCaller, CallResult

LOGGER = logging.getLogger(__name__)
DEFAULT_USER_AGENT = "WAX-FewShot/1.0"


class HTTPCaller(BaseCaller):
    """Robust, standard-library HTTP caller with retry and key rotation."""

    def __init__(self, config: LLMConfig | None = None) -> None:
        self.config = config or LLMConfig()
        self.api_keys = self._resolve_api_keys()
        self._key_index = 0

    def _resolve_api_keys(self) -> list[str]:
        raw = os.getenv(self.config.api_key_env, "")
        keys = [k.strip() for k in raw.split(",") if k.strip()]
        return keys or ["dummy_key"]

    def _next_key(self) -> str:
        if not self.api_keys:
            return ""
        key = self.api_keys[self._key_index % len(self.api_keys)]
        self._key_index += 1
        return key

    def _resolve_endpoint(self) -> str:
        base = self.config.api_base or os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        base = base.rstrip("/")
        if not base.endswith("/chat/completions"):
            return f"{base}/chat/completions"
        return base

    def call(
        self,
        prompt: str,
        system_prompt: str | None = None,
        target_columns: Sequence[str] = (),
    ) -> CallResult:
        endpoint = self._resolve_endpoint()
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
        }
        if target_columns:
            payload["response_format"] = build_prediction_json_schema(target_columns)

        data_bytes = json.dumps(payload).encode("utf-8")
        attempts: list[AttemptRecord] = []
        total_start = time.perf_counter()
        last_error: str | None = None

        for attempt_no in range(1, self.config.max_retries + 1):
            api_key = self._next_key()
            req = urlrequest.Request(
                endpoint,
                data=data_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                    "User-Agent": DEFAULT_USER_AGENT,
                },
                method="POST",
            )
            att_start = time.perf_counter()
            try:
                with urlrequest.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    content = resp_data["choices"][0]["message"]["content"]
                    att_duration = time.perf_counter() - att_start
                    attempts.append(
                        AttemptRecord(
                            attempt_number=attempt_no,
                            status="success",
                            duration_seconds=att_duration,
                            response_length=len(content),
                        )
                    )
                    return CallResult(
                        content=content,
                        attempts=attempts,
                        duration_seconds=time.perf_counter() - total_start,
                    )
            except (urlerror.HTTPError, urlerror.URLError, TimeoutError, OSError) as exc:
                att_duration = time.perf_counter() - att_start
                last_error = f"{type(exc).__name__}: {exc}"
                attempts.append(
                    AttemptRecord(
                        attempt_number=attempt_no,
                        status="failed",
                        duration_seconds=att_duration,
                        error=last_error,
                    )
                )
                LOGGER.warning("LLM call attempt %d failed: %s", attempt_no, last_error)
                if attempt_no < self.config.max_retries:
                    time.sleep(min(2.0 ** (attempt_no - 1), 10.0))

        return CallResult(
            content="",
            attempts=attempts,
            duration_seconds=time.perf_counter() - total_start,
            error=last_error or "Max retries exceeded",
        )

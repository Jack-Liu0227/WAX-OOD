"""Abstract caller interfaces and call result data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AttemptRecord:
    """Record of an individual HTTP or model invocation attempt."""

    attempt_number: int
    status: str
    duration_seconds: float
    error: str | None = None
    response_length: int = 0


@dataclass(frozen=True)
class CallResult:
    """Aggregated output from caller execution."""

    content: str
    attempts: list[AttemptRecord] = field(default_factory=list)
    duration_seconds: float = 0.0
    error: str | None = None


class BaseCaller(ABC):
    """Abstract protocol for model execution backends."""

    @abstractmethod
    def call(
        self,
        prompt: str,
        system_prompt: str | None = None,
        target_columns: Sequence[str] = (),
    ) -> CallResult:
        """Execute model call and return structured CallResult."""

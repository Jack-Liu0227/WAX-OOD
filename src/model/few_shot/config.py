"""Strongly typed configurations for few-shot in-context regression."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SimilarityConfig:
    """Configuration for example retrieval similarity spaces and metrics."""

    space: str = "numeric"
    metric: str = "euclidean"
    top_k: int = 5
    pca_components: int | float | None = None
    embedding_model: str | None = None
    hybrid_weights: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        if self.space not in {"numeric", "sparse", "dense", "reduced", "hybrid"}:
            raise ValueError(f"Unsupported similarity space: {self.space}")
        if self.metric not in {"euclidean", "cosine", "manhattan"}:
            raise ValueError(f"Unsupported distance metric: {self.metric}")


@dataclass(frozen=True)
class LLMConfig:
    """Configuration for LLM API communications and execution."""

    provider: str = "openai_compatible"
    model: str = "gpt-4o-mini"
    api_base: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    timeout_seconds: float = 30.0
    max_retries: int = 3
    concurrency: int = 10
    mock: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError("temperature must be non-negative")
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if self.concurrency <= 0:
            raise ValueError("concurrency must be positive")


@dataclass(frozen=True)
class PriorConfig:
    """Optional baseline numeric model for initial guess guidance."""

    enabled: bool = False
    model_name: str = "ridge"
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PromptConfig:
    """Prompt template and structured prediction options."""

    template_name: str = "structured_prediction"
    template_path: str | None = None
    system_prompt: str | None = None


@dataclass(frozen=True)
class DataRoleConfig:
    """Explicit column roles to avoid dataset-specific hardcoding."""

    composition_columns: tuple[str, ...] = ()
    text_columns: tuple[str, ...] = ()
    feature_columns: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrackingConfig:
    """Execution audit and response persistence options."""

    enabled: bool = False
    output_dir: str | None = None


@dataclass(frozen=True)
class FewShotConfig:
    """Aggregated configuration for FewShotRegressor."""

    similarity: SimilarityConfig = field(default_factory=SimilarityConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    prior: PriorConfig = field(default_factory=PriorConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
    data_roles: DataRoleConfig = field(default_factory=DataRoleConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> FewShotConfig:
        if not data:
            return cls()

        sim_data = dict(data.get("similarity", {}))
        similarity = SimilarityConfig(
            space=str(sim_data.get("space", "numeric")),
            metric=str(sim_data.get("metric", "euclidean")),
            top_k=int(sim_data.get("top_k", 5)),
            pca_components=sim_data.get("pca_components"),
            embedding_model=sim_data.get("embedding_model"),
            hybrid_weights=sim_data.get("hybrid_weights"),
        )

        llm_data = dict(data.get("llm", {}))
        llm = LLMConfig(
            provider=str(llm_data.get("provider", "openai_compatible")),
            model=str(llm_data.get("model", "gpt-4o-mini")),
            api_base=llm_data.get("api_base"),
            api_key_env=str(llm_data.get("api_key_env", "OPENAI_API_KEY")),
            temperature=float(llm_data.get("temperature", 0.0)),
            timeout_seconds=float(llm_data.get("timeout_seconds", 30.0)),
            max_retries=int(llm_data.get("max_retries", 3)),
            concurrency=int(llm_data.get("concurrency", 4)),
            mock=bool(llm_data.get("mock", False)),
        )

        prior_data = dict(data.get("prior", {}))
        prior = PriorConfig(
            enabled=bool(prior_data.get("enabled", False)),
            model_name=str(prior_data.get("model_name", "ridge")),
            parameters=dict(prior_data.get("parameters", {})),
        )

        prompt_data = dict(data.get("prompt", {}))
        prompt = PromptConfig(
            template_name=str(prompt_data.get("template_name", "structured_prediction")),
            template_path=prompt_data.get("template_path"),
            system_prompt=prompt_data.get("system_prompt"),
        )

        role_data = dict(data.get("data_roles", {}))
        data_roles = DataRoleConfig(
            composition_columns=tuple(str(c) for c in role_data.get("composition_columns", ())),
            text_columns=tuple(str(c) for c in role_data.get("text_columns", ())),
            feature_columns=tuple(str(c) for c in role_data.get("feature_columns", ())),
        )

        track_data = dict(data.get("tracking", {}))
        tracking = TrackingConfig(
            enabled=bool(track_data.get("enabled", False)),
            output_dir=track_data.get("output_dir"),
        )

        return cls(
            similarity=similarity,
            llm=llm,
            prior=prior,
            prompt=prompt,
            data_roles=data_roles,
            tracking=tracking,
        )

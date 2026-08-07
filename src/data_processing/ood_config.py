from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class OODSplitConfig:
    """Configuration for one deterministic OOD split operation."""

    strategy: str
    target_col: str
    random_state: int = 42
    processing_cols: Sequence[str] = field(default_factory=tuple)
    test_size: float = 0.2
    outer_test_size: float = 0.2
    extrapolation_side: str = "low_to_high"
    sparse_candidate_pool_size: int = 500
    sparse_cluster_count: int = 5
    sparse_samples_per_cluster: int = 1
    sparse_kde_bandwidth: float | None = None
    sparse_neighbors_per_seed: int = 5
    loco_cluster_count: int = 5
    baseline_num_folds: int = 5
    x_space_backend: str = "native"
    x_space_params: Mapping[str, Any] = field(default_factory=dict)
    enforce_cluster_options: bool = False
    extra_params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.sparse_candidate_pool_size) <= 0:
            raise ValueError("sparse_candidate_pool_size must be positive")
        if int(self.sparse_neighbors_per_seed) <= 0:
            raise ValueError("sparse_neighbors_per_seed must be positive")
        if int(self.sparse_samples_per_cluster) <= 0:
            raise ValueError("sparse_samples_per_cluster must be positive")
        if int(self.baseline_num_folds) <= 0:
            raise ValueError("baseline_num_folds must be positive")
        if int(self.sparse_cluster_count) <= 0 or int(self.loco_cluster_count) <= 0:
            raise ValueError("cluster counts must be positive")
        if self.enforce_cluster_options and int(self.sparse_cluster_count) not in {5, 50}:
            raise ValueError("sparse_cluster_count must be 5 or 50")
        if self.enforce_cluster_options and int(self.loco_cluster_count) not in {5, 50}:
            raise ValueError("loco_cluster_count must be 5 or 50")
        if self.x_space_backend not in {"native", "composition", "ofm", "text_embedding"}:
            raise ValueError(
                "x_space_backend must be native, composition, ofm, or text_embedding"
            )

    def processor_kwargs(self) -> dict[str, Any]:
        params = {
            "test_size": float(self.test_size),
            "outer_test_size": float(self.outer_test_size),
            "extrapolation_side": self.extrapolation_side,
            "sparse_candidate_pool_size": int(self.sparse_candidate_pool_size),
            "sparse_cluster_count": int(self.sparse_cluster_count),
            "sparse_samples_per_cluster": int(self.sparse_samples_per_cluster),
            "sparse_kde_bandwidth": self.sparse_kde_bandwidth,
            "sparse_neighbors_per_seed": int(self.sparse_neighbors_per_seed),
            "loco_cluster_count": int(self.loco_cluster_count),
            "baseline_num_folds": int(self.baseline_num_folds),
            "processing_cols": list(self.processing_cols),
            "x_space_backend": self.x_space_backend,
            "x_space_params": dict(self.x_space_params),
            "enforce_cluster_options": bool(self.enforce_cluster_options),
        }
        params.update(dict(self.extra_params))
        return params

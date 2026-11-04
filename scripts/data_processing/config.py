from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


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
    feature_columns: Sequence[str] = field(default_factory=tuple)
    feature_roles: Mapping[str, str] = field(default_factory=dict)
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
            raise ValueError("x_space_backend must be native, composition, ofm, or text_embedding")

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


PURE_OOD_STRATEGIES = (
    "target_extrapolation",
    "sparse_x_single",
    "sparse_y_single",
    "sparse_x_cluster",
    "sparse_y_cluster",
    "loco",
    "random_cv_baseline",
)
HYBRID_STRATEGIES = (
    "hybrid_extrapolation_sparse_x_single",
    "hybrid_extrapolation_sparse_y_single",
    "hybrid_extrapolation_sparse_x_cluster",
    "hybrid_extrapolation_sparse_y_cluster",
    "hybrid_extrapolation_loco",
    "hybrid_extrapolation_random_cv",
)
METHOD_PARAMS: dict[str, dict[str, Any]] = {
    "target_extrapolation": {
        "split_strategy": "target_extrapolation",
        "test_size": 0.2,
        "extrapolation_side": "low_to_high",
    },
    "sparse_x_single": {
        "split_strategy": "sparse_x_single",
        "test_size": 0.2,
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_samples_per_cluster": 1,
        "sparse_kde_bandwidth": None,
    },
    "sparse_y_single": {
        "split_strategy": "sparse_y_single",
        "test_size": 0.2,
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_samples_per_cluster": 1,
        "sparse_kde_bandwidth": None,
    },
    "sparse_x_cluster": {
        "split_strategy": "sparse_x_cluster",
        "test_size": 0.2,
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_neighbors_per_seed": 5,
    },
    "sparse_y_cluster": {
        "split_strategy": "sparse_y_cluster",
        "test_size": 0.2,
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_neighbors_per_seed": 5,
    },
    "loco": {"split_strategy": "loco", "test_size": 0.2, "loco_cluster_count": 5},
    "random_cv_baseline": {"split_strategy": "random_cv_baseline", "baseline_num_folds": 5},
    "hybrid_extrapolation_sparse_x_single": {
        "split_strategy": "hybrid_extrapolation_sparse_x_single",
        "test_size": 0.2,
        "outer_test_size": 0.2,
        "inner_strategy": "sparse_x_single",
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_samples_per_cluster": 1,
        "sparse_kde_bandwidth": None,
    },
    "hybrid_extrapolation_sparse_y_single": {
        "split_strategy": "hybrid_extrapolation_sparse_y_single",
        "test_size": 0.2,
        "outer_test_size": 0.2,
        "inner_strategy": "sparse_y_single",
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_samples_per_cluster": 1,
        "sparse_kde_bandwidth": None,
    },
    "hybrid_extrapolation_sparse_x_cluster": {
        "split_strategy": "hybrid_extrapolation_sparse_x_cluster",
        "test_size": 0.2,
        "outer_test_size": 0.2,
        "inner_strategy": "sparse_x_cluster",
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_neighbors_per_seed": 5,
    },
    "hybrid_extrapolation_sparse_y_cluster": {
        "split_strategy": "hybrid_extrapolation_sparse_y_cluster",
        "test_size": 0.2,
        "outer_test_size": 0.2,
        "inner_strategy": "sparse_y_cluster",
        "sparse_candidate_pool_size": 500,
        "sparse_cluster_count": 5,
        "sparse_neighbors_per_seed": 5,
    },
    "hybrid_extrapolation_loco": {
        "split_strategy": "hybrid_extrapolation_loco",
        "test_size": 0.2,
        "outer_test_size": 0.2,
        "inner_strategy": "loco",
        "loco_cluster_count": 5,
    },
    "hybrid_extrapolation_random_cv": {
        "split_strategy": "hybrid_extrapolation_random_cv",
        "test_size": 0.2,
        "outer_test_size": 0.2,
        "inner_strategy": "random_cv",
        "baseline_num_folds": 5,
    },
}


def load_dataset_catalog(path: Path) -> dict[str, dict[str, Any]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    datasets = payload.get("datasets") if isinstance(payload, dict) else None
    if not isinstance(datasets, dict) or not datasets:
        raise ValueError(f"dataset catalog contains no datasets: {path}")
    return datasets


def strategies_for_mode(mode: str) -> list[str]:
    if mode in {"pure", "ood"}:
        return list(PURE_OOD_STRATEGIES)
    if mode == "hybrid":
        return list(HYBRID_STRATEGIES)
    if mode == "all":
        return [*PURE_OOD_STRATEGIES, *HYBRID_STRATEGIES]
    raise ValueError(f"unsupported generation mode: {mode}")


def build_split_config(
    strategy: str,
    target_col: str,
    processing_cols: list[str],
    random_state: int,
    dataset_config: dict[str, Any] | None = None,
    representation: str | dict[str, Any] | None = None,
) -> OODSplitConfig:
    dataset_config = dataset_config or {}
    params = dict(METHOD_PARAMS[strategy])
    params.update(dict(dataset_config.get("strategy_overrides", {}).get(strategy, {})))
    sparse_defaults = dataset_config.get("sparse", {})
    loco_defaults = dataset_config.get("loco", {})
    if "sparse_candidate_pool_size" in sparse_defaults:
        params["sparse_candidate_pool_size"] = sparse_defaults["sparse_candidate_pool_size"]
    if "sparse_cluster_count" in sparse_defaults:
        params["sparse_cluster_count"] = sparse_defaults["sparse_cluster_count"]
    if "sparse_neighbors_per_seed" in sparse_defaults:
        params["sparse_neighbors_per_seed"] = sparse_defaults["sparse_neighbors_per_seed"]
    if "loco_cluster_count" in loco_defaults:
        params["loco_cluster_count"] = loco_defaults["loco_cluster_count"]
    representation_config: dict[str, Any] = {}
    if isinstance(representation, str):
        representation_config = {"id": representation}
    elif isinstance(representation, dict):
        representation_config = dict(representation)
    backend = str(
        representation_config.get("backend", dataset_config.get("x_space_backend", "native"))
    )
    representation_params = dict(representation_config.get("params", {}))
    if "representation_cache_dir" in dataset_config:
        representation_params.setdefault("cache_dir", dataset_config["representation_cache_dir"])
    for key in (
        "structure_column",
        "text_column",
        "text_model",
        "pca_components",
        "batch_size",
        "cache_dir",
    ):
        if key in representation_config:
            representation_params[key] = representation_config[key]
    return OODSplitConfig(
        feature_columns=tuple(dataset_config.get("feature_columns", ())),
        feature_roles=dataset_config.get("feature_roles", {}),
        strategy=strategy,
        target_col=target_col,
        random_state=random_state,
        processing_cols=processing_cols,
        test_size=float(params.get("test_size", 0.2)),
        outer_test_size=float(params.get("outer_test_size", 0.2)),
        extrapolation_side=str(params.get("extrapolation_side", "low_to_high")),
        sparse_candidate_pool_size=int(params.get("sparse_candidate_pool_size", 500)),
        sparse_cluster_count=int(params.get("sparse_cluster_count", 5)),
        sparse_samples_per_cluster=int(params.get("sparse_samples_per_cluster", 1)),
        sparse_kde_bandwidth=params.get("sparse_kde_bandwidth"),
        sparse_neighbors_per_seed=int(params.get("sparse_neighbors_per_seed", 5)),
        loco_cluster_count=int(params.get("loco_cluster_count", 5)),
        baseline_num_folds=int(params.get("baseline_num_folds", 5)),
        x_space_backend=backend,
        x_space_params=representation_params,
        enforce_cluster_options=bool(dataset_config.get("enforce_cluster_options", False)),
    )

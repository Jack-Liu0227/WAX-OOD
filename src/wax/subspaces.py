"""U-WaX feature-group and learned subspace explanations."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from .result import WaxResult


@dataclass(frozen=True)
class UWaXResult:
    """Labeled relevance decomposition across orthogonal transport subspaces."""

    subspace_relevance: pd.Series
    feature_relevance: pd.DataFrame
    pair_relevance: dict[str, np.ndarray]
    components: dict[str, np.ndarray]
    source_projection: dict[str, np.ndarray]
    target_projection: dict[str, np.ndarray]
    orthogonality_error: float
    metadata: dict[str, Any]

    def to_frame(self, kind: str = "subspaces") -> pd.DataFrame:
        if kind == "subspaces":
            return self.subspace_relevance.to_frame("relevance")
        if kind == "features":
            return self.feature_relevance.copy()
        raise ValueError("kind must be subspaces or features")

    def plot_subspace_relevance(self, **kwargs: Any):
        from .plotting import plot_subspace_relevance

        return plot_subspace_relevance(self, **kwargs)

    def plot_projection(self, subspace: str, **kwargs: Any):
        from .plotting import plot_subspace_projection

        return plot_subspace_projection(self, subspace, **kwargs)


def _require_w2(result: WaxResult) -> None:
    if not result._uwax_config.enabled:
        raise ValueError("U-WaX is disabled in this pipeline configuration")
    if not np.isclose(result._ot_config.p, 2.0) or not np.isclose(result._ot_config.q, 2.0):
        raise ValueError("U-WaX is defined only for p=q=2")


def _validate_groups(
    feature_groups: Mapping[str, Sequence[str]], feature_names: tuple[str, ...]
) -> list[tuple[str, list[int]]]:
    if not feature_groups:
        raise ValueError("feature_groups must not be empty")
    positions = {name: index for index, name in enumerate(feature_names)}
    seen: set[str] = set()
    output: list[tuple[str, list[int]]] = []
    for group_name, names in feature_groups.items():
        if not group_name:
            raise ValueError("feature group names must not be empty")
        if not names:
            raise ValueError(f"feature group {group_name!r} must not be empty")
        unknown = [name for name in names if name not in positions]
        if unknown:
            raise KeyError(f"feature group {group_name!r} contains unknown features: {unknown}")
        duplicates = [name for name in names if list(names).count(name) > 1]
        if duplicates:
            raise ValueError(f"feature group {group_name!r} contains duplicate features")
        overlap = sorted(seen.intersection(names))
        if overlap:
            raise ValueError(f"feature groups overlap on features: {overlap}")
        seen.update(names)
        output.append((group_name, [positions[name] for name in names]))
    return output


def _coordinate_components(
    feature_groups: Mapping[str, Sequence[str]], feature_names: tuple[str, ...]
) -> dict[str, np.ndarray]:
    grouped = _validate_groups(feature_groups, feature_names)
    d = len(feature_names)
    components: dict[str, np.ndarray] = {}
    used: list[int] = []
    for name, indices in grouped:
        basis = np.eye(d, dtype=float)[:, indices]
        components[name] = basis
        used.extend(indices)
    residual = [index for index in range(d) if index not in used]
    if residual:
        components["residual"] = np.eye(d, dtype=float)[:, residual]
    return components


def _energy_and_pair(
    source: np.ndarray,
    target: np.ndarray,
    coupling: np.ndarray,
    component: np.ndarray,
) -> tuple[float, np.ndarray]:
    source_projection = source @ component
    target_projection = target @ component
    distances = np.linalg.norm(source_projection[:, None, :] - target_projection[None, :, :], axis=2)
    squared = distances**2
    return float(np.sum(coupling * squared)), squared


def _feature_contributions(
    source: np.ndarray,
    target: np.ndarray,
    coupling: np.ndarray,
    component: np.ndarray,
    pair_relevance: np.ndarray,
) -> np.ndarray:
    source_projection = source @ component @ component.T
    target_projection = target @ component @ component.T
    squared = np.zeros_like(pair_relevance)
    for index in range(source.shape[1]):
        delta = source[:, index, None] - target[None, :, index]
        projected_delta = source_projection[:, index, None] - target_projection[None, :, index]
        squared += delta * projected_delta
    feature = np.zeros(source.shape[1], dtype=float)
    denominator = squared
    for index in range(source.shape[1]):
        delta = source[:, index, None] - target[None, :, index]
        projected_delta = source_projection[:, index, None] - target_projection[None, :, index]
        numerator = delta * projected_delta
        ratio = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=np.abs(denominator) > 1e-15)
        feature[index] = float(np.sum(pair_relevance * ratio))
    return feature


def _assemble_result(
    result: WaxResult,
    components: dict[str, np.ndarray],
    *,
    method: str,
    metadata: dict[str, Any] | None = None,
) -> UWaXResult:
    total_energy = float(result.distance**2)
    names = list(components)
    pair_relevance: dict[str, np.ndarray] = {}
    feature_columns: dict[str, np.ndarray] = {}
    subspace_values: dict[str, float] = {}
    source_projection: dict[str, np.ndarray] = {}
    target_projection: dict[str, np.ndarray] = {}
    if total_energy <= 0:
        total_energy = 0.0
    for name, component in components.items():
        energy, squared = _energy_and_pair(
            result._source_scaled,
            result._target_scaled,
            result.coupling,
            component,
        )
        relevance = 0.0 if total_energy == 0.0 else energy / total_energy * result.distance
        pair = np.zeros_like(result.coupling)
        if energy > 0:
            pair = result.coupling * squared / energy * relevance
        pair_relevance[name] = pair
        feature_columns[name] = _feature_contributions(
            result._source_scaled,
            result._target_scaled,
            result.coupling,
            component,
            pair,
        )
        subspace_values[name] = relevance
        source_projection[name] = result._source_scaled @ component
        target_projection[name] = result._target_scaled @ component

    if names:
        stacked = np.concatenate([components[name] for name in names], axis=1)
        orthogonality_error = float(np.max(np.abs(stacked.T @ stacked - np.eye(stacked.shape[1]))))
    else:
        orthogonality_error = 0.0
    return UWaXResult(
        subspace_relevance=pd.Series(subspace_values, name="relevance"),
        feature_relevance=pd.DataFrame(feature_columns, index=result._feature_names),
        pair_relevance=pair_relevance,
        components=components,
        source_projection=source_projection,
        target_projection=target_projection,
        orthogonality_error=orthogonality_error,
        metadata={"method": method, **(metadata or {})},
    )


def analyze_feature_groups(result: WaxResult, feature_groups: Mapping[str, Sequence[str]]) -> UWaXResult:
    """Analyze user-provided disjoint coordinate feature groups."""

    _require_w2(result)
    components = _coordinate_components(feature_groups, result._feature_names)
    return _assemble_result(result, components, method="feature_groups")


def _subspace_dims(n_subspaces: int, subspace_dim: int | Sequence[int], d: int) -> list[int]:
    if n_subspaces <= 0:
        raise ValueError("n_subspaces must be positive")
    if isinstance(subspace_dim, int):
        dims = [subspace_dim] * n_subspaces
    else:
        dims = [int(value) for value in subspace_dim]
        if len(dims) != n_subspaces:
            raise ValueError("subspace_dim sequence length must equal n_subspaces")
    if any(value <= 0 for value in dims) or sum(dims) > d:
        raise ValueError("subspace dimensions must be positive and fit within feature dimension")
    return dims


def _closed_form_components(result: WaxResult, dims: list[int]) -> dict[str, np.ndarray]:
    source = result._source_scaled
    target = result._target_scaled
    gamma = result.coupling
    source_term = source.T @ (result.source_weights[:, None] * source)
    target_term = target.T @ (result.target_weights[:, None] * target)
    cross = source.T @ gamma @ target
    covariance = source_term + target_term - cross - cross.T
    eigenvalues, eigenvectors = np.linalg.eigh((covariance + covariance.T) / 2.0)
    order = np.argsort(eigenvalues)[::-1]
    basis = eigenvectors[:, order[: sum(dims)]]
    components: dict[str, np.ndarray] = {}
    start = 0
    for index, dim in enumerate(dims, start=1):
        components[f"S{index}"] = basis[:, start : start + dim]
        start += dim
    residual = np.linalg.qr(basis, mode="complete")[0][:, sum(dims) :]
    if residual.shape[1]:
        components["residual"] = residual
    return components


def _projected_components(result: WaxResult, dims: list[int], config, r: float) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    device = result.metadata.get("attribution", {}).get("device", "cpu")
    source = torch.as_tensor(result._source_scaled, dtype=torch.float64, device=device)
    target = torch.as_tensor(result._target_scaled, dtype=torch.float64, device=device)
    gamma = torch.as_tensor(result.coupling, dtype=torch.float64, device=device)
    d = source.shape[1]
    total_dim = sum(dims)
    best_value = -np.inf
    best_basis = None
    best_history: list[float] = []
    restart_values: list[float] = []
    seed = config.random_state
    for restart in range(config.restarts):
        if seed is not None:
            torch.manual_seed(int(seed) + restart)
        initial, _ = torch.linalg.qr(
            torch.randn(d, total_dim, dtype=torch.float64, device=device), mode="reduced"
        )
        parameter = torch.nn.Parameter(initial)
        optimizer = torch.optim.Adam([parameter], lr=config.learning_rate)
        history: list[float] = []
        best_restart = -np.inf
        best_restart_basis = parameter.detach().cpu().numpy().copy()
        stable = 0
        for _ in range(config.max_iter):
            optimizer.zero_grad()
            objective = torch.zeros((), dtype=torch.float64)
            start = 0
            for dim in dims:
                block = parameter[:, start : start + dim]
                distances = torch.cdist(source @ block, target @ block, p=2.0)
                objective = objective + (gamma * distances.pow(r)).sum().pow(1.0 / r)
                start += dim
            value = float(objective.detach().cpu())
            history.append(value)
            threshold = config.tol * max(1.0, abs(best_restart)) if np.isfinite(best_restart) else 0.0
            if not np.isfinite(best_restart) or value > best_restart + threshold:
                best_restart = value
                best_restart_basis = parameter.detach().cpu().numpy().copy()
                stable = 0
            else:
                stable += 1
            (-objective).backward()
            optimizer.step()
            with torch.no_grad():
                q, _ = torch.linalg.qr(parameter, mode="reduced")
                parameter.copy_(q)
            if stable >= config.patience:
                break
        restart_values.append(best_restart)
        if best_restart > best_value:
            best_value = best_restart
            best_basis = best_restart_basis
            best_history = history
    assert best_basis is not None
    components: dict[str, np.ndarray] = {}
    start = 0
    for index, dim in enumerate(dims, start=1):
        components[f"S{index}"] = best_basis[:, start : start + dim]
        start += dim
    residual = np.linalg.qr(best_basis, mode="complete")[0][:, total_dim:]
    if residual.shape[1]:
        components["residual"] = residual
    return components, {
        "best_objective": best_value,
        "restart_objectives": restart_values,
        "history": best_history,
        "subspace_dims": dims,
        "device": str(device),
    }


def _sort_learned_components(
    result: WaxResult,
    components: dict[str, np.ndarray],
    n_subspaces: int,
) -> dict[str, np.ndarray]:
    learned = [components[f"S{index}"] for index in range(1, n_subspaces + 1)]
    ranked = sorted(
        learned,
        key=lambda component: _energy_and_pair(
            result._source_scaled,
            result._target_scaled,
            result.coupling,
            component,
        )[0],
        reverse=True,
    )
    output = {f"S{index}": component for index, component in enumerate(ranked, start=1)}
    if "residual" in components:
        output["residual"] = components["residual"]
    return output


def learn_subspaces(
    result: WaxResult,
    *,
    n_subspaces: int,
    subspace_dim: int | Sequence[int] = 1,
    r: float | None = None,
) -> UWaXResult:
    """Learn transport-relevant orthogonal subspaces with closed-form or Adam updates."""

    _require_w2(result)
    config = result._uwax_config
    r_value = float(config.r if r is None else r)
    if r_value < 2.0:
        raise ValueError("U-WaX r must be >= 2")
    dims = _subspace_dims(n_subspaces, subspace_dim, len(result._feature_names))
    if r_value == 2.0 and n_subspaces == 1:
        components = _closed_form_components(result, dims)
        return _assemble_result(
            result,
            components,
            method="closed_form",
            metadata={"r": r_value, "subspace_dims": dims},
        )
    components, metadata = _projected_components(result, dims, config, r_value)
    components = _sort_learned_components(result, components, n_subspaces)
    return _assemble_result(
        result,
        components,
        method="projected_adam",
        metadata={"r": r_value, **metadata},
    )

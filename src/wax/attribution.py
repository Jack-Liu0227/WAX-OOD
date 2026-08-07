"""WaX relevance propagation for a fixed optimal-transport coupling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .config import AttributionConfig
from .ot import validate_coupling


class DenseMemoryError(MemoryError):
    """Raised before allocating a dense pairwise result that exceeds the budget."""


@dataclass(frozen=True)
class AttributionResult:
    """All dense WaX relevance arrays for one source/target comparison."""

    distance: float
    pair_relevance: np.ndarray
    source_relevance: np.ndarray
    target_relevance: np.ndarray
    feature_relevance: np.ndarray
    identical_distributions: bool
    metadata: dict[str, Any]


def estimate_dense_bytes(
    n_source: int,
    n_target: int,
    n_features: int,
    *,
    mode: str = "gradient",
) -> int:
    """Conservative estimate of the dense coupling/attribution working set."""

    pair_entries = n_source * n_target
    vector_entries = (n_source + n_target) * n_features
    if mode == "transport_only":
        pair_copies = 3
        block_workspace = 0
    else:
        pair_copies = 4 if mode == "coupling_conditioned" else 6
        block_workspace = min(64 << 20, max(1 << 20, pair_entries * 8))
    return int(
        (pair_copies * pair_entries + 2 * vector_entries)
        * np.dtype(np.float64).itemsize
        + block_workspace
    )


def compute_attribution(
    source: np.ndarray,
    target: np.ndarray,
    coupling: np.ndarray,
    *,
    p: float,
    q: float,
    config: AttributionConfig | None = None,
    device: str | torch.device = "cpu",
) -> AttributionResult:
    """Compute WaX sample-pair and feature relevance with autograd propagation."""

    config = config or AttributionConfig()
    source_array = np.asarray(source, dtype=float)
    target_array = np.asarray(target, dtype=float)
    if source_array.ndim != 2 or target_array.ndim != 2:
        raise ValueError("source and target must be two-dimensional arrays")
    if source_array.shape[1] != target_array.shape[1]:
        raise ValueError("source and target must have the same number of features")
    gamma, _, _ = validate_coupling(coupling)
    if gamma.shape != (len(source_array), len(target_array)):
        raise ValueError("coupling shape does not match source and target")
    estimated = estimate_dense_bytes(
        *source_array.shape[:1],
        target_array.shape[0],
        source_array.shape[1],
        mode=config.mode,
    )
    if estimated > config.max_dense_bytes:
        raise DenseMemoryError(
            f"dense WaX working set is estimated at {estimated / 2**30:.2f} GiB, "
            f"above max_dense_bytes={config.max_dense_bytes / 2**30:.2f} GiB; "
            "reduce the sample count, raise max_dense_bytes, or use a future sparse workflow"
        )

    if config.mode == "coupling_conditioned":
        if not np.isclose(float(p), 1.0) or not np.isclose(float(q), 2.0):
            raise ValueError(
                "coupling_conditioned attribution currently requires p=1 and q=2"
            )
        return _compute_coupling_conditioned_attribution(source_array, target_array, gamma, config)

    alpha = float(config.alpha if config.alpha is not None else p)
    beta = float(config.beta if config.beta is not None else min(p + 2.0, q))
    x = torch.as_tensor(source_array, dtype=torch.float64, device=device).clone().detach().requires_grad_(True)
    y = torch.as_tensor(target_array, dtype=torch.float64, device=device).clone().detach().requires_grad_(True)
    gamma_tensor = torch.as_tensor(gamma, dtype=torch.float64, device=device)

    zq = torch.cdist(x, y, p=float(q))
    weighted_q = gamma_tensor * zq.pow(float(p))
    transport_cost = weighted_q.sum()
    if float(transport_cost.detach().cpu()) <= 0.0:
        zeros_pair = np.zeros_like(gamma)
        zeros_feature = np.zeros(source_array.shape[1], dtype=float)
        return AttributionResult(
            distance=0.0,
            pair_relevance=zeros_pair,
            source_relevance=zeros_pair.sum(axis=1),
            target_relevance=zeros_pair.sum(axis=0),
            feature_relevance=zeros_feature,
            identical_distributions=True,
            metadata={"alpha": alpha, "beta": beta, "device": str(device)},
        )

    distance = float(transport_cost.detach().cpu()) ** (1.0 / float(p))
    pair_denominator = (gamma_tensor * zq.pow(alpha)).sum()
    pair_relevance_tensor = gamma_tensor * zq.pow(alpha) / pair_denominator * distance

    zbeta = torch.cdist(x, y, p=beta)
    stable_ratio = (zq / torch.clamp(zbeta, min=torch.finfo(torch.float64).eps)).detach()
    z = zbeta * stable_ratio
    w_alpha = (gamma_tensor * z.pow(alpha)).sum().pow(1.0 / alpha)
    w = w_alpha * (transport_cost.pow(1.0 / p) / w_alpha).detach()
    w.backward()
    if x.grad is None or y.grad is None:
        raise RuntimeError("WaX autograd did not produce input gradients")
    feature_tensor = (x * x.grad).sum(dim=0) + (y * y.grad).sum(dim=0)

    pair_relevance = pair_relevance_tensor.detach().cpu().numpy()
    feature_relevance = feature_tensor.detach().cpu().numpy()
    feature_relevance[np.abs(feature_relevance) < 1e-12] = 0.0
    return AttributionResult(
        distance=distance,
        pair_relevance=pair_relevance,
        source_relevance=pair_relevance.sum(axis=1),
        target_relevance=pair_relevance.sum(axis=0),
        feature_relevance=feature_relevance,
        identical_distributions=False,
        metadata={"alpha": alpha, "beta": beta, "device": str(device)},
    )


def _compute_coupling_conditioned_attribution(
    source: np.ndarray,
    target: np.ndarray,
    coupling: np.ndarray,
    config: AttributionConfig,
) -> AttributionResult:
    """Conservative feature/sample attribution for Euclidean p=1 transport.

    Each transport pair contributes ``pi_ij * d_ij`` and that contribution is
    allocated across features by the pairwise squared-difference share.  This
    guarantees that feature and sample contributions sum to the reported
    Wasserstein distance (up to floating-point error).
    """

    pair_contribution = np.empty_like(coupling)
    feature_contribution = np.zeros(source.shape[1], dtype=float)
    # Keep the only three-dimensional working array bounded.  A full
    # n_train x n_test x n_features tensor is prohibitive for OFM datasets.
    bytes_per_source_row = max(
        1,
        target.shape[0] * (source.shape[1] + 4) * np.dtype(np.float64).itemsize,
    )
    block_budget = max(1 << 20, min(int(config.max_dense_bytes) // 4, 64 << 20))
    block_rows = max(1, min(source.shape[0], block_budget // bytes_per_source_row))
    for start in range(0, source.shape[0], block_rows):
        stop = min(start + block_rows, source.shape[0])
        squared = source[start:stop, None, :] - target[None, :, :]
        np.square(squared, out=squared)
        squared_total = squared.sum(axis=2)
        distances = np.sqrt(squared_total)
        pair_block = coupling[start:stop] * distances
        pair_contribution[start:stop] = pair_block
        weights = np.zeros_like(pair_block)
        np.divide(pair_block, squared_total, out=weights, where=squared_total > 0.0)
        feature_contribution += np.einsum(
            "ij,ijk->k", weights, squared, optimize=True
        )

    distance = float(pair_contribution.sum())
    if distance <= 0.0:
        zeros_pair = np.zeros_like(coupling)
        return AttributionResult(
            distance=0.0,
            pair_relevance=zeros_pair,
            source_relevance=zeros_pair.sum(axis=1),
            target_relevance=zeros_pair.sum(axis=0),
            feature_relevance=np.zeros(source.shape[1], dtype=float),
            identical_distributions=True,
            metadata={"mode": config.mode, "p": 1.0, "q": 2.0},
        )

    return AttributionResult(
        distance=distance,
        pair_relevance=pair_contribution,
        source_relevance=pair_contribution.sum(axis=1),
        target_relevance=pair_contribution.sum(axis=0),
        feature_relevance=feature_contribution,
        identical_distributions=False,
        metadata={
            "mode": config.mode,
            "p": 1.0,
            "q": 2.0,
            "source_block_rows": int(block_rows),
            "conservation_error": float(feature_contribution.sum() - distance),
        },
    )

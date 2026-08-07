"""Optimal transport solvers and coupling validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import warnings

import numpy as np
import ot as pot
import torch

from .config import OTConfig


class TransportConvergenceError(RuntimeError):
    """Raised when an iterative transport solver does not converge."""


@dataclass(frozen=True)
class TransportResult:
    """Dense optimal-transport result in interoperable NumPy form."""

    distance: float
    coupling: np.ndarray
    cost_matrix: np.ndarray
    metadata: dict[str, Any]


def pairwise_cost(
    source: np.ndarray,
    target: np.ndarray,
    *,
    p: float,
    q: float,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return the primal cost matrix ``||x-y||_q**p`` in float64."""

    source_tensor = torch.as_tensor(source, dtype=torch.float64, device=device)
    target_tensor = torch.as_tensor(target, dtype=torch.float64, device=device)
    return torch.cdist(source_tensor, target_tensor, p=q).pow(p)


def validate_coupling(
    coupling: np.ndarray,
    source_weights: np.ndarray | None = None,
    target_weights: np.ndarray | None = None,
    *,
    atol: float = 1e-7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate a coupling and return it with normalized/derived marginals."""

    gamma = np.asarray(coupling, dtype=float)
    if gamma.ndim != 2 or gamma.size == 0:
        raise ValueError("coupling must be a non-empty two-dimensional matrix")
    if not np.isfinite(gamma).all() or np.any(gamma < -atol):
        raise ValueError("coupling must be finite and non-negative")
    gamma = np.maximum(gamma, 0.0)
    total = float(gamma.sum())
    if not np.isclose(total, 1.0, atol=atol, rtol=atol):
        raise ValueError(f"coupling total mass must equal 1; got {total}")
    row_marginal = gamma.sum(axis=1)
    column_marginal = gamma.sum(axis=0)
    if source_weights is not None and not np.allclose(row_marginal, source_weights, atol=atol, rtol=atol):
        raise ValueError("coupling row marginals do not match source weights")
    if target_weights is not None and not np.allclose(column_marginal, target_weights, atol=atol, rtol=atol):
        raise ValueError("coupling column marginals do not match target weights")
    return gamma, row_marginal, column_marginal


def solve_transport(
    source: np.ndarray,
    target: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    config: OTConfig,
    *,
    device: str | torch.device = "cpu",
) -> TransportResult:
    """Solve exact or entropic optimal transport for two empirical distributions."""

    cost_tensor = pairwise_cost(source, target, p=config.p, q=config.q, device=device)
    if config.solver == "exact":
        cost = cost_tensor.detach().cpu().numpy()
        with warnings.catch_warnings(record=True) as solver_warnings:
            warnings.simplefilter("always")
            coupling, log = pot.emd(
                np.asarray(source_weights, dtype=float),
                np.asarray(target_weights, dtype=float),
                cost,
                numItermax=config.max_iter,
                log=True,
            )
        convergence_warning = next(
            (
                warning
                for warning in solver_warnings
                if "numitermax" in str(warning.message).lower()
                or "before optimality" in str(warning.message).lower()
            ),
            None,
        )
        if convergence_warning is not None:
            raise TransportConvergenceError(str(convergence_warning.message))
        metadata = {"solver": "exact", "device": "cpu", "solver_log": log}
    else:
        a = torch.as_tensor(source_weights, dtype=torch.float64, device=cost_tensor.device)
        b = torch.as_tensor(target_weights, dtype=torch.float64, device=cost_tensor.device)
        with warnings.catch_warnings(record=True) as solver_warnings:
            warnings.simplefilter("always")
            coupling_tensor, log = pot.sinkhorn(
                a,
                b,
                cost_tensor,
                reg=float(config.reg),
                method="sinkhorn_epsilon_scaling",
                numItermax=config.max_iter,
                stopThr=config.tol,
                warn=False,
                log=True,
            )
        convergence_warning = next(
            (
                warning
                for warning in solver_warnings
                if "did not converge" in str(warning.message).lower()
            ),
            None,
        )
        if convergence_warning is not None:
            raise TransportConvergenceError(str(convergence_warning.message))
        coupling = coupling_tensor.detach().cpu().numpy()
        cost = cost_tensor.detach().cpu().numpy()
        errors = log.get("err", [])
        if errors:
            last_error = errors[-1]
            if isinstance(last_error, torch.Tensor):
                last_error = last_error.detach().cpu().item()
            final_error = float(last_error)
        else:
            final_error = 0.0
        marginal_error = max(
            float(np.max(np.abs(coupling.sum(axis=1) - source_weights))),
            float(np.max(np.abs(coupling.sum(axis=0) - target_weights))),
        )
        if not np.isfinite(coupling).all() or marginal_error > max(config.tol * 10.0, 1e-7):
            raise TransportConvergenceError(
                f"Sinkhorn did not converge: final marginal error={marginal_error:.3e}"
            )
        metadata = {
            "solver": "sinkhorn",
            "device": str(cost_tensor.device),
            "reg": config.reg,
            "iterations": int(log.get("niter", len(errors))),
            "final_error": final_error,
            "marginal_error": marginal_error,
        }

    coupling, _, _ = validate_coupling(coupling, source_weights, target_weights, atol=max(config.tol * 10, 1e-7))
    transport_cost = float(np.sum(coupling * cost))
    distance = transport_cost ** (1.0 / config.p)
    return TransportResult(
        distance=distance,
        coupling=coupling,
        cost_matrix=cost,
        metadata=metadata,
    )

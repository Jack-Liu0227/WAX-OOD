"""Optimal transport solvers and coupling validation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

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
    return solve_cost_transport(
        cost_tensor.detach().cpu().numpy(),
        source_weights,
        target_weights,
        config,
        device=device,
    )


def solve_cost_transport(
    cost_matrix: np.ndarray,
    source_weights: np.ndarray,
    target_weights: np.ndarray,
    config: OTConfig,
    *,
    device: str | torch.device = 'cpu',
) -> TransportResult:
    '''Solve transport from a precomputed cost matrix.'''

    cost = np.asarray(cost_matrix, dtype=float)
    source_mass = np.asarray(source_weights, dtype=float)
    target_mass = np.asarray(target_weights, dtype=float)
    if cost.ndim != 2 or cost.size == 0:
        raise ValueError('cost_matrix must be a non-empty two-dimensional matrix')
    if not np.isfinite(cost).all() or np.any(cost < 0):
        raise ValueError('cost_matrix must be finite and non-negative')
    if source_mass.ndim != 1 or source_mass.shape[0] != cost.shape[0]:
        raise ValueError('source_weights length must match cost_matrix rows')
    if target_mass.ndim != 1 or target_mass.shape[0] != cost.shape[1]:
        raise ValueError('target_weights length must match cost_matrix columns')
    if not np.isclose(source_mass.sum(), 1.0) or not np.isclose(target_mass.sum(), 1.0):
        raise ValueError('source_weights and target_weights must each sum to 1')
    if np.any(source_mass < 0) or np.any(target_mass < 0):
        raise ValueError('source_weights and target_weights must be non-negative')

    if config.solver == "exact":
        with warnings.catch_warnings(record=True) as solver_warnings:
            warnings.simplefilter("always")
            coupling, log = pot.emd(
                source_mass,
                target_mass,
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
        cost_tensor = torch.as_tensor(cost, dtype=torch.float64, device=device)
        a = torch.as_tensor(source_mass, dtype=torch.float64, device=cost_tensor.device)
        b = torch.as_tensor(target_mass, dtype=torch.float64, device=cost_tensor.device)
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
        errors = log.get("err", [])
        if errors:
            last_error = errors[-1]
            if isinstance(last_error, torch.Tensor):
                last_error = last_error.detach().cpu().item()
            final_error = float(last_error)
        else:
            final_error = 0.0
        marginal_error = max(
            float(np.max(np.abs(coupling.sum(axis=1) - source_mass))),
            float(np.max(np.abs(coupling.sum(axis=0) - target_mass))),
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

    coupling, _, _ = validate_coupling(
        coupling,
        source_mass,
        target_mass,
        atol=max(config.tol * 10, 1e-7),
    )
    transport_cost = float(np.sum(coupling * cost))
    distance = transport_cost ** (1.0 / config.p)
    return TransportResult(
        distance=distance,
        coupling=coupling,
        cost_matrix=cost,
        metadata=metadata,
    )

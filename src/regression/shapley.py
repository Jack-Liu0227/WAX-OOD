"""Exact block-level and nested Shapley R-squared decomposition via FWL projection."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .fwl import fit_residualized, residualize
from .spec import RelationSpec, prepare_frame


@dataclass(frozen=True)
class VarianceDecomposition:
    """Exact additive Shapley R-squared shares with optional nested within-block splits."""

    baseline_r2: float
    full_r2: float
    residual_r2: float
    shares: dict[str, float]
    nested_shares: dict[str, dict[str, float]]

    def to_frame(self) -> pd.DataFrame:
        """Flatten top-level and nested shares into a tidy table."""

        rows = [
            {
                "level": "top_level",
                "block": "baseline",
                "descriptor": "",
                "r2_share": self.baseline_r2,
                "percent": 100.0 * self.baseline_r2,
            }
        ]
        for block, value in self.shares.items():
            rows.append(
                {
                    "level": "top_level",
                    "block": block,
                    "descriptor": "",
                    "r2_share": value,
                    "percent": 100.0 * value,
                }
            )
        rows.append(
            {
                "level": "top_level",
                "block": "residual",
                "descriptor": "",
                "r2_share": self.residual_r2,
                "percent": 100.0 * self.residual_r2,
            }
        )
        for parent, children in self.nested_shares.items():
            for child, value in children.items():
                rows.append(
                    {
                        "level": "nested",
                        "block": parent,
                        "descriptor": child,
                        "r2_share": value,
                        "percent": 100.0 * value,
                    }
                )
        return pd.DataFrame(rows)


def _shapley_weight(subset_size: int, total_players: int) -> float:
    return (
        math.factorial(subset_size)
        * math.factorial(total_players - subset_size - 1)
        / math.factorial(total_players)
    )


def decompose_variance(
    frame: pd.DataFrame,
    spec_or_target: RelationSpec | str,
    blocks: Mapping[str, Sequence[str]] | None = None,
    effects: Mapping[str, str] | None = None,
    *,
    weights: str | Sequence[float] | np.ndarray | None = None,
    nested_blocks: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    allow_rank_deficient_effects: bool = False,
) -> VarianceDecomposition:
    """Compute exact block-level and optional nested Shapley R2 decomposition via FWL."""

    if isinstance(spec_or_target, RelationSpec):
        spec = spec_or_target
        prepared, _, _ = prepare_frame(frame, spec)
        target = spec.target
        resolved_blocks = dict(blocks) if blocks is not None else dict(spec.blocks)
        resolved_effects = spec.effects if effects is None else effects
        weight_arg = spec.weights_col if weights is None else weights
        resolved_nested = (
            dict(nested_blocks) if nested_blocks is not None else dict(spec.nested_blocks)
        )
    else:
        target = str(spec_or_target)
        prepared = frame
        resolved_blocks = dict(blocks or {})
        resolved_effects = effects
        weight_arg = weights
        resolved_nested = dict(nested_blocks or {})

    names = list(resolved_blocks)
    if not names:
        raise ValueError("at least one block is required")
    if len(set(names)) != len(names):
        raise ValueError("block names must be unique")

    normalized_blocks = {
        str(name): tuple(str(col) for col in cols) for name, cols in resolved_blocks.items()
    }
    normalized_nested: dict[str, dict[str, tuple[str, ...]]] = {}
    all_predictors: list[str] = [
        col for cols in normalized_blocks.values() for col in cols
    ]
    for parent, children in resolved_nested.items():
        if parent not in normalized_blocks:
            raise KeyError(f"nested_blocks references unknown parent block: {parent!r}")
        if not children:
            raise ValueError(f"nested_blocks[{parent!r}] must define at least one child block")
        normalized_nested[str(parent)] = {
            str(child): tuple(str(col) for col in cols) for child, cols in children.items()
        }
        parent_cols = set(normalized_blocks[parent])
        child_cols = {col for cols in normalized_nested[parent].values() for col in cols}
        if child_cols != parent_cols:
            raise ValueError(
                f"nested_blocks[{parent!r}] columns {sorted(child_cols)} must match parent block "
                f"columns {sorted(parent_cols)}"
            )
        all_predictors.extend(child_cols)

    system = residualize(
        prepared,
        target,
        tuple(dict.fromkeys(all_predictors)),
        resolved_effects,
        weights=weight_arg,
        allow_rank_deficient_effects=allow_rank_deficient_effects,
    )

    cache: dict[tuple[str, ...], float] = {}

    def r2_for(predictors: Sequence[str]) -> float:
        key = tuple(sorted(dict.fromkeys(str(p) for p in predictors)))
        if key not in cache:
            cache[key] = fit_residualized(system, key).r2
        return cache[key]

    baseline_r2 = r2_for(())
    shares: dict[str, float] = {}
    for name in names:
        others = [other for other in names if other != name]
        value = 0.0
        for size in range(len(others) + 1):
            weight = _shapley_weight(size, len(names))
            for subset in itertools.combinations(others, size):
                before = [col for b in subset for col in normalized_blocks[b]]
                after = before + list(normalized_blocks[name])
                value += weight * (r2_for(after) - r2_for(before))
        shares[name] = float(value)

    nested_out: dict[str, dict[str, float]] = {}
    for parent, children in normalized_nested.items():
        others = [other for other in names if other != parent]
        child_names = list(children)
        child_shares = dict.fromkeys(child_names, 0.0)
        for outer_size in range(len(others) + 1):
            outer_weight = _shapley_weight(outer_size, len(names))
            for outer_subset in itertools.combinations(others, outer_size):
                outer_cols = [col for b in outer_subset for col in normalized_blocks[b]]
                for child in child_names:
                    inner_others = [c for c in child_names if c != child]
                    for inner_size in range(len(inner_others) + 1):
                        inner_weight = _shapley_weight(inner_size, len(child_names))
                        for inner_subset in itertools.combinations(inner_others, inner_size):
                            before = outer_cols + [
                                col for c in inner_subset for col in children[c]
                            ]
                            after = before + list(children[child])
                            child_shares[child] += (
                                outer_weight * inner_weight * (r2_for(after) - r2_for(before))
                            )
        nested_out[parent] = {k: float(v) for k, v in child_shares.items()}
        if not np.isclose(sum(nested_out[parent].values()), shares[parent], atol=1e-10):
            raise ValueError(
                f"nested decomposition for {parent!r} does not close to parent block share"
            )

    full_cols = [col for name in names for col in normalized_blocks[name]]
    full_r2 = r2_for(full_cols)
    residual_r2 = float(1.0 - full_r2)
    total = baseline_r2 + sum(shares.values()) + residual_r2
    if not np.isclose(total, 1.0, atol=1e-10):
        raise ValueError("block decomposition does not close to total variance")

    return VarianceDecomposition(
        baseline_r2=float(baseline_r2),
        full_r2=float(full_r2),
        residual_r2=residual_r2,
        shares=shares,
        nested_shares=nested_out,
    )


def shapley(
    frame: pd.DataFrame,
    response: str,
    blocks: Mapping[str, Sequence[str]],
    effects: Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Compute exact block-level R2 Shapley contributions."""

    decomposition = decompose_variance(frame, response, blocks, effects)
    return {
        "baseline": decomposition.baseline_r2,
        **decomposition.shares,
        "residual": decomposition.residual_r2,
    }


__all__ = [
    "VarianceDecomposition",
    "decompose_variance",
    "shapley",
]

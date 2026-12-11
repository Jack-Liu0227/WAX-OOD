"""Physical, metallurgical, and compositional constraints for candidate generation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class DesignConstraints:
    """Constraint definitions for a material system."""

    composition_elements: Sequence[str] = field(default_factory=list)
    balance_element: str | None = None
    simplex_sum: float = 100.0  # e.g., 100.0 for wt% or at%, 1.0 for fractions
    bounds: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    max_relative_step: float = 0.20  # Max fractional step size from parent per cycle

    def apply(
        self,
        values: Mapping[str, float],
        parent_values: Mapping[str, float] | None = None,
    ) -> dict[str, float]:
        """Enforce bounds, trust-region step limits, and simplex conservation."""
        res = dict(values)

        # 1. Apply trust region step limits if parent is provided
        if parent_values is not None and self.max_relative_step > 0:
            for k, val in res.items():
                if k in parent_values:
                    p_val = parent_values[k]
                    span = abs(p_val) if abs(p_val) > 1e-4 else 1.0
                    max_delta = span * self.max_relative_step
                    res[k] = float(np.clip(val, p_val - max_delta, p_val + max_delta))

        # 2. Apply explicit box bounds
        for k, (low, high) in self.bounds.items():
            if k in res:
                res[k] = float(np.clip(res[k], low, high))

        # 3. Composition simplex projection / balance element adjustment
        if self.composition_elements:
            comp_keys = [c for c in self.composition_elements if c in res]
            if comp_keys:
                # Ensure non-negative
                for c in comp_keys:
                    res[c] = max(0.0, res[c])

                if self.balance_element and self.balance_element in comp_keys:
                    # Adjust balance element
                    other_sum = sum(res[c] for c in comp_keys if c != self.balance_element)
                    bal_val = self.simplex_sum - other_sum
                    if bal_val < 0.0:
                        # If others exceed the sum, rescale others and set balance to 0
                        scale = (self.simplex_sum * 0.95) / other_sum
                        for c in comp_keys:
                            if c != self.balance_element:
                                res[c] *= scale
                        res[self.balance_element] = self.simplex_sum * 0.05
                    else:
                        # Clip balance to its bounds if present
                        if self.balance_element in self.bounds:
                            b_low, b_high = self.bounds[self.balance_element]
                            bal_val = np.clip(bal_val, b_low, b_high)
                        res[self.balance_element] = float(bal_val)
                else:
                    # Normalize proportionally to simplex_sum
                    current_sum = sum(res[c] for c in comp_keys)
                    if current_sum > 1e-6:
                        factor = self.simplex_sum / current_sum
                        for c in comp_keys:
                            res[c] *= factor

        # Re-check bounds after balance adjustment
        for k, (low, high) in self.bounds.items():
            if k in res:
                res[k] = float(np.clip(res[k], low, high))

        return res

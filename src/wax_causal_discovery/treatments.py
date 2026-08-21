"""Config-driven treatment encodings for intervention-compatible response models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import TreatmentRule


@dataclass(frozen=True)
class EncodedTreatment:
    feature: str
    role: str
    type: str
    raw: pd.Series
    encoded: pd.Series
    analysis_mask: pd.Series
    presence: pd.Series | None
    effect_unit: str
    pair_total: float | None = None

    def raw_grid(self, encoded_grid: np.ndarray) -> np.ndarray:
        if self.type != "composition_substitution" or self.pair_total is None:
            return np.asarray(encoded_grid, dtype=float)
        ratio = np.exp(np.asarray(encoded_grid, dtype=float))
        epsilon = 1e-6
        return (ratio * (self.pair_total + epsilon) - epsilon) / (1.0 + ratio)


def encode_treatment(
    frame: pd.DataFrame,
    feature: str,
    role: str,
    rule: TreatmentRule,
    composition_features: tuple[str, ...],
) -> EncodedTreatment:
    raw = pd.to_numeric(frame[feature], errors="coerce").astype(float)
    valid = raw.notna()
    if rule.type == "continuous":
        return EncodedTreatment(feature, role, rule.type, raw, raw, valid, None, "per raw unit")
    if rule.type == "binary":
        encoded = (raw > rule.threshold).astype(float)
        return EncodedTreatment(feature, role, rule.type, raw, encoded, valid, None, "presence contrast")
    if rule.type == "zero_inflated":
        presence = (raw > rule.threshold).astype(float)
        mask = valid & (raw > rule.threshold)
        return EncodedTreatment(feature, role, rule.type, raw, raw, mask, presence, "positive-dose raw unit")
    if rule.type != "composition_substitution":
        raise ValueError(f"unsupported treatment type: {rule.type}")
    epsilon = 1e-6
    if rule.replacement_strategy == "reference_component":
        reference = rule.reference_component
        if not reference or reference not in frame:
            raise KeyError(f"reference component is missing for {feature}: {reference}")
        remainder = pd.to_numeric(frame[reference], errors="coerce").astype(float)
    elif rule.replacement_strategy == "proportional_remainder":
        others = [name for name in composition_features if name != feature and name in frame]
        if not others:
            raise ValueError(f"no proportional replacement pool is available for {feature}")
        remainder = frame[others].apply(pd.to_numeric, errors="coerce").sum(axis=1)
    else:
        raise ValueError(f"unsupported replacement strategy: {rule.replacement_strategy}")
    mask = valid & remainder.notna() & (raw >= 0) & (remainder >= 0)
    encoded = pd.Series(np.nan, index=frame.index, dtype=float)
    encoded.loc[mask] = np.log((raw.loc[mask] + epsilon) / (remainder.loc[mask] + epsilon))
    pair_total = float((raw.loc[mask] + remainder.loc[mask]).median()) if mask.any() else None
    return EncodedTreatment(
        feature,
        role,
        rule.type,
        raw,
        encoded,
        mask,
        None,
        "per log-ratio substitution unit",
        pair_total,
    )

"""Labeled result objects returned by the WaX pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import OTConfig, UWaXConfig


@dataclass(frozen=True)
class WaxResult:
    """Immutable, labeled outputs for one explainable Wasserstein analysis."""

    distance: float
    coupling: np.ndarray
    pair_relevance: np.ndarray
    feature_relevance: pd.Series
    source_relevance: pd.Series
    target_relevance: pd.Series
    direction: pd.DataFrame
    source_weights: np.ndarray
    target_weights: np.ndarray
    identical_distributions: bool
    metadata: dict[str, Any]
    scaler: Any | None = field(repr=False, compare=False)
    _source_scaled: np.ndarray = field(repr=False, compare=False)
    _target_scaled: np.ndarray = field(repr=False, compare=False)
    _feature_names: tuple[str, ...] = field(repr=False, compare=False)
    _ot_config: OTConfig = field(repr=False, compare=False)
    _uwax_config: UWaXConfig = field(repr=False, compare=False)

    def to_frame(self, kind: str = "features") -> pd.DataFrame:
        """Return a labeled table for one result component."""

        if kind == "features":
            return pd.DataFrame({"relevance": self.feature_relevance}).join(self.direction)
        if kind == "source":
            return pd.DataFrame(
                {"weight": self.source_weights, "relevance": self.source_relevance},
                index=self.source_relevance.index,
            )
        if kind == "target":
            return pd.DataFrame(
                {"weight": self.target_weights, "relevance": self.target_relevance},
                index=self.target_relevance.index,
            )
        if kind == "pairs":
            return pd.DataFrame(
                self.pair_relevance,
                index=self.source_relevance.index,
                columns=self.target_relevance.index,
            )
        if kind == "coupling":
            return pd.DataFrame(
                self.coupling,
                index=self.source_relevance.index,
                columns=self.target_relevance.index,
            )
        if kind == "direction":
            return self.direction.copy()
        raise ValueError("kind must be features, source, target, pairs, coupling, or direction")

    def to_dict(self, *, include_dense: bool = False) -> dict[str, Any]:
        """Return a compact Python mapping, optionally including dense pair matrices."""

        output: dict[str, Any] = {
            "distance": self.distance,
            "identical_distributions": self.identical_distributions,
            "feature_relevance": self.feature_relevance.to_dict(),
            "source_relevance": self.source_relevance.to_dict(),
            "target_relevance": self.target_relevance.to_dict(),
            "direction": self.direction.to_dict(orient="index"),
            "metadata": self.metadata,
        }
        if include_dense:
            output["coupling"] = self.coupling.tolist()
            output["pair_relevance"] = self.pair_relevance.tolist()
        return output

    def uwax(self, feature_groups: Mapping[str, Sequence[str]]):
        """Explain the distance using user-defined orthogonal feature groups."""

        from .subspaces import analyze_feature_groups

        return analyze_feature_groups(self, feature_groups)

    def learn_subspaces(
        self,
        *,
        n_subspaces: int,
        subspace_dim: int | Sequence[int] = 1,
        r: float | None = None,
    ):
        """Discover transport-relevant orthogonal subspaces."""

        from .subspaces import learn_subspaces

        return learn_subspaces(
            self,
            n_subspaces=n_subspaces,
            subspace_dim=subspace_dim,
            r=r,
        )

    def plot_feature_relevance(self, **kwargs: Any):
        from .plotting import plot_feature_relevance

        return plot_feature_relevance(self, **kwargs)

    def plot_sample_relevance(self, **kwargs: Any):
        from .plotting import plot_sample_relevance

        return plot_sample_relevance(self, **kwargs)

    def plot_pair_relevance(self, **kwargs: Any):
        from .plotting import plot_pair_relevance

        return plot_pair_relevance(self, **kwargs)

    def sample_feature_relevance(self, side: str = "target") -> pd.DataFrame:
        """Return sample-by-feature WaX relevance for the selected domain."""

        from .decomposition import sample_feature_relevance

        return sample_feature_relevance(self, side=side)

    def matched_feature_values(self, side: str = "target") -> pd.DataFrame:
        """Return coupling-matched values in the scaled WaX feature space."""

        from .decomposition import matched_feature_values

        return matched_feature_values(self, side=side)

    def decompose(self, *, feature_groups=None, sample_groups=None):
        """Return set/group/feature/sample decomposition tables."""

        from .decomposition import decompose

        return decompose(self, feature_groups=feature_groups, sample_groups=sample_groups)

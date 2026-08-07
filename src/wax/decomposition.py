"""Sample-by-feature views of a fitted WaX transport result."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from .result import WaxResult


Side = Literal["source", "target"]


def _validate_side(side: str) -> Side:
    if side not in {"source", "target"}:
        raise ValueError("side must be 'source' or 'target'")
    return side


def sample_feature_relevance(result: WaxResult, side: Side = "target") -> pd.DataFrame:
    """Allocate WaX pair relevance to every sample and feature.

    Pair relevance is divided using the same beta-norm feature shares used by
    WaX relevance propagation. Aggregating the returned frame over features
    recovers sample relevance; aggregating over samples recovers feature
    relevance.
    """

    selected_side = _validate_side(side)
    source = result._source_scaled
    target = result._target_scaled
    pair_relevance = np.asarray(result.pair_relevance, dtype=float)
    beta = float(result.metadata.get("attribution", {}).get("beta", result._ot_config.q))

    denominator = np.zeros_like(pair_relevance, dtype=float)
    for feature_index in range(source.shape[1]):
        delta = np.abs(
            source[:, feature_index, None] - target[None, :, feature_index]
        )
        denominator += delta**beta

    sample_count = source.shape[0] if selected_side == "source" else target.shape[0]
    relevance = np.zeros((sample_count, source.shape[1]), dtype=float)
    valid_pairs = denominator > np.finfo(float).eps
    for feature_index in range(source.shape[1]):
        delta = np.abs(
            source[:, feature_index, None] - target[None, :, feature_index]
        )
        feature_share = np.divide(
            delta**beta,
            denominator,
            out=np.zeros_like(denominator),
            where=valid_pairs,
        )
        pair_feature = pair_relevance * feature_share
        axis = 1 if selected_side == "source" else 0
        relevance[:, feature_index] = pair_feature.sum(axis=axis)

    relevance[np.abs(relevance) < 1e-14] = 0.0
    index = result.source_relevance.index if selected_side == "source" else result.target_relevance.index
    return pd.DataFrame(
        relevance,
        index=index.copy(),
        columns=pd.Index(result._feature_names, name="feature"),
    )


def matched_feature_values(result: WaxResult, side: Side = "target") -> pd.DataFrame:
    """Return coupling-conditional opposite-domain means in scaled feature space."""

    selected_side = _validate_side(side)
    coupling = np.asarray(result.coupling, dtype=float)
    if selected_side == "source":
        mass = np.asarray(result.source_weights, dtype=float)
        numerator = coupling @ result._target_scaled
        index = result.source_relevance.index
    else:
        mass = np.asarray(result.target_weights, dtype=float)
        numerator = coupling.T @ result._source_scaled
        index = result.target_relevance.index

    matched = np.divide(
        numerator,
        mass[:, None],
        out=np.full_like(numerator, np.nan, dtype=float),
        where=mass[:, None] > np.finfo(float).eps,
    )
    return pd.DataFrame(
        matched,
        index=index.copy(),
        columns=pd.Index(result._feature_names, name="feature"),
    )

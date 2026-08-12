from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from wax.config import OTConfig
from wax.ot import solve_cost_transport

from .ensemble import PredictionCommittee
from .schema import WaxSpec


def _uniform(size: int) -> np.ndarray:
    if size <= 0:
        raise ValueError("uniform mass requires at least one sample")
    return np.full(size, 1.0 / size, dtype=float)


@dataclass(frozen=True, slots=True)
class WaxDiagnostics:
    distance: float
    target_relevance: np.ndarray
    coupling_mass_error: float
    relevance_conservation_error: float


def compute_wax_diagnostics(
    train_x: pd.DataFrame,
    candidate_x: pd.DataFrame,
    spec: WaxSpec,
) -> WaxDiagnostics:
    if candidate_x.empty:
        return WaxDiagnostics(0.0, np.empty(0), 0.0, 0.0)
    cost = cdist(train_x.to_numpy(dtype=float), candidate_x.to_numpy(dtype=float))
    source = _uniform(len(train_x))
    target = _uniform(len(candidate_x))
    result = solve_cost_transport(
        cost,
        source,
        target,
        OTConfig(solver=spec.solver, p=1.0, q=2.0, reg=spec.reg, tol=spec.tol, max_iter=spec.max_iter),
    )
    relevance = (result.coupling * cost).sum(axis=0)
    mass_error = max(
        abs(float(result.coupling.sum()) - 1.0),
        float(np.max(np.abs(result.coupling.sum(axis=1) - source))),
        float(np.max(np.abs(result.coupling.sum(axis=0) - target))),
    )
    return WaxDiagnostics(
        float(result.distance), relevance, mass_error, float(relevance.sum() - result.distance)
    )


def wax_distance(source_x: pd.DataFrame, target_x: pd.DataFrame, spec: WaxSpec) -> float:
    if source_x.empty or target_x.empty:
        return 0.0
    cost = cdist(source_x.to_numpy(dtype=float), target_x.to_numpy(dtype=float))
    result = solve_cost_transport(
        cost,
        _uniform(len(source_x)),
        _uniform(len(target_x)),
        OTConfig(solver=spec.solver, p=1.0, q=2.0, reg=spec.reg, tol=spec.tol, max_iter=spec.max_iter),
    )
    return float(result.distance)


def wax_contribution_scores(diagnostics: WaxDiagnostics, candidate_ids: pd.Index) -> pd.DataFrame:
    size = len(candidate_ids)
    if len(diagnostics.target_relevance) != size:
        raise ValueError("WaX relevance does not align with candidates")
    if diagnostics.distance > 0:
        share = diagnostics.target_relevance / diagnostics.distance
        intensity = size * share
    else:
        share = np.zeros(size)
        intensity = np.zeros(size)
    return pd.DataFrame(
        {
            "score": intensity,
            "score_definition": "m*R_l/W_x",
            "wax_raw_relevance": diagnostics.target_relevance,
            "wax_share": share,
            "wax_intensity": intensity,
            "prediction_sd": np.nan,
        },
        index=candidate_ids,
    )


def uncertainty_scores(committee: PredictionCommittee, candidate_x: pd.DataFrame) -> pd.DataFrame:
    _, standard_deviation = committee.predict_mean_sd(candidate_x.to_numpy(dtype=float))
    return pd.DataFrame(
        {
            "score": standard_deviation,
            "score_definition": "committee_prediction_sd_ddof1",
            "wax_raw_relevance": np.nan,
            "wax_share": np.nan,
            "wax_intensity": np.nan,
            "prediction_sd": standard_deviation,
        },
        index=candidate_x.index,
    )


def random_scores(candidate_ids: pd.Index, acquisition_seed: int, round_index: int) -> pd.DataFrame:
    denominator = float(2**64 - 1)
    values = [
        int.from_bytes(
            hashlib.sha256(
                f"random|{acquisition_seed}|{round_index}|{sample_id}".encode("utf-8")
            ).digest()[:8],
            "big",
        )
        / denominator
        for sample_id in candidate_ids
    ]
    return pd.DataFrame(
        {
            "score": values, "score_definition": "stable_hash_random",
            "wax_raw_relevance": np.nan, "wax_share": np.nan,
            "wax_intensity": np.nan, "prediction_sd": np.nan,
        },
        index=candidate_ids,
    )


def select_highest(
    scores: pd.DataFrame,
    count: int,
    *,
    acquisition_seed: int,
    round_index: int,
) -> list[str]:
    if count <= 0 or count > len(scores):
        raise ValueError("selection count must be positive and no larger than candidates")
    if not np.isfinite(scores["score"].to_numpy(dtype=float)).all():
        raise ValueError("policy score contains non-finite values")
    def tie(sample_id: str) -> int:
        payload = f"tie|{acquisition_seed}|{round_index}|{sample_id}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
    return sorted(
        map(str, scores.index),
        key=lambda sample_id: (-float(scores.loc[sample_id, "score"]), tie(sample_id), sample_id),
    )[:count]


class LabelVault:
    """Pool labels are inaccessible except through an explicit post-selection reveal call."""

    def __init__(self, labels: pd.Series) -> None:
        normalized = labels.astype(float).copy()
        normalized.index = normalized.index.astype(str)
        if normalized.index.duplicated().any() or not np.isfinite(normalized).all():
            raise ValueError("label vault requires unique finite labels")
        self.__labels = normalized
        self.revealed_ids: set[str] = set()
        self.access_log: list[dict[str, Any]] = []

    def reveal(self, selected_ids: list[str], *, policy: str, round_index: int) -> pd.Series:
        ids = list(map(str, selected_ids))
        if len(ids) != len(set(ids)) or self.revealed_ids.intersection(ids):
            raise ValueError("labels may be revealed once per selected sample")
        values = self.__labels.loc[ids].copy()
        self.revealed_ids.update(ids)
        self.access_log.append({"policy": policy, "round": int(round_index), "ids": tuple(ids)})
        return values

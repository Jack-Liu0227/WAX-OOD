"""Retrospective batch design with a label oracle and train-only coverage estimates.

This module never reuses released predictions or pretrained weights. Acquisition
functions receive predictions and input-space coverage, never unobserved targets.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import ndtr
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from model import fit_model

POLICIES = ("random", "greedy", "ucb", "ei", "state_aware_nn")


@dataclass(frozen=True)
class CampaignData:
    ids: np.ndarray
    features: pd.DataFrame
    targets: np.ndarray
    clusters: np.ndarray
    top: np.ndarray
    high: np.ndarray
    provenance: pd.DataFrame
    high_threshold: float


@dataclass(frozen=True)
class CampaignSettings:
    batch_size: int
    rounds: int
    initial_fraction: float
    pool_budget_fraction: float
    neighbors: int
    coverage_quantile: float
    exploration_fraction: float
    kappa: float

    def __post_init__(self) -> None:
        for name in ("batch_size", "rounds", "neighbors"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("initial_fraction", "pool_budget_fraction", "coverage_quantile"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must lie strictly between zero and one")
        if not np.isfinite(self.exploration_fraction) or not 0 <= self.exploration_fraction <= 1:
            raise ValueError("exploration_fraction must be in [0, 1]")
        if not np.isfinite(self.kappa) or self.kappa < 0:
            raise ValueError("kappa must be finite and nonnegative")


def prepare_data(frame: pd.DataFrame, spec: dict[str, Any]) -> CampaignData:
    """Freeze oracle-only evaluation labels and input-only cluster assignments."""
    identity = list(spec["identity_columns"])
    roles = dict(spec["feature_roles"])
    features = list(roles)
    target, id_column = spec["target"], spec["id_column"]
    excluded = {id_column, *spec["property_columns"]}
    if target not in excluded or excluded.intersection(features + identity):
        raise ValueError("IDs and properties must not be features or deduplication identities")
    if len(identity) != len(set(identity)) or not set(features).issubset(identity):
        raise ValueError("Identity columns must be unique and include every model feature")
    if not features or set(roles.values()) - {"composition", "processing"}:
        raise ValueError("Declare numeric composition/processing feature roles explicitly")
    required = set(identity + features + [target, id_column])
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing configured columns: {sorted(missing)}")
    if frame[id_column].isna().any() or frame[id_column].astype(str).duplicated().any():
        raise ValueError("Sample IDs must be present and unique before deduplication")
    if frame[id_column].astype(str).str.strip().eq("").any():
        raise ValueError("Sample IDs must not be empty")
    if frame[identity].isna().any().any():
        raise ValueError("Missing composition/processing identity; resolve before deduplication")
    values = frame[features + [target]].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("This campaign requires finite numeric features and targets")
    frame = frame.copy()
    frame[features + [target]] = values
    frame[id_column] = frame[id_column].astype(str)
    # Preserve input order for the fixed Paper-3-style KMeans initialization.
    records, provenance = [], []
    for _, group in frame.groupby(identity, sort=False, dropna=False):
        record = group.iloc[0].copy()
        record[target] = float(group[target].mean())
        records.append(record)
        provenance.append(
            {
                "sample_id": str(record[id_column]),
                "source_ids": json.dumps(group[id_column].tolist(), ensure_ascii=False),
                "repeat_count": len(group),
            }
        )
    unique = pd.DataFrame(records).reset_index(drop=True)
    x = unique[features].astype(float)
    y = unique[target].to_numpy(dtype=float)
    ids = unique[id_column].to_numpy(dtype=str)
    if len(y) < 3:
        raise ValueError("At least three unique alloy/processing identities are required")
    for key in ("top_fraction", "high_quantile"):
        if not 0 < spec[key] < 1:
            raise ValueError(f"{key} must lie strictly between zero and one")
    cluster_count = spec["clusters"]["count"]
    if not isinstance(cluster_count, int) or not 1 <= cluster_count <= len(y):
        raise ValueError("Invalid fixed cluster count")
    variable = x.loc[:, x.nunique() > 1]
    if variable.empty:
        raise ValueError("No varying feature is available for clustering")
    fixed_x = StandardScaler().fit_transform(variable.to_numpy())
    clusters = KMeans(
        n_clusters=cluster_count,
        n_init=spec["clusters"]["n_init"],
        random_state=spec["clusters"]["seed"],
    ).fit_predict(fixed_x)
    if len(np.unique(clusters)) != cluster_count:
        raise ValueError("Fewer distinct clusters than configured; revise the protocol explicitly")
    top = np.zeros(len(y), dtype=bool)
    top[np.lexsort((ids, -y))[: int(np.ceil(spec["top_fraction"] * len(y)))]] = True
    threshold = float(np.quantile(y, spec["high_quantile"]))
    return CampaignData(
        ids, x, y, clusters, top, y >= threshold, pd.DataFrame(provenance), threshold
    )


def make_cases(data: CampaignData, batch_size: int) -> tuple[list[dict], list[dict]]:
    cases = [{"case": "S1_top20", "scenario": "S1", "hidden_cluster": None}]
    skipped = []
    for cluster in sorted(np.unique(data.clusters)):
        size = int(np.sum(data.clusters == cluster))
        if not np.any(data.top & (data.clusters == cluster)):
            continue
        case = {"case": f"S2_cluster_{cluster}", "scenario": "S2", "hidden_cluster": int(cluster)}
        if size < 2 * batch_size:
            skipped.append({**case, "size": size, "reason": "fewer_than_two_batches"})
        else:
            cases.append(case)
    return cases, skipped


def initial_indices(
    data: CampaignData,
    case: dict[str, Any],
    seed: int,
    settings: CampaignSettings,
) -> np.ndarray:
    if case["scenario"] == "S1":
        eligible = np.flatnonzero(~data.high)
    elif case["scenario"] == "S2":
        eligible = np.flatnonzero((data.clusters != case["hidden_cluster"]) & ~data.top)
    else:
        raise ValueError(f"Unsupported scenario: {case['scenario']}")
    size = int(np.ceil(settings.initial_fraction * len(eligible)))
    if size <= settings.neighbors or size >= len(data.ids):
        raise ValueError("Initial labelled set must exceed the neighbor count and leave a pool")
    return np.sort(np.random.default_rng(seed).choice(eligible, size=size, replace=False))


def coverage_scores(
    labelled: pd.DataFrame,
    candidates: pd.DataFrame,
    neighbors: int,
    quantile: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Mean kNN distance, normalized by the labelled leave-one-out median."""
    if len(labelled) <= neighbors:
        raise ValueError("Need more labelled samples than neighbors")
    if list(labelled.columns) != list(candidates.columns):
        raise ValueError("Coverage feature order mismatch")
    if not 0 < quantile < 1:
        raise ValueError("Coverage quantile must lie strictly between zero and one")
    scaler = StandardScaler().fit(labelled.to_numpy(dtype=float))
    train = scaler.transform(labelled.to_numpy(dtype=float))
    query = scaler.transform(candidates.to_numpy(dtype=float))
    within = cdist(train, train)
    np.fill_diagonal(within, np.inf)
    loo = np.sort(within, axis=1)[:, :neighbors].mean(axis=1)
    distance = np.sort(cdist(query, train), axis=1)[:, :neighbors].mean(axis=1)
    median = float(np.median(loo))
    # If the median vanishes, compare absolute standardized distances; log the zero.
    normalizer = median if median > 0 else 1.0
    ratios = distance / normalizer
    threshold = float(np.quantile(loo / normalizer, quantile))
    return ratios, ratios <= threshold, threshold, median


def expected_improvement(mu: np.ndarray, sigma: np.ndarray, incumbent: float) -> np.ndarray:
    improvement = mu - incumbent
    positive = sigma > 0
    z = np.zeros_like(mu, dtype=float)
    np.divide(improvement, sigma, out=z, where=positive)
    ei = improvement * ndtr(z) + sigma * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(positive, ei, np.maximum(improvement, 0.0))


def select_batch(
    ids: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    ratios: np.ndarray,
    covered: np.ndarray,
    *,
    policy: str,
    size: int,
    incumbent: float,
    settings: CampaignSettings,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[str]]:
    """Return pool-local indices. No hidden labels, top flags or cluster roles enter."""
    if policy not in POLICIES or not 0 < size <= len(ids):
        raise ValueError("Unknown policy or invalid batch size")
    if any(len(value) != len(ids) for value in (mu, sigma, ratios, covered)):
        raise ValueError("Prediction/coverage arrays are not aligned")
    if not all(np.isfinite(value).all() for value in (mu, sigma, ratios)) or (sigma < 0).any():
        raise ValueError("Predictions and coverage must be finite, with nonnegative sigma")
    if len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique")
    ucb = mu + settings.kappa * sigma

    def rank(score: np.ndarray, mask: np.ndarray) -> list[int]:
        eligible = np.flatnonzero(mask)
        return eligible[np.lexsort((ids[eligible], -score[eligible]))].tolist()

    all_candidates = np.ones(len(ids), dtype=bool)
    if policy == "random":
        chosen = rng.choice(len(ids), size=size, replace=False)
        return chosen, ["random"] * size
    if policy != "state_aware_nn":
        score = {"greedy": mu, "ucb": ucb, "ei": expected_improvement(mu, sigma, incumbent)}[policy]
        return np.asarray(rank(score, all_candidates)[:size]), [policy] * size
    quota = int(np.floor(settings.exploration_fraction * size + 0.5))
    if settings.exploration_fraction > 0:
        quota = max(1, quota)
    explore = rank(ratios, ~covered)[:quota]
    exploit = rank(ucb, covered)[: size - len(explore)]
    chosen = explore + exploit
    reasons = ["uncovered_knn"] * len(explore) + ["covered_ucb"] * len(exploit)
    if len(chosen) < size:
        remaining = ~covered.copy()
        remaining[chosen] = False
        fill = rank(ratios, remaining)[: size - len(chosen)]
        chosen.extend(fill)
        reasons.extend(["uncovered_knn_fallback"] * len(fill))
    if len(chosen) != size:
        raise RuntimeError("Failed to fill the requested batch")
    return np.asarray(chosen, dtype=int), reasons


def labelled_hash(ids: np.ndarray) -> str:
    payload = json.dumps(ids.tolist(), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class CampaignResult:
    selections: pd.DataFrame
    rounds: pd.DataFrame
    candidate_scores: pd.DataFrame
    final_labelled: np.ndarray


def simulate(
    data: CampaignData,
    initial: np.ndarray,
    *,
    case: dict,
    seed: int,
    policy: str,
    model_spec: dict,
    settings: CampaignSettings,
    record_scores: bool = False,
    model_callback: Callable | None = None,
) -> CampaignResult:
    """Own the reveal operation; only labelled targets are passed into model fitting."""
    if len(initial) != len(np.unique(initial)) or len(initial) <= settings.neighbors:
        raise ValueError("Invalid initial labelled indices")
    if np.any(initial < 0) or np.any(initial >= len(data.ids)):
        raise ValueError("Initial index outside dataset")
    if policy not in POLICIES:
        raise ValueError("Unknown acquisition policy")
    labelled = np.sort(initial.copy())
    pool = np.setdiff1d(np.arange(len(data.ids)), labelled)
    budget = min(
        settings.rounds * settings.batch_size,
        int(np.floor(settings.pool_budget_fraction * len(pool))),
    )
    if budget < 1:
        raise ValueError("Budget is empty")
    prefix = {**case, "seed": seed, "policy": policy}
    rng = np.random.default_rng(seed)
    selections, rounds, score_frames = [], [], []
    acquired = 0

    def state(round_number: int, **extra: Any) -> dict:
        best = float(data.targets[labelled].max())
        return {
            **prefix,
            "round": round_number,
            "acquired": acquired,
            "n_labelled": len(labelled),
            "n_pool": len(pool),
            "best_measured": best,
            "best_gap": float(data.targets.max() - best),
            "top_found": int(data.top[labelled].sum()),
            "top_total": int(data.top.sum()),
            "top_fraction_found": float(data.top[labelled].sum() / data.top.sum()),
            **extra,
        }

    rounds.append(state(0))
    for round_number in range(1, settings.rounds + 1):
        if acquired >= budget:
            break
        model_seed = seed + round_number
        model = fit_model(
            model_spec,
            data.features.iloc[labelled],
            data.targets[labelled],
            sample_ids=data.ids[labelled].tolist(),
            seed=model_seed,
        )
        if model_callback is not None and round_number == 1:
            model_callback("initial", model, labelled.copy(), model_seed)
        prediction = model.predict_distribution(data.features.iloc[pool])
        mu, sigma = prediction.mean, prediction.require_std()
        ratios, covered, threshold, median = coverage_scores(
            data.features.iloc[labelled],
            data.features.iloc[pool],
            settings.neighbors,
            settings.coverage_quantile,
        )
        size = min(settings.batch_size, budget - acquired, len(pool))
        local, reasons = select_batch(
            data.ids[pool],
            mu,
            sigma,
            ratios,
            covered,
            policy=policy,
            size=size,
            incumbent=float(data.targets[labelled].max()),
            settings=settings,
            rng=rng,
        )
        chosen = pool[local]
        train_hash = labelled_hash(data.ids[labelled])
        if record_scores:
            score_frames.append(
                pd.DataFrame(
                    {
                        **prefix,
                        "round": round_number,
                        "sample_id": data.ids[pool],
                        "mu": mu,
                        "sigma": sigma,
                        "coverage_ratio": ratios,
                        "covered": covered,
                        "coverage_threshold": threshold,
                        "selected": np.isin(pool, chosen),
                        "model_seed": model_seed,
                        "train_ids_sha256": train_hash,
                    }
                )
            )
        # Revealing labels happens only AFTER every index in this batch is committed.
        for rank, (offset, index, reason) in enumerate(zip(local, chosen, reasons), start=1):
            actual = float(data.targets[index])
            selections.append(
                {
                    **prefix,
                    "round": round_number,
                    "batch_rank": rank,
                    "acquired_at_batch_end": acquired + size,
                    "sample_id": data.ids[index],
                    "mu": float(mu[offset]),
                    "sigma": float(sigma[offset]),
                    "coverage_ratio": float(ratios[offset]),
                    "covered": bool(covered[offset]),
                    "coverage_threshold": threshold,
                    "loo_median_distance": median,
                    "selection_reason": reason,
                    "actual_y": actual,
                    "absolute_error": float(abs(actual - mu[offset])),
                    "outside_2sigma": bool(abs(actual - mu[offset]) > 2 * sigma[offset]),
                    "is_top": bool(data.top[index]),
                    "is_high": bool(data.high[index]),
                    "is_hidden_cluster": bool(data.clusters[index] == case["hidden_cluster"]),
                    "cluster": int(data.clusters[index]),
                    "n_train_before": len(labelled),
                    "model_seed": model_seed,
                    "train_ids_sha256": train_hash,
                }
            )
        labelled = np.sort(np.concatenate([labelled, chosen]))
        acquired += size
        pre_uncovered = float((~covered).mean())
        pool = np.setdiff1d(pool, chosen)
        rounds.append(
            state(
                round_number,
                pre_pool_uncovered_fraction=pre_uncovered,
                coverage_threshold=threshold,
                loo_median_distance=median,
            )
        )
    if model_callback is not None:
        final_seed = seed + len(rounds)
        final_model = fit_model(
            model_spec,
            data.features.iloc[labelled],
            data.targets[labelled],
            sample_ids=data.ids[labelled].tolist(),
            seed=final_seed,
        )
        model_callback("final", final_model, labelled.copy(), final_seed)
    return CampaignResult(
        pd.DataFrame(selections),
        pd.DataFrame(rounds),
        pd.concat(score_frames, ignore_index=True) if score_frames else pd.DataFrame(),
        labelled,
    )

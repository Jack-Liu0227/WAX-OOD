"""Split conformal with supplied weights or estimated labelled-to-pool density ratios."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def weighted_conformal_quantiles(
    scores: np.ndarray, calibration_weights: np.ndarray, candidate_weights: np.ndarray,
    level: float = 0.90,
) -> np.ndarray:
    """Return candidate-specific quantiles with the candidate's mass at +infinity."""
    scores = np.asarray(scores, dtype=float)
    calibration_weights = np.asarray(calibration_weights, dtype=float)
    candidate_weights = np.asarray(candidate_weights, dtype=float)
    if (scores.ndim != 1 or scores.shape != calibration_weights.shape or not scores.size
            or candidate_weights.ndim != 1 or not 0 < level < 1
            or not np.isfinite(scores).all() or (scores < 0).any()
            or not np.isfinite(calibration_weights).all() or (calibration_weights < 0).any()
            or not np.isfinite(candidate_weights).all() or (candidate_weights <= 0).any()):
        raise ValueError("Weighted conformal requires finite nonnegative scores and valid weights")
    order = np.argsort(scores, kind="stable")
    normalizer = max(calibration_weights.max(), candidate_weights.max(initial=0))
    cumulative = np.cumsum(calibration_weights[order] / normalizer)
    mass = level * (cumulative[-1] + candidate_weights / normalizer)
    mass = np.where(np.isclose(mass, cumulative[-1], rtol=2e-15, atol=0), cumulative[-1], mass)
    indices = np.searchsorted(cumulative, mass, side="left")
    return np.append(scores[order], np.inf)[indices]


def estimate_pool_density_ratios(
    proper_train: pd.DataFrame, calibration: pd.DataFrame, pool: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate p_pool(x)/p_labelled(x) using features only and a uniform pool reference."""
    classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    domain = np.repeat([0, 1], [len(proper_train), len(pool)])
    classifier.fit(pd.concat([proper_train, pool]), domain)
    correction = np.log(len(proper_train) / len(pool))

    def density_ratio(features: pd.DataFrame) -> np.ndarray:
        return np.exp(np.clip(classifier.decision_function(features) + correction, -700, 700))

    return density_ratio(calibration), density_ratio(pool)


def weighted_split(
    labelled: np.ndarray, *, fraction: float, seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    shuffled = np.random.default_rng(seed).permutation(labelled)
    train_size = int(np.floor(len(labelled) * fraction))
    if train_size < 2 or train_size == len(labelled):
        raise ValueError("Weighted conformal needs at least two training and one calibration label")
    return np.sort(shuffled[:train_size]), np.sort(shuffled[train_size:])

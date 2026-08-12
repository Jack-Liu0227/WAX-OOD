from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from threadpoolctl import threadpool_limits

from .models import RegressorAdapter, create_regressor, model_signature, stable_hash


@dataclass(slots=True)
class PredictionCommittee:
    model_name: str
    params: Mapping[str, Any]
    seeds: Sequence[int] = tuple(range(42, 52))
    thread_count: int = 1
    members: list[RegressorAdapter] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        self.seeds = tuple(int(seed) for seed in self.seeds)
        if len(self.seeds) < 2 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("committee requires at least two unique seeds")

    @property
    def committee_hash(self) -> str:
        return stable_hash(
            {
                **model_signature(self.model_name, self.params),
                "seeds": list(self.seeds),
            }
        )

    @property
    def parameter_hash(self) -> str:
        return stable_hash(model_signature(self.model_name, self.params))

    def fit(self, x: np.ndarray, y: np.ndarray) -> "PredictionCommittee":
        self.members = []
        for seed in self.seeds:
            member = create_regressor(
                self.model_name,
                self.params,
                seed,
                thread_count=self.thread_count,
                training_size=len(y),
            )
            with threadpool_limits(limits=self.thread_count):
                member.fit(x, y)
            self.members.append(member)
        return self

    def member_predictions(self, x: np.ndarray) -> np.ndarray:
        if len(self.members) != len(self.seeds):
            raise RuntimeError("committee must be fitted before prediction")
        with threadpool_limits(limits=self.thread_count):
            predictions = np.column_stack([member.predict(x) for member in self.members])
        if predictions.shape[1] != len(self.seeds) or not np.isfinite(predictions).all():
            raise RuntimeError("committee produced invalid member predictions")
        return predictions

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.member_predictions(x).mean(axis=1)

    def predict_mean_sd(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        predictions = self.member_predictions(x)
        return predictions.mean(axis=1), predictions.std(axis=1, ddof=1)

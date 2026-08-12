from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from wax.ot import solve_cost_transport

from .config import WaxConfig
from .state import TrainState, ot_config


POLICY_ROLE = {
    'wax_contribution': 'primary',
    'transport_marginal': 'ablation',
    'uncertainty': 'primary',
    'random': 'primary',
    'kcenter': 'primary',
    'oracle_error': 'diagnostic',
}


def _stable_value(seed: int, round_index: int, sample_id: str, purpose: str) -> int:
    value = f'{purpose}|{seed}|{round_index}|{sample_id}'.encode('utf-8')
    return int.from_bytes(hashlib.sha256(value).digest()[:8], 'big')


class AcquisitionPolicy(ABC):
    name = 'base'

    def __init__(self, acquisition_seed: int) -> None:
        self.acquisition_seed = int(acquisition_seed)
        self.revealed: dict[str, float] = {}

    @property
    def role(self) -> str:
        return POLICY_ROLE[self.name]

    @abstractmethod
    def score(
        self,
        train_state: TrainState,
        candidate_x: pd.DataFrame,
    ) -> pd.Series:
        '''Return one target-free score for every candidate ID.'''

    def select(
        self,
        scores: pd.Series,
        batch_size: int,
        state: TrainState,
    ) -> list[str]:
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        if not scores.index.equals(state.candidate_x.index):
            raise ValueError('policy scores must preserve candidate order and IDs')
        if not np.isfinite(scores.to_numpy(dtype=float)).all():
            raise ValueError(f'{self.name} produced non-finite policy scores')
        ranked = sorted(
            (str(sample_id) for sample_id in scores.index),
            key=lambda sample_id: (
                -float(scores.loc[sample_id]),
                _stable_value(
                    self.acquisition_seed,
                    state.round_index,
                    sample_id,
                    'tie',
                ),
                sample_id,
            ),
        )
        return ranked[: min(batch_size, len(ranked))]

    def update(self, selected_ids: list[str], revealed_y: pd.Series) -> None:
        if list(revealed_y.index.astype(str)) != [str(value) for value in selected_ids]:
            raise ValueError('revealed labels must align with selected IDs')
        values = revealed_y.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('revealed labels must be finite')
        for sample_id, value in zip(selected_ids, values, strict=True):
            key = str(sample_id)
            if key in self.revealed:
                raise ValueError(f'sample {key} was revealed more than once')
            self.revealed[key] = float(value)


class WaxMarginalPolicy(AcquisitionPolicy):
    name = 'transport_marginal'

    def __init__(self, acquisition_seed: int, wax_config: WaxConfig) -> None:
        super().__init__(acquisition_seed)
        self.wax_config = wax_config

    def score(self, train_state: TrainState, candidate_x: pd.DataFrame) -> pd.Series:
        diagnostics = train_state.wax
        size = len(candidate_x)
        if size == 0:
            return pd.Series(dtype=float, index=candidate_x.index)
        if diagnostics.train_pool_cost.shape != (len(train_state.train_x), size):
            raise ValueError('WaX diagnostics do not align with candidate features')
        scores = np.empty(size, dtype=float)
        for candidate_index in range(size):
            keep = np.arange(size) != candidate_index
            if not keep.any():
                scores[candidate_index] = diagnostics.distance
                continue
            post_cost = np.vstack(
                [
                    diagnostics.train_pool_cost[:, keep],
                    diagnostics.pool_pool_cost[candidate_index, keep],
                ]
            )
            source_mass = np.full(post_cost.shape[0], 1.0 / post_cost.shape[0])
            target_mass = np.full(post_cost.shape[1], 1.0 / post_cost.shape[1])
            post = solve_cost_transport(
                post_cost,
                source_mass,
                target_mass,
                ot_config(self.wax_config),
            )
            scores[candidate_index] = diagnostics.distance - float(post.distance)
        return pd.Series(scores, index=candidate_x.index, name='score')


class WaxBurdenPolicy(AcquisitionPolicy):
    name = 'wax_contribution'

    def score(self, train_state: TrainState, candidate_x: pd.DataFrame) -> pd.Series:
        distance = train_state.wax.distance
        if distance <= 0.0:
            values = np.zeros(len(candidate_x), dtype=float)
        else:
            values = (
                len(candidate_x)
                * train_state.wax.target_relevance
                / distance
            )
        return pd.Series(values, index=candidate_x.index, name='score')


class UncertaintyPolicy(AcquisitionPolicy):
    name = 'uncertainty'

    def score(self, train_state: TrainState, candidate_x: pd.DataFrame) -> pd.Series:
        values = candidate_x.to_numpy(dtype=float)
        member_predictions = np.column_stack(
            [tree.predict(values) for tree in train_state.model.estimators_]
        )
        uncertainty = np.std(member_predictions, axis=1, ddof=0)
        return pd.Series(uncertainty, index=candidate_x.index, name='score')


class RandomPolicy(AcquisitionPolicy):
    name = 'random'

    def score(self, train_state: TrainState, candidate_x: pd.DataFrame) -> pd.Series:
        denominator = float(2**64 - 1)
        values = [
            _stable_value(
                self.acquisition_seed,
                train_state.round_index,
                str(sample_id),
                'random',
            )
            / denominator
            for sample_id in candidate_x.index
        ]
        return pd.Series(values, index=candidate_x.index, name='score')


class KCenterPolicy(AcquisitionPolicy):
    name = 'kcenter'

    def score(self, train_state: TrainState, candidate_x: pd.DataFrame) -> pd.Series:
        distances = cdist(
            candidate_x.to_numpy(dtype=float),
            train_state.train_x.to_numpy(dtype=float),
            metric='euclidean',
        )
        values = distances.min(axis=1)
        return pd.Series(values, index=candidate_x.index, name='score')

    def select(
        self,
        scores: pd.Series,
        batch_size: int,
        state: TrainState,
    ) -> list[str]:
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        remaining = [str(value) for value in scores.index]
        selected: list[str] = []
        minimum_distance = scores.copy()
        while remaining and len(selected) < batch_size:
            chosen = min(
                remaining,
                key=lambda sample_id: (
                    -float(minimum_distance.loc[sample_id]),
                    _stable_value(
                        self.acquisition_seed,
                        state.round_index,
                        sample_id,
                        'kcenter_tie',
                    ),
                    sample_id,
                ),
            )
            selected.append(chosen)
            remaining.remove(chosen)
            if not remaining:
                break
            chosen_values = state.candidate_x.loc[[chosen]].to_numpy(dtype=float)
            remaining_values = state.candidate_x.loc[remaining].to_numpy(dtype=float)
            new_distance = cdist(
                remaining_values,
                chosen_values,
                metric='euclidean',
            ).ravel()
            old_distance = minimum_distance.loc[remaining].to_numpy(dtype=float)
            minimum_distance.loc[remaining] = np.minimum(old_distance, new_distance)
        return selected


class OracleLabelVault:
    '''Label access available only to the explicitly diagnostic oracle policy.'''

    def __init__(self, labels: pd.Series) -> None:
        normalized = labels.copy()
        normalized.index = normalized.index.astype(str)
        if normalized.index.duplicated().any():
            raise ValueError('oracle label IDs must be unique')
        self.__labels = normalized.astype(float)
        self.access_log: list[tuple[str, ...]] = []

    def errors(self, candidate_ids: list[str], predictions: np.ndarray) -> np.ndarray:
        self.access_log.append(tuple(candidate_ids))
        labels = self.__labels.loc[candidate_ids].to_numpy(dtype=float)
        return np.abs(labels - np.asarray(predictions, dtype=float))


class OracleErrorPolicy(AcquisitionPolicy):
    name = 'oracle_error'

    def __init__(
        self,
        acquisition_seed: int,
        label_vault: OracleLabelVault,
    ) -> None:
        super().__init__(acquisition_seed)
        self.label_vault = label_vault

    def score(self, train_state: TrainState, candidate_x: pd.DataFrame) -> pd.Series:
        candidate_ids = [str(value) for value in candidate_x.index]
        predictions = train_state.model.predict(candidate_x.to_numpy(dtype=float))
        values = self.label_vault.errors(candidate_ids, predictions)
        return pd.Series(values, index=candidate_x.index, name='score')


def create_policy(
    name: str,
    acquisition_seed: int,
    wax_config: WaxConfig,
    *,
    oracle_vault: OracleLabelVault | None = None,
) -> AcquisitionPolicy:
    if name == 'transport_marginal':
        return WaxMarginalPolicy(acquisition_seed, wax_config)
    if name == 'wax_contribution':
        return WaxBurdenPolicy(acquisition_seed)
    if name == 'uncertainty':
        return UncertaintyPolicy(acquisition_seed)
    if name == 'random':
        return RandomPolicy(acquisition_seed)
    if name == 'kcenter':
        return KCenterPolicy(acquisition_seed)
    if name == 'oracle_error':
        if oracle_vault is None:
            raise ValueError('oracle_error requires an explicit diagnostic label vault')
        return OracleErrorPolicy(acquisition_seed, oracle_vault)
    raise ValueError(f'unknown acquisition policy: {name}')

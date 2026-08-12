from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from wax.config import OTConfig
from wax.ot import solve_cost_transport

from .config import ModelConfig, PreprocessConfig, WaxConfig


def ids_hash(ids: Sequence[str]) -> str:
    serialized = '\n'.join(str(value) for value in ids).encode('utf-8')
    return hashlib.sha256(serialized).hexdigest()


class RoundPreprocessor:
    '''A train-only imputer, variance filter, and standard scaler.'''

    def __init__(self, config: PreprocessConfig) -> None:
        self.config = config
        self.imputer: SimpleImputer | None = None
        self.scaler: StandardScaler | None = None
        self.feature_names: tuple[str, ...] = ()
        self.active_names: tuple[str, ...] = ()
        self.active_mask: np.ndarray | None = None
        self.fit_ids: tuple[str, ...] = ()
        self.metadata: dict[str, Any] = {}
        self.fit_calls = 0

    @staticmethod
    def _numeric(frame: pd.DataFrame) -> np.ndarray:
        values = frame.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError('feature matrix contains infinite values')
        return values

    def fit(self, frame: pd.DataFrame) -> 'RoundPreprocessor':
        if frame.empty or frame.shape[1] == 0:
            raise ValueError('training feature matrix must be non-empty')
        if self.fit_calls:
            raise RuntimeError('RoundPreprocessor instances may only be fitted once')
        self.fit_calls += 1
        self.feature_names = tuple(str(value) for value in frame.columns)
        self.fit_ids = tuple(str(value) for value in frame.index)
        values = self._numeric(frame)
        if self.config.missing == 'raise' and np.isnan(values).any():
            raise ValueError('training features contain missing values')
        if self.config.missing == 'median':
            self.imputer = SimpleImputer(strategy='median', keep_empty_features=True)
            values = np.asarray(self.imputer.fit_transform(values), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('training preprocessing left non-finite values')

        standard_deviation = np.std(values, axis=0)
        positive = standard_deviation[standard_deviation > 0]
        reference = float(np.median(positive)) if positive.size else 0.0
        variance_floor = max(
            float(self.config.variance_floor_abs),
            float(self.config.variance_floor_rel) * reference,
        )
        active = standard_deviation > variance_floor
        if not active.any():
            raise ValueError('all training features are constant or below the variance floor')
        self.active_mask = active
        self.active_names = tuple(
            name for name, keep in zip(self.feature_names, active, strict=True) if keep
        )
        self.scaler = StandardScaler()
        self.scaler.fit(values[:, active])
        self.metadata = {
            'fit_scope': 'train',
            'fit_calls': self.fit_calls,
            'fit_ids_hash': ids_hash(self.fit_ids),
            'fit_size': len(self.fit_ids),
            'feature_count_input': len(self.feature_names),
            'feature_count_active': len(self.active_names),
            'active_features': list(self.active_names),
            'inactive_features': [
                name
                for name, keep in zip(self.feature_names, active, strict=True)
                if not keep
            ],
            'variance_floor_effective': variance_floor,
            'missing': self.config.missing,
        }
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.active_mask is None or self.scaler is None:
            raise RuntimeError('RoundPreprocessor must be fitted before transform')
        missing = [name for name in self.feature_names if name not in frame.columns]
        if missing:
            raise KeyError(f'feature frame is missing columns: {missing}')
        if frame.empty:
            return pd.DataFrame(
                index=frame.index.copy(),
                columns=self.active_names,
                dtype=float,
            )
        values = self._numeric(frame.loc[:, self.feature_names])
        if self.config.missing == 'raise' and np.isnan(values).any():
            raise ValueError('feature matrix contains missing values')
        if self.imputer is not None:
            values = np.asarray(self.imputer.transform(values), dtype=float)
        transformed = self.scaler.transform(values[:, self.active_mask])
        if not np.isfinite(transformed).all():
            raise ValueError('preprocessing left non-finite feature values')
        return pd.DataFrame(
            transformed,
            index=frame.index.copy(),
            columns=self.active_names,
        )


@dataclass(frozen=True, slots=True)
class WaxDiagnostics:
    distance: float
    coupling: np.ndarray
    target_relevance: np.ndarray
    train_pool_cost: np.ndarray
    pool_pool_cost: np.ndarray
    coupling_mass_error: float
    relevance_conservation_error: float


def empty_wax_diagnostics() -> WaxDiagnostics:
    return WaxDiagnostics(
        distance=float('nan'),
        coupling=np.empty((0, 0), dtype=float),
        target_relevance=np.empty(0, dtype=float),
        train_pool_cost=np.empty((0, 0), dtype=float),
        pool_pool_cost=np.empty((0, 0), dtype=float),
        coupling_mass_error=float('nan'),
        relevance_conservation_error=float('nan'),
    )


@dataclass(frozen=True, slots=True)
class TrainState:
    train_ids: tuple[str, ...]
    train_x: pd.DataFrame
    train_y: np.ndarray
    candidate_x: pd.DataFrame
    model: RandomForestRegressor
    wax: WaxDiagnostics
    acquisition_seed: int
    model_seed: int
    round_index: int
    preprocess_metadata: dict[str, Any]


def ot_config(config: WaxConfig) -> OTConfig:
    return OTConfig(
        solver=config.solver,
        p=1.0,
        q=2.0,
        reg=config.reg,
        tol=config.tol,
        max_iter=config.max_iter,
    )


def _uniform(size: int) -> np.ndarray:
    if size <= 0:
        raise ValueError('uniform transport mass requires at least one sample')
    return np.full(size, 1.0 / size, dtype=float)


def compute_wax_diagnostics(
    train_x: pd.DataFrame,
    candidate_x: pd.DataFrame,
    config: WaxConfig,
) -> WaxDiagnostics:
    train_values = train_x.to_numpy(dtype=float)
    candidate_values = candidate_x.to_numpy(dtype=float)
    if len(candidate_values) == 0:
        return WaxDiagnostics(
            distance=0.0,
            coupling=np.empty((len(train_values), 0), dtype=float),
            target_relevance=np.empty(0, dtype=float),
            train_pool_cost=np.empty((len(train_values), 0), dtype=float),
            pool_pool_cost=np.empty((0, 0), dtype=float),
            coupling_mass_error=0.0,
            relevance_conservation_error=0.0,
        )
    train_pool_cost = cdist(train_values, candidate_values, metric='euclidean')
    pool_pool_cost = cdist(candidate_values, candidate_values, metric='euclidean')
    source_mass = _uniform(len(train_values))
    target_mass = _uniform(len(candidate_values))
    transport = solve_cost_transport(
        train_pool_cost,
        source_mass,
        target_mass,
        ot_config(config),
    )
    pair_relevance = transport.coupling * train_pool_cost
    target_relevance = pair_relevance.sum(axis=0)
    mass_error = max(
        abs(float(transport.coupling.sum()) - 1.0),
        float(np.max(np.abs(transport.coupling.sum(axis=1) - source_mass))),
        float(np.max(np.abs(transport.coupling.sum(axis=0) - target_mass))),
    )
    conservation_error = float(target_relevance.sum() - transport.distance)
    return WaxDiagnostics(
        distance=float(transport.distance),
        coupling=transport.coupling,
        target_relevance=target_relevance,
        train_pool_cost=train_pool_cost,
        pool_pool_cost=pool_pool_cost,
        coupling_mass_error=mass_error,
        relevance_conservation_error=conservation_error,
    )


def wax_distance(
    source_x: pd.DataFrame,
    target_x: pd.DataFrame,
    config: WaxConfig,
) -> float:
    if source_x.empty or target_x.empty:
        return 0.0
    cost = cdist(
        source_x.to_numpy(dtype=float),
        target_x.to_numpy(dtype=float),
        metric='euclidean',
    )
    transport = solve_cost_transport(
        cost,
        _uniform(len(source_x)),
        _uniform(len(target_x)),
        ot_config(config),
    )
    return float(transport.distance)


def fit_model(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    config: ModelConfig,
    model_seed: int,
) -> RandomForestRegressor:
    values = np.asarray(train_y, dtype=float)
    if values.ndim != 1 or len(values) != len(train_x):
        raise ValueError('training targets must align one-to-one with training features')
    if not np.isfinite(values).all():
        raise ValueError('training targets must be finite')
    model = RandomForestRegressor(
        n_estimators=config.n_estimators,
        max_depth=config.max_depth,
        min_samples_leaf=config.min_samples_leaf,
        max_features=config.max_features,
        random_state=int(model_seed),
        n_jobs=config.n_jobs,
    )
    model.fit(train_x.to_numpy(dtype=float), values)
    return model

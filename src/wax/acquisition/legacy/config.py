from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


POLICY_NAMES = (
    'wax_contribution',
    'transport_marginal',
    'uncertainty',
    'random',
    'kcenter',
    'oracle_error',
)


def _tuple(values: Any, cast=str) -> tuple:
    if values is None:
        return ()
    return tuple(cast(value) for value in values)


@dataclass(frozen=True, slots=True)
class FilterConfig:
    task_ids: tuple[str, ...] = ()
    alloys: tuple[str, ...] = ()
    targets: tuple[str, ...] = ()
    folds: tuple[int, ...] = ()

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'FilterConfig':
        return cls(
            task_ids=_tuple(raw.get('task_ids')),
            alloys=_tuple(raw.get('alloys')),
            targets=_tuple(raw.get('targets')),
            folds=_tuple(raw.get('folds'), int),
        )


@dataclass(frozen=True, slots=True)
class PartitionConfig:
    pool_fraction: float = 0.5
    partition_seeds: tuple[int, ...] = (17,)
    randcv_fraction: float = 0.2
    randcv_seed: int = 314159

    def __post_init__(self) -> None:
        if not 0.0 < self.pool_fraction < 1.0:
            raise ValueError('pool_fraction must be strictly between 0 and 1')
        if not 0.0 < self.randcv_fraction < 1.0:
            raise ValueError('randcv_fraction must be strictly between 0 and 1')
        if not self.partition_seeds:
            raise ValueError('partition_seeds must not be empty')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'PartitionConfig':
        return cls(
            pool_fraction=float(raw.get('pool_fraction', 0.5)),
            partition_seeds=_tuple(raw.get('partition_seeds', [17]), int),
            randcv_fraction=float(raw.get('randcv_fraction', 0.2)),
            randcv_seed=int(raw.get('randcv_seed', 314159)),
        )


@dataclass(frozen=True, slots=True)
class BudgetConfig:
    fractions: tuple[float, ...] = (0.0, 0.05, 0.1, 0.2, 0.4)
    batch_size: int = 4
    selection_mode: str = 'anchors'
    fixed_counts: Mapping[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError('batch_size must be positive')
        if self.selection_mode not in {'anchors', 'sequential'}:
            raise ValueError('selection_mode must be anchors or sequential')
        if not self.fractions:
            raise ValueError('budget fractions must not be empty')
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in self.fractions):
            raise ValueError('budget fractions must be finite and between 0 and 1')
        if 0.0 not in self.fractions:
            raise ValueError('budget fractions must include zero')
        for task, counts in self.fixed_counts.items():
            if not task or not counts or counts[0] != 0 or any(value < 0 for value in counts):
                raise ValueError('fixed budget counts must be non-negative and start at zero')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'BudgetConfig':
        fixed = {
            str(task): tuple(int(value) for value in values)
            for task, values in dict(raw.get('fixed_counts', {})).items()
        }
        return cls(
            fractions=_tuple(raw.get('fractions', [0.0, 0.05, 0.1, 0.2, 0.4]), float),
            batch_size=int(raw.get('batch_size', 4)),
            selection_mode=str(raw.get('selection_mode', 'anchors')),
            fixed_counts=fixed,
        )


@dataclass(frozen=True, slots=True)
class SeedConfig:
    acquisition: tuple[int, ...] = (101,)
    random_acquisition: tuple[int, ...] = (101, 211, 307)
    model: tuple[int, ...] = (1001,)

    def __post_init__(self) -> None:
        if not self.acquisition or not self.random_acquisition or not self.model:
            raise ValueError('acquisition, random_acquisition, and model seed lists must not be empty')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'SeedConfig':
        return cls(
            acquisition=_tuple(raw.get('acquisition', [101]), int),
            random_acquisition=_tuple(raw.get('random_acquisition', [101, 211, 307]), int),
            model=_tuple(raw.get('model', [1001]), int),
        )


@dataclass(frozen=True, slots=True)
class ModelConfig:
    n_estimators: int = 128
    max_depth: int | None = None
    min_samples_leaf: int = 1
    max_features: float | str = 1.0
    n_jobs: int = 1

    def __post_init__(self) -> None:
        if self.n_estimators <= 0 or self.min_samples_leaf <= 0:
            raise ValueError('model tree and leaf counts must be positive')
        if self.max_depth is not None and self.max_depth <= 0:
            raise ValueError('max_depth must be positive when set')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'ModelConfig':
        depth = raw.get('max_depth')
        return cls(
            n_estimators=int(raw.get('n_estimators', 128)),
            max_depth=None if depth is None else int(depth),
            min_samples_leaf=int(raw.get('min_samples_leaf', 1)),
            max_features=raw.get('max_features', 1.0),
            n_jobs=int(raw.get('n_jobs', 1)),
        )


@dataclass(frozen=True, slots=True)
class WaxConfig:
    solver: str = 'exact'
    reg: float | None = None
    tol: float = 1e-8
    max_iter: int = 1_000_000

    def __post_init__(self) -> None:
        if self.solver not in {'exact', 'sinkhorn'}:
            raise ValueError('WaX solver must be exact or sinkhorn')
        if self.solver == 'sinkhorn' and (self.reg is None or self.reg <= 0):
            raise ValueError('positive reg is required for sinkhorn')
        if self.tol <= 0 or self.max_iter <= 0:
            raise ValueError('WaX tolerance and max_iter must be positive')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'WaxConfig':
        reg = raw.get('reg')
        return cls(
            solver=str(raw.get('solver', 'exact')),
            reg=None if reg is None else float(reg),
            tol=float(raw.get('tol', 1e-8)),
            max_iter=int(raw.get('max_iter', 1_000_000)),
        )


@dataclass(frozen=True, slots=True)
class PreprocessConfig:
    missing: str = 'median'
    variance_floor_abs: float = 0.0
    variance_floor_rel: float = 1e-8

    def __post_init__(self) -> None:
        if self.missing not in {'median', 'raise'}:
            raise ValueError('missing must be median or raise')
        if self.variance_floor_abs < 0 or self.variance_floor_rel < 0:
            raise ValueError('variance floors must be non-negative')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'PreprocessConfig':
        return cls(
            missing=str(raw.get('missing', 'median')),
            variance_floor_abs=float(raw.get('variance_floor_abs', 0.0)),
            variance_floor_rel=float(raw.get('variance_floor_rel', 1e-8)),
        )


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    resume: bool = True
    fail_fast: bool = False
    max_workers: int = 1

    def __post_init__(self) -> None:
        if self.max_workers <= 0:
            raise ValueError('runtime max_workers must be positive')

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> 'RuntimeConfig':
        return cls(
            resume=bool(raw.get('resume', True)),
            fail_fast=bool(raw.get('fail_fast', False)),
            max_workers=int(raw.get('max_workers', 1)),
        )


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    project_root: Path
    splits_root: Path
    output_root: Path
    run_name: str
    filters: FilterConfig
    partition: PartitionConfig
    budgets: BudgetConfig
    seeds: SeedConfig
    model: ModelConfig
    wax: WaxConfig
    preprocessing: PreprocessConfig
    runtime: RuntimeConfig
    policies: tuple[str, ...] = POLICY_NAMES
    schema_version: int = 2

    def __post_init__(self) -> None:
        if self.schema_version not in {1, 2}:
            raise ValueError('only acquisition config schema_version 1 or 2 is supported')
        if not self.run_name or any(character in self.run_name for character in '<>:/\\|?*'):
            raise ValueError('run_name must be a non-empty filesystem-safe name')
        if not self.policies:
            raise ValueError('policies must not be empty')
        unknown = sorted(set(self.policies).difference(POLICY_NAMES))
        if unknown:
            raise ValueError(f'unknown acquisition policies: {unknown}')
        if len(set(self.policies)) != len(self.policies):
            raise ValueError('policies must not contain duplicates')

    @property
    def output_dir(self) -> Path:
        return self.output_root / self.run_name

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key in ('project_root', 'splits_root', 'output_root'):
            payload[key] = str(payload[key])
        return payload

    @property
    def config_hash(self) -> str:
        serialized = json.dumps(
            self.as_dict(),
            sort_keys=True,
            separators=(',', ':'),
            allow_nan=False,
        )
        return hashlib.sha256(serialized.encode('utf-8')).hexdigest()

    @classmethod
    def from_mapping(
        cls,
        raw: Mapping[str, Any],
        *,
        base_dir: str | Path | None = None,
    ) -> 'ExperimentConfig':
        base = Path(base_dir or Path.cwd()).resolve()
        project = Path(raw.get('project_root', '.'))
        if not project.is_absolute():
            project = base / project
        project = project.resolve()
        splits = Path(raw.get('splits_root', 'output/ood_splits'))
        output = Path(raw.get('output_root', 'output/acquisition'))
        if not splits.is_absolute():
            splits = project / splits
        if not output.is_absolute():
            output = project / output
        return cls(
            project_root=project,
            splits_root=splits.resolve(),
            output_root=output.resolve(),
            run_name=str(raw.get('run_name', '')).strip(),
            filters=FilterConfig.from_mapping(dict(raw.get('filters', {}))),
            partition=PartitionConfig.from_mapping(dict(raw.get('partition', {}))),
            budgets=BudgetConfig.from_mapping(dict(raw.get('budgets', {}))),
            seeds=SeedConfig.from_mapping(dict(raw.get('seeds', {}))),
            model=ModelConfig.from_mapping(dict(raw.get('model', {}))),
            wax=WaxConfig.from_mapping(dict(raw.get('wax', {}))),
            preprocessing=PreprocessConfig.from_mapping(dict(raw.get('preprocessing', {}))),
            runtime=RuntimeConfig.from_mapping(dict(raw.get('runtime', {}))),
            policies=_tuple(raw.get('policies', POLICY_NAMES)),
            schema_version=int(raw.get('schema_version', 2)),
        )


def load_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).resolve()
    text = config_path.read_text(encoding='utf-8')
    if config_path.suffix.casefold() == '.json':
        raw = json.loads(text)
    else:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                'PyYAML is required for YAML configs; install the ood-tools extra'
            ) from exc
        raw = yaml.safe_load(text)
    if not isinstance(raw, Mapping):
        raise ValueError('acquisition config root must be a mapping')
    return ExperimentConfig.from_mapping(raw, base_dir=Path.cwd())

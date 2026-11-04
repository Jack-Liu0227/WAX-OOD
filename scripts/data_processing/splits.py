from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

import pandas as pd

from scripts.data_processing.config import OODSplitConfig
from scripts.data_processing.strategies.common import StrengthOODProcessorBase
from scripts.data_processing.strategies.extrapolation import StrengthExtrapolationDataProcessor
from scripts.data_processing.strategies.hybrid import (
    StrengthHybridExtrapolationLocoDataProcessor,
    StrengthHybridExtrapolationRandomCVDataProcessor,
    StrengthHybridExtrapolationSparseXClusterDataProcessor,
    StrengthHybridExtrapolationSparseXSingleDataProcessor,
    StrengthHybridExtrapolationSparseYClusterDataProcessor,
    StrengthHybridExtrapolationSparseYSingleDataProcessor,
)
from scripts.data_processing.strategies.loco import StrengthLocoDataProcessor
from scripts.data_processing.strategies.random_cv import StrengthRandomCVBaselineDataProcessor
from scripts.data_processing.strategies.sparse import (
    StrengthSparseXClusterDataProcessor,
    StrengthSparseXSingleDataProcessor,
    StrengthSparseYClusterDataProcessor,
    StrengthSparseYSingleDataProcessor,
)
from scripts.data_processing.types import PreparedFold, PreparedSplit

SplitResult = PreparedSplit | list[PreparedFold]


def split_ood(df: pd.DataFrame, config: OODSplitConfig) -> SplitResult:
    """Create an OOD partition without reading or writing project artifacts."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if config.target_col not in df.columns:
        raise ValueError(f"split target column '{config.target_col}' not found in dataset")
    processor = create_ood_processor(
        split_strategy=config.strategy,
        input_file="",
        random_state=config.random_state,
        processing_cols=list(config.processing_cols),
    )
    working = df.copy()
    if config.feature_columns:
        working.attrs["feature_columns"] = tuple(config.feature_columns)
        working.attrs["feature_roles"] = dict(config.feature_roles)
    working.attrs["x_space_backend"] = config.x_space_backend
    working.attrs["x_space_params"] = dict(config.x_space_params)
    result = processor.prepare(working, config.target_col, **config.processor_kwargs())
    validate_split_result(df, config, result)
    return result


def _valid_source(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    source = df.copy()
    source[target_col] = pd.to_numeric(source[target_col], errors="coerce")
    return source.dropna(subset=[target_col]).reset_index(drop=True)


def _row_counter(frame: pd.DataFrame) -> Counter[int]:
    normalized = frame.reset_index(drop=True)
    hashes = pd.util.hash_pandas_object(normalized, index=False).astype("uint64").tolist()
    return Counter(int(value) for value in hashes)


def _identity_values(frame: pd.DataFrame) -> list[object] | None:
    if "ID" not in frame.columns:
        return None
    values = frame["ID"].tolist()
    if len(values) != len(set(values)):
        raise ValueError("ID values must be unique for strict OOD partition validation")
    return values


def _assert_partition(source: pd.DataFrame, split: PreparedSplit) -> None:
    if split.train_df.empty:
        raise ValueError("OOD split produced an empty train set")
    if split.test_df.empty:
        raise ValueError("OOD split produced an empty test set")
    if list(split.train_df.columns) != list(source.columns):
        raise ValueError("train columns do not match the valid source dataset")
    if list(split.test_df.columns) != list(source.columns):
        raise ValueError("test columns do not match the valid source dataset")
    if len(split.train_df) + len(split.test_df) != len(source):
        raise ValueError("train/test row counts do not cover the valid source dataset")
    source_ids = _identity_values(source)
    train_ids = _identity_values(split.train_df)
    test_ids = _identity_values(split.test_df)
    if source_ids is not None and train_ids is not None and (test_ids is not None):
        train_set = set(train_ids)
        test_set = set(test_ids)
        if train_set.intersection(test_set):
            raise ValueError("train and test IDs overlap")
        if train_set.union(test_set) != set(source_ids):
            raise ValueError("train and test IDs do not cover the valid source dataset")
    elif _row_counter(
        pd.concat([split.train_df, split.test_df], ignore_index=True)
    ) != _row_counter(source):
        raise ValueError("train and test rows do not form a complete source partition")


def _assert_hybrid_test_sets(split: PreparedSplit) -> None:
    expected_names = {"test_extrapolation_high20", "test_inner_ood"}
    if set(split.test_sets) != expected_names:
        raise ValueError(f"hybrid split must expose test sets {sorted(expected_names)}")
    outer = split.test_sets["test_extrapolation_high20"]
    inner = split.test_sets["test_inner_ood"]
    outer_ids = _identity_values(outer)
    inner_ids = _identity_values(inner)
    combined_ids = _identity_values(split.test_df)
    if outer_ids is not None and inner_ids is not None and (combined_ids is not None):
        if set(outer_ids).intersection(inner_ids):
            raise ValueError("hybrid outer and inner test IDs overlap")
        if set(outer_ids).union(inner_ids) != set(combined_ids):
            raise ValueError("hybrid test sets do not reproduce the combined test set")
    elif _row_counter(pd.concat([outer, inner], ignore_index=True)) != _row_counter(split.test_df):
        raise ValueError("hybrid test sets do not reproduce the combined test rows")


def _assert_fold_coverage(
    source: pd.DataFrame, strategy: str, folds: Sequence[PreparedFold]
) -> None:
    fold_indices = [fold.fold_index for fold in folds]
    if fold_indices != list(range(len(folds))):
        raise ValueError("fold indices must be contiguous and start at zero")
    if strategy in {"loco", "random_cv_baseline"}:
        test_frames = [fold.split.test_df for fold in folds]
    elif strategy in {"hybrid_extrapolation_loco", "hybrid_extrapolation_random_cv"}:
        test_frames = [fold.split.test_sets["test_inner_ood"] for fold in folds]
        outer_sets = [
            set(_identity_values(fold.split.test_sets["test_extrapolation_high20"]) or [])
            for fold in folds
        ]
        if outer_sets and any(ids != outer_sets[0] for ids in outer_sets[1:]):
            raise ValueError("hybrid folds must share the same outer extrapolation test set")
        source_ids = set(_identity_values(source) or [])
        expected_inner_ids = source_ids.difference(outer_sets[0]) if source_ids else set()
        if expected_inner_ids:
            actual_inner_ids = [
                value for frame in test_frames for value in _identity_values(frame) or []
            ]
            if Counter(actual_inner_ids) != Counter(expected_inner_ids):
                raise ValueError("hybrid inner folds must cover each non-outer row exactly once")
            return
    else:
        return
    source_ids = _identity_values(source)
    if source_ids is not None:
        actual_ids = [value for frame in test_frames for value in _identity_values(frame) or []]
        if Counter(actual_ids) != Counter(source_ids):
            raise ValueError("fold test sets must cover each valid source row exactly once")


def validate_split_result(
    source_df: pd.DataFrame, config: OODSplitConfig, result: SplitResult
) -> None:
    """Enforce invariants that are intrinsic to correct split construction."""
    source = _valid_source(source_df, config.target_col)
    splits: Iterable[PreparedSplit]
    if isinstance(result, list):
        if not result:
            raise ValueError("multi-fold OOD strategy produced no folds")
        splits = [fold.split for fold in result]
        _assert_fold_coverage(source, config.strategy, result)
    else:
        splits = [result]
    for split in splits:
        _assert_partition(source, split)
        if config.strategy.startswith("hybrid_extrapolation_"):
            _assert_hybrid_test_sets(split)


PROCESSOR_REGISTRY: dict[str, type[StrengthOODProcessorBase]] = {
    "target_extrapolation": StrengthExtrapolationDataProcessor,
    "sparse_x_single": StrengthSparseXSingleDataProcessor,
    "sparse_y_single": StrengthSparseYSingleDataProcessor,
    "sparse_x_cluster": StrengthSparseXClusterDataProcessor,
    "sparse_y_cluster": StrengthSparseYClusterDataProcessor,
    "loco": StrengthLocoDataProcessor,
    "random_cv_baseline": StrengthRandomCVBaselineDataProcessor,
    "hybrid_extrapolation_sparse_x_single": StrengthHybridExtrapolationSparseXSingleDataProcessor,
    "hybrid_extrapolation_sparse_y_single": StrengthHybridExtrapolationSparseYSingleDataProcessor,
    "hybrid_extrapolation_sparse_x_cluster": StrengthHybridExtrapolationSparseXClusterDataProcessor,
    "hybrid_extrapolation_sparse_y_cluster": StrengthHybridExtrapolationSparseYClusterDataProcessor,
    "hybrid_extrapolation_loco": StrengthHybridExtrapolationLocoDataProcessor,
    "hybrid_extrapolation_random_cv": StrengthHybridExtrapolationRandomCVDataProcessor,
}


def create_ood_processor(
    split_strategy: str,
    input_file: str,
    random_state: int = 42,
    processing_cols: list[str] | None = None,
) -> StrengthOODProcessorBase:
    if split_strategy not in PROCESSOR_REGISTRY:
        raise ValueError(
            f"Unsupported split_strategy '{split_strategy}'. Supported strategies: {', '.join(PROCESSOR_REGISTRY.keys())}"
        )
    processor_cls = PROCESSOR_REGISTRY[split_strategy]
    return processor_cls(
        input_file=input_file, random_state=random_state, processing_cols=processing_cols
    )


def get_supported_split_strategies() -> list[str]:
    return list(PROCESSOR_REGISTRY.keys())


def get_processor_registry() -> dict[str, type[StrengthOODProcessorBase]]:
    return PROCESSOR_REGISTRY.copy()

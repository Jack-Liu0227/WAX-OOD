from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from scripts._shared.specs import BASELINE_METHOD, EXCLUDED_TASKS, method_rank, task_rank
from wax import AttributionConfig, OTConfig, PreprocessConfig, WaxPipeline
from wax.attribution import DenseMemoryError, estimate_dense_bytes
from wax.ot import solve_transport
from wax.preprocessing import prepare_inputs

TARGET_COLUMN = "__severity_target__"


@dataclass(frozen=True, slots=True)
class WSettings:
    """Transport settings for X; Y/Z use fixed exact historical definitions."""

    p: float = 1.0
    q: float = 2.0
    solver: str = "exact"
    reg: float | None = None
    scaler: str = "standard"
    device: str = "cpu"
    fit_scope: str = "joint"
    y_fit_scope: str = "train"
    variance_floor_abs: float = 0.0
    variance_floor_rel: float = 0.0
    attribution_mode: str = "gradient"
    max_dense_bytes: int = 1 << 30
    max_iter: int = 1000000

    def __post_init__(self) -> None:
        if self.fit_scope not in {"joint", "train"}:
            raise ValueError("fit_scope must be 'joint' or 'train'")
        if self.y_fit_scope not in {"joint", "train"}:
            raise ValueError("y_fit_scope must be 'joint' or 'train'")
        if self.attribution_mode not in {"gradient", "coupling_conditioned"}:
            raise ValueError("unsupported attribution_mode")
        if self.attribution_mode == "coupling_conditioned" and (
            not math.isclose(float(self.p), 1.0) or not math.isclose(float(self.q), 2.0)
        ):
            raise ValueError("coupling_conditioned attribution requires p=1 and q=2")
        if int(self.max_dense_bytes) <= 0:
            raise ValueError("max_dense_bytes must be positive")
        if int(self.max_iter) <= 0:
            raise ValueError("max_iter must be positive")

    def as_dict(self) -> dict[str, object]:
        return {
            "p": self.p,
            "q": self.q,
            "solver": self.solver,
            "reg": self.reg,
            "scaler": self.scaler,
            "weights": "uniform",
            "imputer": f"{self.fit_scope}_median",
            "fit_scope": self.fit_scope,
            "y_fit_scope": self.y_fit_scope,
            "variance_floor_abs": self.variance_floor_abs,
            "variance_floor_rel": self.variance_floor_rel,
            "attribution_mode": self.attribution_mode,
            "max_dense_bytes": int(self.max_dense_bytes),
            "max_iter": int(self.max_iter),
            "y_standardization": "train_sample_std_ddof1"
            if self.y_fit_scope == "train"
            else "joint_population_std_ddof0",
            "y_transport": {"p": 1.0, "q": 2.0, "solver": "exact", "weights": "uniform"},
        }


@dataclass(frozen=True, slots=True)
class SplitDistance:
    """One split's distance in one space plus the sizes that produced it."""

    space: str
    distance: float
    train_n: int
    test_n: int
    dimension: int
    feature_relevance: pd.Series | None = None
    source_relevance: pd.Series | None = None
    target_relevance: pd.Series | None = None
    pair_relevance: np.ndarray | None = None
    coupling: np.ndarray | None = None
    preprocess_metadata: dict[str, object] | None = None


def _numeric_frame(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> pd.DataFrame:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"{label} is missing columns: {missing}")
    return frame.loc[:, list(columns)].apply(pd.to_numeric, errors="coerce")


def joint_median_imputed(
    train: pd.DataFrame, test: pd.DataFrame, columns: tuple[str, ...]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill NaNs with medians taken over train and test together."""
    train_values = _numeric_frame(train, columns, "train")
    test_values = _numeric_frame(test, columns, "test")
    medians = pd.concat([train_values, test_values], ignore_index=True).median(axis=0, skipna=True)
    empty = medians[medians.isna()].index.tolist()
    if empty:
        raise ValueError(f"columns contain no finite values: {empty}")
    return (train_values.fillna(medians), test_values.fillna(medians))


def _pipeline(settings: WSettings) -> WaxPipeline:
    return WaxPipeline(
        preprocess=PreprocessConfig(
            scaler=settings.scaler,
            missing="median",
            fit_scope=settings.fit_scope,
            variance_floor_abs=settings.variance_floor_abs,
            variance_floor_rel=settings.variance_floor_rel,
        ),
        ot=OTConfig(
            solver=settings.solver,
            p=settings.p,
            q=settings.q,
            reg=settings.reg,
            max_iter=settings.max_iter,
        ),
        attribution=AttributionConfig(
            mode=settings.attribution_mode, max_dense_bytes=int(settings.max_dense_bytes)
        ),
        device=settings.device,
    )


def _transport_only(
    train_values: pd.DataFrame,
    test_values: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    preprocess: PreprocessConfig,
    ot_config: OTConfig,
    device: str,
    max_dense_bytes: int,
) -> tuple[float, dict[str, object]]:
    """Compute a distance without allocating feature/pair attribution outputs."""
    prepared = prepare_inputs(train_values, test_values, feature_cols=columns, config=preprocess)
    estimated = estimate_dense_bytes(
        prepared.source.shape[0],
        prepared.target.shape[0],
        prepared.source.shape[1],
        mode="transport_only",
    )
    if estimated > max_dense_bytes:
        raise DenseMemoryError(
            f"exact transport working set is estimated at {estimated / 2**30:.2f} GiB, above max_dense_bytes={max_dense_bytes / 2**30:.2f} GiB"
        )
    result = solve_transport(
        prepared.source,
        prepared.target,
        prepared.source_weights,
        prepared.target_weights,
        ot_config,
        device="cpu" if ot_config.solver == "exact" else device,
    )
    return (float(result.distance), dict(prepared.preprocess_metadata))


def _analyze(
    train_values: pd.DataFrame,
    test_values: pd.DataFrame,
    columns: tuple[str, ...],
    space: str,
    settings: WSettings,
    *,
    keep_feature_relevance: bool,
) -> SplitDistance:
    if train_values.empty or test_values.empty:
        raise ValueError(f"{space} needs at least one train and one test row")
    if not keep_feature_relevance:
        distance, preprocess_metadata = _transport_only(
            train_values,
            test_values,
            columns,
            preprocess=PreprocessConfig(
                scaler=settings.scaler,
                missing="median",
                fit_scope=settings.fit_scope,
                variance_floor_abs=settings.variance_floor_abs,
                variance_floor_rel=settings.variance_floor_rel,
            ),
            ot_config=OTConfig(
                solver=settings.solver,
                p=settings.p,
                q=settings.q,
                reg=settings.reg,
                max_iter=settings.max_iter,
            ),
            device=settings.device,
            max_dense_bytes=settings.max_dense_bytes,
        )
        return SplitDistance(
            space=space,
            distance=distance,
            train_n=len(train_values),
            test_n=len(test_values),
            dimension=len(columns),
            preprocess_metadata=preprocess_metadata,
        )
    result = _pipeline(settings).analyze(train_values, test_values, feature_cols=columns)
    return SplitDistance(
        space=space,
        distance=float(result.distance),
        train_n=len(train_values),
        test_n=len(test_values),
        dimension=len(columns),
        feature_relevance=result.feature_relevance.copy() if keep_feature_relevance else None,
        source_relevance=result.source_relevance.copy() if keep_feature_relevance else None,
        target_relevance=result.target_relevance.copy() if keep_feature_relevance else None,
        pair_relevance=result.pair_relevance.copy() if keep_feature_relevance else None,
        coupling=result.coupling.copy() if keep_feature_relevance else None,
        preprocess_metadata=result.metadata.get("preprocess"),
    )


def x_space_distance(
    train: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: tuple[str, ...],
    settings: WSettings | None = None,
    *,
    keep_feature_relevance: bool = False,
) -> SplitDistance:
    """W between train and test over the native (non-reduced) feature columns."""
    if not feature_columns:
        raise ValueError("feature_columns must not be empty")
    settings = settings or WSettings()
    train_values = _numeric_frame(train, feature_columns, "train")
    test_values = _numeric_frame(test, feature_columns, "test")
    return _analyze(
        train_values,
        test_values,
        feature_columns,
        "X-space",
        settings,
        keep_feature_relevance=keep_feature_relevance,
    )


def y_space_distance(
    train: pd.DataFrame, test: pd.DataFrame, target_column: str, settings: WSettings | None = None
) -> SplitDistance:
    """Wy after train-reference or explicitly requested legacy joint scaling."""
    settings = settings or WSettings()
    train_values = _numeric_frame(train, (target_column,), "train")
    test_values = _numeric_frame(test, (target_column,), "test")
    if len(train_values) < 2:
        raise ValueError("Y-space training standardization needs at least two rows")
    train_array = train_values.to_numpy(dtype=float)
    test_array = test_values.to_numpy(dtype=float)
    if not np.isfinite(train_array).all() or not np.isfinite(test_array).all():
        raise ValueError("Y-space target contains missing or non-finite values")
    if settings.y_fit_scope == "train":
        mean = float(train_array.mean())
        scale = float(train_array.std(ddof=1))
        scale_error = "Y-space training target has zero or invalid sample standard deviation"
    else:
        combined = np.vstack([train_array, test_array])
        mean = float(combined.mean())
        scale = float(combined.std(ddof=0))
        scale_error = "Y-space joint target has zero or invalid standard deviation"
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(scale_error)
    renamed = (TARGET_COLUMN,)
    train_scaled = pd.DataFrame((train_array - mean) / scale, columns=list(renamed))
    test_scaled = pd.DataFrame((test_array - mean) / scale, columns=list(renamed))
    distance, _ = _transport_only(
        train_scaled,
        test_scaled,
        renamed,
        preprocess=PreprocessConfig(scaler="none", missing="raise"),
        ot_config=OTConfig(solver="exact", p=1.0, q=2.0, max_iter=settings.max_iter),
        device=settings.device,
        max_dense_bytes=settings.max_dense_bytes,
    )
    return SplitDistance(
        space="Y-space",
        distance=distance,
        train_n=len(train_scaled),
        test_n=len(test_scaled),
        dimension=1,
        feature_relevance=None,
    )


def split_distances(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    feature_columns: tuple[str, ...],
    target_column: str,
    settings: WSettings | None = None,
    keep_feature_relevance: bool = False,
) -> dict[str, SplitDistance]:
    """Return X/Y distances for one train/test split."""
    settings = settings or WSettings()
    distances = {
        "X-space": x_space_distance(
            train, test, feature_columns, settings, keep_feature_relevance=keep_feature_relevance
        ),
        "Y-space": y_space_distance(train, test, target_column, settings),
    }
    return distances


def weighted_fold_mean(distances: pd.Series, test_counts: pd.Series) -> float:
    """Average per-fold distances with test-set sizes as weights."""
    values = pd.to_numeric(distances, errors="coerce").to_numpy(dtype=float)
    weights = pd.to_numeric(test_counts, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    return float(np.average(values[valid], weights=weights[valid]))


SPLIT_COLUMNS: tuple[str, ...] = (
    "task_key",
    "task_id",
    "alloy",
    "dataset",
    "target",
    "strategy",
    "method_short",
    "fold",
    "space",
    "split_w",
    "train_n",
    "test_n",
    "dimension",
    "representation_id",
    "representation_kind",
    "embedding_model",
    "status",
    "error",
)
SUMMARY_COLUMNS: tuple[str, ...] = (
    "task_key",
    "task_id",
    "alloy",
    "dataset",
    "target",
    "method_short",
    "representation_id",
    "representation_kind",
    "embedding_model",
    "Wy",
    "Wx",
    "Wy_random",
    "Wx_random",
    "Ry",
    "Rx",
    "n_folds_y",
    "n_folds_x",
    "test_n_y",
    "test_n_x",
)
_GROUP_KEYS: tuple[str, ...] = (
    "task_key",
    "task_id",
    "alloy",
    "dataset",
    "target",
    "method_short",
    "representation_id",
    "representation_kind",
    "embedding_model",
)


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def aggregate_folds(split_table: pd.DataFrame) -> pd.DataFrame:
    """Collapse per-fold split distances into one test-size-weighted W per space."""
    split_table = split_table.copy()
    defaults = {
        "representation_id": "native",
        "representation_kind": "native",
        "embedding_model": "none",
        "status": "ok",
        "error": None,
    }
    for column, value in defaults.items():
        if column not in split_table.columns:
            split_table[column] = value
    split_table["embedding_model"] = (
        split_table["embedding_model"]
        .astype("string")
        .fillna("none")
        .replace("", "none")
        .astype(object)
    )
    _require_columns(split_table, SPLIT_COLUMNS, "split table")
    if split_table.empty:
        return pd.DataFrame(columns=[*_GROUP_KEYS, "space", "split_w_mean", "n_folds", "test_n"])
    work = split_table[split_table["status"].astype(str).eq("ok")].copy()
    work["split_w"] = pd.to_numeric(work["split_w"], errors="coerce")
    work["test_n"] = pd.to_numeric(work["test_n"], errors="coerce")
    work = work[work["split_w"].notna() & work["test_n"].gt(0)].copy()
    if work.empty:
        return pd.DataFrame(columns=[*_GROUP_KEYS, "space", "split_w_mean", "n_folds", "test_n"])
    records: list[dict[str, object]] = []
    for keys, group in work.groupby([*_GROUP_KEYS, "space"], dropna=False, sort=False):
        records.append(
            {
                **dict(zip([*_GROUP_KEYS, "space"], keys)),
                "split_w_mean": weighted_fold_mean(group["split_w"], group["test_n"]),
                "n_folds": int(group["fold"].nunique()),
                "test_n": int(group["test_n"].sum()),
            }
        )
    return pd.DataFrame.from_records(records)


def build_severity_summary(split_table: pd.DataFrame) -> pd.DataFrame:
    """Pivot distances and divide each available space by its RandCV baseline."""
    folded = aggregate_folds(split_table)
    if folded.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    pivot = folded.pivot_table(
        index=list(_GROUP_KEYS),
        columns="space",
        values=["split_w_mean", "n_folds", "test_n"],
        aggfunc="first",
    )
    pivot.columns = [f"{metric}__{space}" for metric, space in pivot.columns]
    result = pivot.reset_index().rename(
        columns={
            "split_w_mean__Y-space": "Wy",
            "split_w_mean__X-space": "Wx",
            "n_folds__Y-space": "n_folds_y",
            "n_folds__X-space": "n_folds_x",
            "test_n__Y-space": "test_n_y",
            "test_n__X-space": "test_n_x",
        }
    )
    for column in (
        "Wy",
        "Wx",
        "n_folds_y",
        "n_folds_x",
        "test_n_y",
        "test_n_x",
    ):
        if column not in result.columns:
            result[column] = np.nan
    result = result[result["Wy"].notna() & result["Wx"].notna()].copy()
    if result.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)
    baseline_keys = ["task_key", "representation_id", "representation_kind", "embedding_model"]
    baseline = (
        result[result["method_short"].eq(BASELINE_METHOD)][[*baseline_keys, "Wy", "Wx"]]
        .rename(columns={"Wy": "Wy_random", "Wx": "Wx_random"})
        .drop_duplicates(baseline_keys, keep="first")
    )
    result = result.merge(baseline, on=baseline_keys, how="left")
    valid = result["Wy_random"].gt(0) & result["Wx_random"].gt(0)
    dropped = result[~valid]
    if not dropped.empty:
        missing = sorted(dropped["task_id"].astype(str).unique())
        raise ValueError(f"tasks without a positive {BASELINE_METHOD} baseline: {missing}")
    result["Ry"] = result["Wy"] / result["Wy_random"]
    result["Rx"] = result["Wx"] / result["Wx_random"]
    for column in ("n_folds_y", "n_folds_x", "test_n_y", "test_n_x"):
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0).astype(int)
    return order_rows(result[list(SUMMARY_COLUMNS)])


def order_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort by the figure's task order, then protocol order."""
    if frame.empty:
        return frame.reset_index(drop=True)
    work = frame.copy()
    work["_task_rank"] = work["task_id"].map(task_rank)
    work["_method_rank"] = work["method_short"].map(method_rank)
    work = work.sort_values(
        ["_task_rank", "task_id", "_method_rank", "method_short"], kind="stable"
    )
    return work.drop(columns=["_task_rank", "_method_rank"]).reset_index(drop=True)


def plottable_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Drop excluded tasks and non-positive ratios, then apply the figure order."""
    if summary.empty:
        return summary.copy()
    _require_columns(summary, ("task_id", "method_short", "Ry", "Rx"), "severity summary")
    work = summary[~summary["task_id"].astype(str).isin(EXCLUDED_TASKS)].copy()
    work["Ry"] = pd.to_numeric(work["Ry"], errors="coerce")
    work["Rx"] = pd.to_numeric(work["Rx"], errors="coerce")
    work = work[work["Ry"].gt(0) & work["Rx"].gt(0)].copy()
    return order_rows(work)



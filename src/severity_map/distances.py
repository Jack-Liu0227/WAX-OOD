"""Per-split Wasserstein distances in representation X, target Y, and projected Z.

Both distances come from the same :class:`wax.WaxPipeline` exact-OT code path, so
``Wx`` and ``Wy`` differ only in which columns enter the transport problem:

``Wx``
    all high-dimensional representation columns of the split.  ``fit_scope``
    selects legacy joint preprocessing or formal training-reference fitting.
``Wy``
    the single target column, standardized with the training mean and sample
    standard deviation (``ddof=1``), matching the current BERT_ML project.

Y and Z use training-reference standardization and exact OT.  This makes the
formal profile directly interpretable as deviation from the training domain.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from wax import AttributionConfig, OTConfig, PreprocessConfig, WaxPipeline
from wax.attribution import DenseMemoryError, estimate_dense_bytes
from wax.ot import solve_transport
from wax.preprocessing import prepare_inputs

from .zspace import Z_COLUMNS, ZSpaceModel, align_z_coordinates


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
    max_iter: int = 1_000_000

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
            "y_standardization": (
                "train_sample_std_ddof1"
                if self.y_fit_scope == "train"
                else "joint_population_std_ddof0"
            ),
            "y_transport": {"p": 1.0, "q": 2.0, "solver": "exact", "weights": "uniform"},
            "z_standardization": "train_sample_std_ddof1_per_coordinate",
            "z_transport": {"p": 1.0, "q": 2.0, "solver": "exact", "weights": "uniform"},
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
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill NaNs with medians taken over train and test together."""

    train_values = _numeric_frame(train, columns, "train")
    test_values = _numeric_frame(test, columns, "test")
    medians = pd.concat([train_values, test_values], ignore_index=True).median(axis=0, skipna=True)
    empty = medians[medians.isna()].index.tolist()
    if empty:
        raise ValueError(f"columns contain no finite values: {empty}")
    return train_values.fillna(medians), test_values.fillna(medians)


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
            mode=settings.attribution_mode,
            max_dense_bytes=int(settings.max_dense_bytes),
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

    prepared = prepare_inputs(
        train_values,
        test_values,
        feature_cols=columns,
        config=preprocess,
    )
    estimated = estimate_dense_bytes(
        prepared.source.shape[0],
        prepared.target.shape[0],
        prepared.source.shape[1],
        mode="transport_only",
    )
    if estimated > max_dense_bytes:
        raise DenseMemoryError(
            f"exact transport working set is estimated at {estimated / 2**30:.2f} GiB, "
            f"above max_dense_bytes={max_dense_bytes / 2**30:.2f} GiB"
        )
    result = solve_transport(
        prepared.source,
        prepared.target,
        prepared.source_weights,
        prepared.target_weights,
        ot_config,
        device="cpu" if ot_config.solver == "exact" else device,
    )
    return float(result.distance), dict(prepared.preprocess_metadata)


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
    train: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str,
    settings: WSettings | None = None,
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


def _training_standardized_z(
    train_coordinates: pd.DataFrame,
    test_coordinates: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize Z coordinates with train-only sample statistics (ddof=1)."""

    if len(train_coordinates) < 2:
        raise ValueError("Z-space training standardization needs at least two rows")
    train_values = train_coordinates.to_numpy(dtype=float)
    test_values = test_coordinates.to_numpy(dtype=float)
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0, ddof=1)
    if not np.isfinite(mean).all() or not np.isfinite(scale).all():
        raise ValueError("Z-space coordinates contain non-finite training statistics")
    # A constant coordinate contributes zero transport cost.  Keeping scale=1
    # makes that definition explicit and avoids NaNs from a zero sample std.
    scale = np.where(scale > 0.0, scale, 1.0)
    train_scaled = (train_values - mean) / scale
    test_scaled = (test_values - mean) / scale
    return (
        pd.DataFrame(train_scaled, columns=list(Z_COLUMNS), index=train_coordinates.index),
        pd.DataFrame(test_scaled, columns=list(Z_COLUMNS), index=test_coordinates.index),
    )


def z_space_distance(
    train: pd.DataFrame,
    test: pd.DataFrame,
    model: ZSpaceModel,
    settings: WSettings | None = None,
) -> SplitDistance:
    """Compute historical Wz from fixed model coordinates and exact OT.

    The transport definition is deliberately independent of the joint X/Y
    scaler: it is always uniform-mass exact OT with ``p=1`` and Euclidean
    ``q=2`` after train-only sample standardization.
    """

    if train.empty or test.empty:
        raise ValueError("Z-space needs at least one train and one test row")
    train_coords = model.coordinates_for(train, label="train")
    test_coords = model.coordinates_for(test, label="test")
    train_scaled, test_scaled = _training_standardized_z(train_coords, test_coords)
    resolved = settings or WSettings()
    distance, _ = _transport_only(
        train_scaled,
        test_scaled,
        Z_COLUMNS,
        preprocess=PreprocessConfig(scaler="none", missing="raise"),
        ot_config=OTConfig(solver="exact", p=1.0, q=2.0, max_iter=resolved.max_iter),
        device=resolved.device,
        max_dense_bytes=resolved.max_dense_bytes,
    )
    return SplitDistance(
        space="Z-space",
        distance=distance,
        train_n=len(train_scaled),
        test_n=len(test_scaled),
        dimension=2,
        feature_relevance=None,
    )


def z_space_distance_from_coordinates(
    train: pd.DataFrame,
    test: pd.DataFrame,
    coordinates: pd.DataFrame,
    settings: WSettings | None = None,
) -> SplitDistance:
    """Compute Wz from a representation backend's cached two-dimensional coordinates."""

    renamed = coordinates.rename(
        columns={"projection_x": Z_COLUMNS[0], "projection_y": Z_COLUMNS[1]}
    )
    train_coords = align_z_coordinates(train, renamed, label="train")
    test_coords = align_z_coordinates(test, renamed, label="test")
    train_scaled, test_scaled = _training_standardized_z(train_coords, test_coords)
    settings = settings or WSettings()
    distance, _ = _transport_only(
        train_scaled,
        test_scaled,
        Z_COLUMNS,
        preprocess=PreprocessConfig(scaler="none", missing="raise"),
        ot_config=OTConfig(solver="exact", p=1.0, q=2.0, max_iter=settings.max_iter),
        device=settings.device,
        max_dense_bytes=settings.max_dense_bytes,
    )
    return SplitDistance(
        space="Z-space",
        distance=distance,
        train_n=len(train_scaled),
        test_n=len(test_scaled),
        dimension=2,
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
    z_model: ZSpaceModel | None = None,
    z_coordinates: pd.DataFrame | None = None,
) -> dict[str, SplitDistance]:
    """Return X/Y distances and, when supplied, the fixed-model Z distance."""

    settings = settings or WSettings()
    distances = {
        "X-space": x_space_distance(
            train,
            test,
            feature_columns,
            settings,
            keep_feature_relevance=keep_feature_relevance,
        ),
        "Y-space": y_space_distance(train, test, target_column, settings),
    }
    if z_model is not None:
        distances["Z-space"] = z_space_distance(train, test, z_model, settings)
    elif z_coordinates is not None:
        distances["Z-space"] = z_space_distance_from_coordinates(
            train, test, z_coordinates, settings
        )
    return distances


def weighted_fold_mean(distances: pd.Series, test_counts: pd.Series) -> float:
    """Average per-fold distances with test-set sizes as weights."""

    values = pd.to_numeric(distances, errors="coerce").to_numpy(dtype=float)
    weights = pd.to_numeric(test_counts, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return float("nan")
    return float(np.average(values[valid], weights=weights[valid]))

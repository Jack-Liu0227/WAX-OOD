from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.model_selection import KFold
from sklearn.neighbors import KernelDensity
from sklearn.preprocessing import StandardScaler

from scripts.data_processing.types import (
    DensityContext,
    PreparedFold,
    PreparedSplit,
    TraceArtifacts,
    XSpaceContext,
)

ID_LIKE_PATTERN = re.compile("^(id|__row_id__|.*_id)$", re.IGNORECASE)
HELPER_COLUMNS = {"__row_id__", "__original_order__", "__source_index__"}
METADATA_COLUMNS = {"reference_id", "references", "number", "dois"}
PERFORMANCE_COLUMNS = {"El(%)", "UTS(MPa)", "YS(MPa)", "yield strength"}
COMPOSITION_SUFFIXES = ("(wt%)", "(at%)")
PROCESS_REGEXES = (re.compile("^st\\d+$", re.IGNORECASE), re.compile("^time\\d+$", re.IGNORECASE))
PROCESS_KEYWORDS = (
    "temp",
    "temperature",
    "time",
    "aging",
    "ageing",
    "anneal",
    "solution",
    "deformation",
    "recrystalize",
    "recrystallize",
    "thermo-mechanical",
)
X_SPACE_FEATURE_POLICY = "composition_plus_numeric_processing"


class StrengthOODProcessorBase:
    split_strategy = ""
    train_label = "train"
    test_label = "test"

    def __init__(
        self, input_file: str, random_state: int = 42, processing_cols: Sequence[str] | None = None
    ) -> None:
        self.input_file = input_file
        self.random_state = random_state
        self.processing_cols = list(processing_cols or [])

    def load_data(self) -> pd.DataFrame:
        return pd.read_csv(self.input_file)

    def prepare(
        self, df: pd.DataFrame, target_col: str, **kwargs: Any
    ) -> PreparedSplit | list[PreparedFold]:
        raise NotImplementedError

    def _prepare_work_df(self, df: pd.DataFrame, target_col: str) -> pd.DataFrame:
        return prepare_work_dataframe(df, target_col)


def _to_python_scalar(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_ready(value.tolist())
    if isinstance(value, pd.DataFrame):
        return json_ready(value.to_dict(orient="records"))
    if isinstance(value, pd.Series):
        return json_ready(value.to_dict())
    return _to_python_scalar(value)


def ensure_positive_int(name: str, value: int) -> int:
    if int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def resolve_test_cap(total_rows: int, test_ratio: float) -> int:
    if not 0 < test_ratio < 1:
        raise ValueError("test_size must be between 0 and 1")
    requested = round(total_rows * float(test_ratio))
    return max(1, min(requested, total_rows - 1))


def prepare_work_dataframe(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    if target_col not in df.columns:
        raise ValueError(f"split target column '{target_col}' not found in dataset")
    work_df = df.copy()
    work_df.attrs.update(df.attrs)
    work_df["__source_index__"] = np.arange(len(work_df), dtype=int)
    work_df[target_col] = pd.to_numeric(work_df[target_col], errors="coerce")
    work_df = work_df.dropna(subset=[target_col]).reset_index(drop=True)
    if len(work_df) < 2:
        raise ValueError("at least two valid rows are required for OOD splitting")
    work_df["__row_id__"] = np.arange(len(work_df), dtype=int)
    work_df["__original_order__"] = np.arange(len(work_df), dtype=int)
    return work_df


def drop_helper_columns(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[col for col in df.columns if col in HELPER_COLUMNS], errors="ignore")


def resolve_split_labels(
    split_strategy: str, extrapolation_side: str | None = None
) -> tuple[str, str]:
    if split_strategy == "target_extrapolation":
        if extrapolation_side == "high_to_low":
            return ("train_high", "test_low")
        return ("train_low", "test_high")
    if split_strategy == "sparse_x_single":
        return ("train_inlier", "test_sparse_x_single")
    if split_strategy == "sparse_y_single":
        return ("train_inlier", "test_sparse_y_single")
    if split_strategy == "sparse_x_cluster":
        return ("train_inlier", "test_sparse_x_cluster")
    if split_strategy == "sparse_y_cluster":
        return ("train_inlier", "test_sparse_y_cluster")
    if split_strategy == "loco":
        return ("train", "test")
    if split_strategy == "random_cv_baseline":
        return ("train", "test")
    if split_strategy.startswith("hybrid_extrapolation_"):
        return ("train", "test_hybrid_combined")
    return ("train", "test")


def _build_summary(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str,
    split_strategy: str,
    train_label: str,
    test_label: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    train_target = pd.to_numeric(train_df[target_col], errors="coerce")
    test_target = pd.to_numeric(test_df[target_col], errors="coerce")
    total_size = len(train_df) + len(test_df)
    summary: dict[str, Any] = {
        "split_target_col": target_col,
        "split_strategy": split_strategy,
        "train_label": train_label,
        "test_label": test_label,
        "train_size": len(train_df),
        "test_size": len(test_df),
        "total_size": int(total_size),
        "test_ratio": float(len(test_df) / total_size),
        "train_target_min": float(train_target.min()),
        "train_target_max": float(train_target.max()),
        "test_target_min": float(test_target.min()),
        "test_target_max": float(test_target.max()),
    }
    if extra:
        summary.update(json_ready(extra))
    return summary


def _ordered_subset(work_df: pd.DataFrame, row_ids: Iterable[int]) -> pd.DataFrame:
    ordered_ids = {int(row_id) for row_id in row_ids}
    subset = work_df[work_df["__row_id__"].isin(ordered_ids)].copy()
    return subset.sort_values("__original_order__", kind="stable").reset_index(drop=True)


def make_prepared_split(
    work_df: pd.DataFrame,
    target_col: str,
    split_strategy: str,
    train_row_ids: Sequence[int],
    test_row_ids: Sequence[int],
    trace: TraceArtifacts,
    extra_summary: dict[str, Any] | None = None,
    extrapolation_side: str | None = None,
    train_label: str | None = None,
    test_label: str | None = None,
    test_set_row_ids: dict[str, Sequence[int]] | None = None,
) -> PreparedSplit:
    if len(test_row_ids) == 0:
        raise ValueError("OOD split produced an empty test set")
    if len(train_row_ids) == 0:
        raise ValueError("OOD split produced an empty train set")
    resolved_train_label, resolved_test_label = resolve_split_labels(
        split_strategy, extrapolation_side
    )
    final_train_label = train_label or resolved_train_label
    final_test_label = test_label or resolved_test_label
    train_df = drop_helper_columns(_ordered_subset(work_df, train_row_ids)).reset_index(drop=True)
    test_df = drop_helper_columns(_ordered_subset(work_df, test_row_ids)).reset_index(drop=True)
    test_sets = {
        str(name): drop_helper_columns(_ordered_subset(work_df, row_ids)).reset_index(drop=True)
        for name, row_ids in (test_set_row_ids or {}).items()
    }
    x_space_summary = {
        "x_space_feature_policy": trace.metadata.get("x_space_feature_policy"),
        "x_space_feature_columns": trace.metadata.get("x_space_feature_columns"),
        "x_space_feature_roles": trace.metadata.get("x_space_feature_roles"),
        "excluded_property_columns": trace.metadata.get("excluded_property_columns"),
    }
    representation_metadata = trace.metadata.get("representation_metadata", {})
    if (
        isinstance(representation_metadata, dict)
        and representation_metadata.get("backend") != "native"
    ):
        x_space_summary["representation_metadata"] = representation_metadata
    merged_extra = {**x_space_summary, **(extra_summary or {})}
    summary = _build_summary(
        train_df=train_df,
        test_df=test_df,
        target_col=target_col,
        split_strategy=split_strategy,
        train_label=final_train_label,
        test_label=final_test_label,
        extra=merged_extra,
    )
    return PreparedSplit(
        split_strategy=split_strategy,
        target_col=target_col,
        train_df=train_df,
        test_df=test_df,
        summary=summary,
        train_label=final_train_label,
        test_label=final_test_label,
        trace=trace,
        test_sets=test_sets,
    )


def _is_id_like_column(column_name: str) -> bool:
    return bool(ID_LIKE_PATTERN.match(column_name))


def _is_metadata_column(column_name: str) -> bool:
    return column_name.strip().lower() in METADATA_COLUMNS


def _is_property_column(column_name: str, target_col: str) -> bool:
    raw = str(column_name).strip()
    return raw == target_col or raw in PERFORMANCE_COLUMNS


def _is_composition_column(column_name: str) -> bool:
    return str(column_name).strip().endswith(COMPOSITION_SUFFIXES)


def _is_processing_column(
    column_name: str, explicit_processing_cols: set[str] | None = None
) -> bool:
    raw = str(column_name).strip()
    normalized = raw.lower()
    if explicit_processing_cols and raw in explicit_processing_cols:
        return True
    if normalized == "cr(%)":
        return True
    if any(pattern.match(raw) for pattern in PROCESS_REGEXES):
        return True
    return any(keyword in normalized for keyword in PROCESS_KEYWORDS)


def select_numeric_x_space_columns(
    work_df: pd.DataFrame, target_col: str, processing_cols: Sequence[str] | None = None
) -> tuple[list[str], dict[str, str], list[str]]:
    explicit = work_df.attrs.get("feature_columns")
    if explicit:
        selected = list(explicit)
        roles = dict(work_df.attrs.get("feature_roles", {}))
        if (
            len(set(selected)) != len(selected)
            or target_col in selected
            or set(selected).intersection(HELPER_COLUMNS)
        ):
            raise ValueError(
                "Feature specification contains duplicate, target, or identity columns"
            )
        if set(selected).difference(work_df.columns) or set(roles) != set(selected):
            raise ValueError("Every declared feature must exist and have an explicit role")
        if not np.isfinite(work_df[selected].to_numpy(dtype=float)).all():
            raise ValueError("Declared features must be finite numeric values")
        return (selected, roles, [])
    explicit = work_df.attrs.get("feature_columns")
    if explicit:
        selected = list(explicit)
        roles = dict(work_df.attrs.get("feature_roles", {}))
        if (
            len(set(selected)) != len(selected)
            or target_col in selected
            or set(selected).intersection(HELPER_COLUMNS)
        ):
            raise ValueError(
                "Feature specification contains duplicate, target, or identity columns"
            )
        if set(selected).difference(work_df.columns) or set(roles) != set(selected):
            raise ValueError("Every declared feature must exist and have an explicit role")
        if not np.isfinite(work_df[selected].to_numpy(dtype=float)).all():
            raise ValueError("Declared features must be finite numeric values")
        return (selected, roles, [])
    numeric_columns = work_df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    excluded = {target_col, *HELPER_COLUMNS}
    explicit_processing_cols = {
        str(col).strip() for col in processing_cols or [] if str(col).strip()
    }
    representation_params = dict(work_df.attrs.get("x_space_params", {}))
    if representation_params.get("feature_policy") == "all_numeric_except_target":
        selected = [
            column
            for column in numeric_columns
            if column not in excluded
            and (not _is_id_like_column(column))
            and (not _is_metadata_column(column))
            and (not _is_property_column(column, target_col))
        ]
        return (selected, {column: "composition" for column in selected}, [])
    selected: list[str] = []
    roles: dict[str, str] = {}
    excluded_property_columns: list[str] = []
    for column in numeric_columns:
        if column in excluded or _is_id_like_column(column) or _is_metadata_column(column):
            continue
        if _is_property_column(column, target_col):
            excluded_property_columns.append(column)
            continue
        if _is_composition_column(column):
            selected.append(column)
            roles[column] = "composition"
        elif _is_processing_column(column, explicit_processing_cols):
            selected.append(column)
            roles[column] = "process"
    return (selected, roles, excluded_property_columns)


def build_numeric_x_space(
    work_df: pd.DataFrame,
    target_col: str,
    random_state: int,
    processing_cols: Sequence[str] | None = None,
) -> XSpaceContext:
    backend = str(work_df.attrs.get("x_space_backend", "native"))
    if backend != "native":
        from scripts.data_processing.representations import build_structure_representation

        params = dict(work_df.attrs.get("x_space_params", {}))
        result = build_structure_representation(
            work_df,
            backend=backend,
            random_state=random_state,
            structure_column=str(params.get("structure_column", "structure")),
            text_column=str(params.get("text_column", "structure_description")),
            pca_components=params.get("pca_components", 20),
            text_model=str(params.get("text_model", "sentence-transformers/all-MiniLM-L6-v2")),
            batch_size=int(params.get("batch_size", 64)),
            cache_dir=params.get("cache_dir"),
        )
        matrix = np.asarray(result.matrix, dtype=np.float32)
        feature_names = list(result.feature_names)
        feature_frame = pd.DataFrame(matrix, columns=feature_names, index=work_df.index)
        feature_frame.insert(0, "__row_id__", work_df["__row_id__"].to_numpy())
        feature_frame.insert(1, "__source_index__", work_df["__source_index__"].to_numpy())
        if "ID" in work_df.columns:
            feature_frame.insert(2, "ID", work_df["ID"].to_numpy())
        feature_frame.insert(
            3 if "ID" in feature_frame.columns else 2, target_col, work_df[target_col].to_numpy()
        )
        projection_df = pd.DataFrame(
            {
                "__row_id__": work_df["__row_id__"].to_numpy(),
                "__source_index__": work_df["__source_index__"].to_numpy(),
                target_col: work_df[target_col].to_numpy(),
                "projection_x": result.projection[:, 0],
                "projection_y": result.projection[:, 1],
            }
        )
        if "ID" in work_df.columns:
            projection_df.insert(2, "ID", work_df["ID"].to_numpy())
        return XSpaceContext(
            feature_names=feature_names,
            feature_roles=dict(result.feature_roles),
            excluded_property_columns=[],
            feature_policy=f"representation:{backend}",
            scaled_features=feature_frame,
            matrix=matrix,
            projection=projection_df,
            row_id_to_index={
                int(row_id): idx for idx, row_id in enumerate(work_df["__row_id__"].tolist())
            },
            metadata=dict(result.metadata),
        )
    numeric_frame = work_df.select_dtypes(include=[np.number, "bool"]).copy()
    candidate_cols, feature_roles, excluded_property_columns = select_numeric_x_space_columns(
        work_df, target_col=target_col, processing_cols=processing_cols
    )
    if not candidate_cols:
        raise ValueError(
            f"No numeric composition or processing columns are available for OOD X-space construction with policy '{X_SPACE_FEATURE_POLICY}'"
        )
    usable = numeric_frame[candidate_cols].apply(pd.to_numeric, errors="coerce")
    usable = usable.dropna(axis=1, how="all")
    usable = usable.loc[:, usable.nunique(dropna=True) > 1]
    feature_roles = {column: feature_roles[column] for column in usable.columns}
    if usable.empty:
        raise ValueError(
            "No usable numeric composition or processing columns remain after dropping empty/constant OOD X-space columns"
        )
    usable = usable.fillna(usable.median())
    scaler = StandardScaler()
    matrix = scaler.fit_transform(usable.values.astype(float))
    projection = project_to_2d(matrix, random_state=random_state)
    scaled_features = pd.DataFrame(matrix, columns=usable.columns, index=work_df.index)
    scaled_features.insert(0, "__row_id__", work_df["__row_id__"].to_numpy())
    scaled_features.insert(1, "__source_index__", work_df["__source_index__"].to_numpy())
    if "ID" in work_df.columns:
        scaled_features.insert(2, "ID", work_df["ID"].to_numpy())
    scaled_features.insert(
        3 if "ID" in scaled_features.columns else 2, target_col, work_df[target_col].to_numpy()
    )
    projection_df = pd.DataFrame(
        {
            "__row_id__": work_df["__row_id__"].to_numpy(),
            "__source_index__": work_df["__source_index__"].to_numpy(),
            target_col: work_df[target_col].to_numpy(),
            "projection_x": projection[:, 0],
            "projection_y": projection[:, 1],
        }
    )
    if "ID" in work_df.columns:
        projection_df.insert(2, "ID", work_df["ID"].to_numpy())
    return XSpaceContext(
        feature_names=list(usable.columns),
        feature_roles=feature_roles,
        excluded_property_columns=excluded_property_columns,
        feature_policy=X_SPACE_FEATURE_POLICY,
        scaled_features=scaled_features,
        matrix=matrix,
        projection=projection_df,
        row_id_to_index={
            int(row_id): idx for idx, row_id in enumerate(work_df["__row_id__"].tolist())
        },
        metadata={
            "backend": "native",
            "feature_dimension": int(matrix.shape[1]),
            "projection": "tsne" if len(work_df) >= 3 else "identity_2d",
        },
    )


def project_to_2d(matrix: np.ndarray, random_state: int) -> np.ndarray:
    row_count, feature_count = matrix.shape
    if row_count < 3:
        first = matrix[:, 0] if feature_count >= 1 else np.arange(row_count, dtype=float)
        second = matrix[:, 1] if feature_count >= 2 else np.zeros(row_count, dtype=float)
        return np.column_stack([first, second])
    perplexity = min(30, row_count - 1, max(2, row_count // 3))
    try:
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        )
        return tsne.fit_transform(matrix)
    except (ValueError, FloatingPointError, RuntimeError):
        first = matrix[:, 0] if feature_count >= 1 else np.arange(row_count, dtype=float)
        second = matrix[:, 1] if feature_count >= 2 else np.zeros(row_count, dtype=float)
        return np.column_stack([first, second])


def estimate_kde_bandwidth(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if len(array) < 2:
        return 1.0
    scale_candidates = np.std(array, axis=0, ddof=1)
    scale_candidates = scale_candidates[np.isfinite(scale_candidates) & (scale_candidates > 0)]
    scale = float(np.median(scale_candidates)) if len(scale_candidates) else 1.0
    bandwidth = scale * len(array) ** (-1.0 / (array.shape[1] + 4))
    return float(max(bandwidth, 0.001))


def compute_kde_density(
    values: np.ndarray, bandwidth: float | None = None
) -> tuple[np.ndarray, float]:
    array = np.asarray(values, dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    actual_bandwidth = float(bandwidth) if bandwidth is not None else estimate_kde_bandwidth(array)
    kde = KernelDensity(kernel="gaussian", bandwidth=actual_bandwidth)
    kde.fit(array)
    density = np.exp(kde.score_samples(array))
    return (density, actual_bandwidth)


def build_y_density_curve(
    target_values: np.ndarray, bandwidth: float, target_col: str
) -> pd.DataFrame:
    if len(target_values) == 0:
        return pd.DataFrame(columns=[target_col, "density"])
    grid = np.linspace(float(np.min(target_values)), float(np.max(target_values)), num=256)
    kde = KernelDensity(kernel="gaussian", bandwidth=bandwidth)
    kde.fit(target_values.reshape(-1, 1))
    density = np.exp(kde.score_samples(grid.reshape(-1, 1)))
    return pd.DataFrame({target_col: grid, "density": density})


def build_density_context(
    work_df: pd.DataFrame,
    target_col: str,
    random_state: int,
    selection_space: str,
    kde_bandwidth: float | None = None,
    include_y_curve: bool = False,
    processing_cols: Sequence[str] | None = None,
) -> DensityContext:
    if selection_space not in {"x", "y"}:
        raise ValueError("selection_space must be 'x' or 'y'")
    x_space = build_numeric_x_space(
        work_df, target_col=target_col, random_state=random_state, processing_cols=processing_cols
    )
    x_density, x_bandwidth = compute_kde_density(
        x_space.projection[["projection_x", "projection_y"]].to_numpy(),
        bandwidth=kde_bandwidth if selection_space == "x" else None,
    )
    y_density, y_bandwidth = compute_kde_density(
        work_df[target_col].to_numpy(dtype=float),
        bandwidth=kde_bandwidth if selection_space == "y" else None,
    )
    selection_density = x_density if selection_space == "x" else y_density
    density_scores = x_space.projection.copy()
    density_scores["x_density"] = x_density
    density_scores["y_density"] = y_density
    density_scores["selection_density"] = selection_density
    density_scores["selection_space"] = selection_space
    y_density_curve = None
    if include_y_curve:
        y_density_curve = build_y_density_curve(
            work_df[target_col].to_numpy(dtype=float), bandwidth=y_bandwidth, target_col=target_col
        )
    return DensityContext(
        x_space=x_space,
        density_scores=density_scores,
        selection_space=selection_space,
        selection_density=selection_density,
        selection_bandwidth=float(x_bandwidth if selection_space == "x" else y_bandwidth),
        x_density_bandwidth=float(x_bandwidth),
        y_density_bandwidth=float(y_bandwidth),
        y_density_curve=y_density_curve,
    )


def enrich_rows_for_trace(
    work_df: pd.DataFrame,
    target_col: str,
    density_scores: pd.DataFrame,
    row_ids: Sequence[int] | None = None,
) -> pd.DataFrame:
    base = density_scores.copy()
    if row_ids is not None:
        base = base[base["__row_id__"].isin([int(row_id) for row_id in row_ids])].copy()
    raw_columns = [
        col for col in work_df.columns if col not in HELPER_COLUMNS and col != target_col
    ]
    raw_slice = work_df[["__row_id__", *raw_columns]].copy()
    return base.merge(raw_slice, on="__row_id__", how="left")


def select_low_density_candidates(
    work_df: pd.DataFrame,
    target_col: str,
    density_context: DensityContext,
    candidate_pool_size: int,
) -> tuple[pd.DataFrame, int]:
    candidate_pool_size = ensure_positive_int("sparse_candidate_pool_size", candidate_pool_size)
    actual_size = min(candidate_pool_size, len(work_df))
    candidates = density_context.density_scores.sort_values(
        by=["selection_density", target_col, "__row_id__"],
        ascending=[True, True, True],
        kind="stable",
    ).head(actual_size)
    return (enrich_rows_for_trace(work_df, target_col, candidates), actual_size)


def _matrix_for_row_ids(
    matrix: np.ndarray, row_ids: Sequence[int], row_id_to_index: dict[int, int]
) -> np.ndarray:
    positions = [row_id_to_index[int(row_id)] for row_id in row_ids]
    return matrix[positions]


def assign_clusters(
    frame: pd.DataFrame,
    representation: np.ndarray,
    requested_cluster_count: int,
    random_state: int,
    samples_per_cluster: int | None = None,
) -> tuple[pd.DataFrame, int]:
    if frame.empty:
        result = frame.copy()
        result["cluster_id"] = pd.Series(dtype=int)
        return (result, 0)
    requested_cluster_count = ensure_positive_int("sparse_cluster_count", requested_cluster_count)
    cluster_count = min(requested_cluster_count, len(frame))
    if samples_per_cluster is not None:
        samples_per_cluster = ensure_positive_int("sparse_samples_per_cluster", samples_per_cluster)
        cluster_count = min(cluster_count, max(1, len(frame) // samples_per_cluster))
    cluster_count = max(1, cluster_count)
    if cluster_count == 1:
        labels = np.zeros(len(frame), dtype=int)
    else:
        model = KMeans(n_clusters=cluster_count, random_state=random_state, n_init=10)
        labels = model.fit_predict(representation)
    clustered = frame.copy().reset_index(drop=True)
    clustered["cluster_id"] = labels
    return (clustered, int(cluster_count))


def build_row_assignments(
    work_df: pd.DataFrame,
    target_col: str,
    test_row_ids: Sequence[int],
    train_label: str,
    test_label: str,
    candidate_row_ids: Sequence[int] | None = None,
) -> pd.DataFrame:
    test_id_set = {int(row_id) for row_id in test_row_ids}
    candidate_id_set = {int(row_id) for row_id in candidate_row_ids or []}
    row_assignments = work_df[["__row_id__", "__source_index__", target_col]].copy()
    row_assignments["split_role"] = np.where(
        row_assignments["__row_id__"].isin(test_id_set), test_label, train_label
    )
    row_assignments["is_test"] = row_assignments["__row_id__"].isin(test_id_set)
    row_assignments["is_candidate"] = row_assignments["__row_id__"].isin(candidate_id_set)
    return row_assignments


def build_trace_artifacts(
    work_df: pd.DataFrame,
    target_col: str,
    density_context: DensityContext,
    split_strategy: str,
    train_label: str,
    test_label: str,
    test_row_ids: Sequence[int],
    candidate_pool: pd.DataFrame | None = None,
    selected_test_rows: pd.DataFrame | None = None,
    cluster_assignments: pd.DataFrame | None = None,
    neighbor_map: dict[str, Any] | None = None,
    cluster_size_table: pd.DataFrame | None = None,
    metadata: dict[str, Any] | None = None,
) -> TraceArtifacts:
    candidate_pool = candidate_pool if candidate_pool is not None else pd.DataFrame()
    selected_test_rows = (
        selected_test_rows
        if selected_test_rows is not None
        else enrich_rows_for_trace(
            work_df, target_col, density_context.density_scores, test_row_ids
        )
    )
    cluster_assignments = cluster_assignments if cluster_assignments is not None else pd.DataFrame()
    candidate_ids = (
        candidate_pool["__row_id__"].tolist() if "__row_id__" in candidate_pool.columns else []
    )
    row_assignments = build_row_assignments(
        work_df=work_df,
        target_col=target_col,
        test_row_ids=test_row_ids,
        train_label=train_label,
        test_label=test_label,
        candidate_row_ids=candidate_ids,
    )
    projection_2d = density_context.density_scores.merge(
        row_assignments[["__row_id__", "split_role", "is_candidate", "is_test"]],
        on="__row_id__",
        how="left",
    )
    return TraceArtifacts(
        x_space_features=density_context.x_space.scaled_features.copy(),
        projection_2d=projection_2d,
        row_assignments=row_assignments,
        candidate_pool=candidate_pool.copy(),
        selected_test_rows=selected_test_rows.copy(),
        cluster_assignments=cluster_assignments.copy(),
        density_scores=density_context.density_scores.copy(),
        y_density_curve=density_context.y_density_curve.copy()
        if density_context.y_density_curve is not None
        else None,
        neighbor_map=json_ready(neighbor_map) if neighbor_map is not None else None,
        cluster_size_table=cluster_size_table.copy() if cluster_size_table is not None else None,
        metadata={
            "split_strategy": split_strategy,
            "selection_space": density_context.selection_space,
            "x_space_feature_policy": density_context.x_space.feature_policy,
            "x_space_feature_columns": list(density_context.x_space.feature_names),
            "x_space_feature_roles": dict(density_context.x_space.feature_roles),
            "excluded_property_columns": list(density_context.x_space.excluded_property_columns),
            "representation_metadata": dict(density_context.x_space.metadata),
            **(metadata or {}),
        },
    )


def prepare_target_extrapolation_split(
    df: pd.DataFrame,
    target_col: str,
    test_ratio: float,
    extrapolation_side: str,
    random_state: int,
    processing_cols: Sequence[str] | None = None,
) -> PreparedSplit:
    if extrapolation_side not in {"low_to_high", "high_to_low"}:
        raise ValueError("extrapolation_side must be one of ['low_to_high', 'high_to_low']")
    work_df = prepare_work_dataframe(df, target_col)
    density_context = build_density_context(
        work_df=work_df,
        target_col=target_col,
        random_state=random_state,
        selection_space="y",
        include_y_curve=False,
        processing_cols=processing_cols,
    )
    ascending = extrapolation_side == "low_to_high"
    ordered = work_df.sort_values(by=target_col, ascending=ascending, kind="stable").reset_index(
        drop=True
    )
    train_count = len(work_df) - resolve_test_cap(len(work_df), test_ratio)
    train_count = max(1, min(train_count, len(work_df) - 1))
    ordered_test_ids = ordered.iloc[train_count:]["__row_id__"].tolist()
    ordered_train_ids = ordered.iloc[:train_count]["__row_id__"].tolist()
    train_label, test_label = resolve_split_labels("target_extrapolation", extrapolation_side)
    selected_test_rows = enrich_rows_for_trace(
        work_df, target_col, density_context.density_scores, ordered_test_ids
    )
    trace = build_trace_artifacts(
        work_df=work_df,
        target_col=target_col,
        density_context=density_context,
        split_strategy="target_extrapolation",
        train_label=train_label,
        test_label=test_label,
        test_row_ids=ordered_test_ids,
        selected_test_rows=selected_test_rows,
        metadata={"extrapolation_side": extrapolation_side},
    )
    return make_prepared_split(
        work_df=work_df,
        target_col=target_col,
        split_strategy="target_extrapolation",
        train_row_ids=ordered_train_ids,
        test_row_ids=ordered_test_ids,
        trace=trace,
        extrapolation_side=extrapolation_side,
        extra_summary={
            "extrapolation_side": extrapolation_side,
            "selection_space": "y",
            "x_density_bandwidth": density_context.x_density_bandwidth,
            "y_density_bandwidth": density_context.y_density_bandwidth,
        },
    )


def prepare_sparse_single_split(
    df: pd.DataFrame,
    target_col: str,
    split_strategy: str,
    density_space: str,
    test_ratio: float,
    candidate_pool_size: int,
    cluster_count: int,
    samples_per_cluster: int,
    random_state: int,
    kde_bandwidth: float | None = None,
    processing_cols: Sequence[str] | None = None,
) -> PreparedSplit:
    work_df = prepare_work_dataframe(df, target_col)
    samples_per_cluster = ensure_positive_int("sparse_samples_per_cluster", samples_per_cluster)
    density_context = build_density_context(
        work_df=work_df,
        target_col=target_col,
        random_state=random_state,
        selection_space=density_space,
        kde_bandwidth=kde_bandwidth,
        include_y_curve=density_space == "y",
        processing_cols=processing_cols,
    )
    candidate_pool, actual_candidate_pool_size = select_low_density_candidates(
        work_df=work_df,
        target_col=target_col,
        density_context=density_context,
        candidate_pool_size=candidate_pool_size,
    )
    representation = _matrix_for_row_ids(
        density_context.x_space.projection[["projection_x", "projection_y"]].to_numpy(),
        candidate_pool["__row_id__"].tolist(),
        density_context.x_space.row_id_to_index,
    )
    candidate_pool, actual_cluster_count = assign_clusters(
        frame=candidate_pool,
        representation=representation,
        requested_cluster_count=cluster_count,
        random_state=random_state,
        samples_per_cluster=samples_per_cluster,
    )
    selected_parts: list[pd.DataFrame] = []
    for _, cluster_frame in candidate_pool.groupby("cluster_id", sort=True):
        selected_parts.append(
            cluster_frame.sort_values(
                by=["selection_density", target_col, "__row_id__"],
                ascending=[True, True, True],
                kind="stable",
            ).head(samples_per_cluster)
        )
    selected_test_rows = (
        pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    )
    test_cap = resolve_test_cap(len(work_df), test_ratio)
    if len(selected_test_rows) > test_cap:
        selected_test_rows = (
            selected_test_rows.sort_values(
                by=["selection_density", target_col, "__row_id__"],
                ascending=[True, True, True],
                kind="stable",
            )
            .head(test_cap)
            .reset_index(drop=True)
        )
    selected_test_ids = selected_test_rows["__row_id__"].tolist()
    selected_set = {int(row_id) for row_id in selected_test_ids}
    train_ids = [
        int(row_id) for row_id in work_df["__row_id__"].tolist() if row_id not in selected_set
    ]
    train_label, test_label = resolve_split_labels(split_strategy)
    cluster_assignments = candidate_pool[["__row_id__", "cluster_id"]].copy()
    cluster_assignments["cluster_role"] = "candidate_cluster"
    trace = build_trace_artifacts(
        work_df=work_df,
        target_col=target_col,
        density_context=density_context,
        split_strategy=split_strategy,
        train_label=train_label,
        test_label=test_label,
        test_row_ids=selected_test_ids,
        candidate_pool=candidate_pool,
        selected_test_rows=selected_test_rows,
        cluster_assignments=cluster_assignments,
        metadata={
            "candidate_pool_size_actual": actual_candidate_pool_size,
            "cluster_count_actual": actual_cluster_count,
            "samples_per_cluster": samples_per_cluster,
        },
    )
    return make_prepared_split(
        work_df=work_df,
        target_col=target_col,
        split_strategy=split_strategy,
        train_row_ids=train_ids,
        test_row_ids=selected_test_ids,
        trace=trace,
        extra_summary={
            "selection_space": density_space,
            "cluster_space": "projection_2d",
            "sparse_candidate_pool_size_requested": int(candidate_pool_size),
            "sparse_candidate_pool_size_actual": int(actual_candidate_pool_size),
            "sparse_cluster_count_requested": int(cluster_count),
            "sparse_cluster_count_actual": int(actual_cluster_count),
            "sparse_samples_per_cluster": int(samples_per_cluster),
            "sparse_kde_bandwidth": float(density_context.selection_bandwidth),
        },
    )


def prepare_sparse_cluster_split(
    df: pd.DataFrame,
    target_col: str,
    split_strategy: str,
    density_space: str,
    test_ratio: float,
    candidate_pool_size: int,
    cluster_count: int,
    neighbors_per_seed: int,
    random_state: int,
    processing_cols: Sequence[str] | None = None,
) -> PreparedSplit:
    work_df = prepare_work_dataframe(df, target_col)
    neighbors_per_seed = ensure_positive_int("sparse_neighbors_per_seed", neighbors_per_seed)
    density_context = build_density_context(
        work_df=work_df,
        target_col=target_col,
        random_state=random_state,
        selection_space=density_space,
        include_y_curve=density_space == "y",
        processing_cols=processing_cols,
    )
    candidate_pool, actual_candidate_pool_size = select_low_density_candidates(
        work_df=work_df,
        target_col=target_col,
        density_context=density_context,
        candidate_pool_size=candidate_pool_size,
    )
    candidate_projection = _matrix_for_row_ids(
        density_context.x_space.projection[["projection_x", "projection_y"]].to_numpy(),
        candidate_pool["__row_id__"].tolist(),
        density_context.x_space.row_id_to_index,
    )
    candidate_pool, actual_cluster_count = assign_clusters(
        frame=candidate_pool,
        representation=candidate_projection,
        requested_cluster_count=cluster_count,
        random_state=random_state,
    )
    seed_rows = (
        candidate_pool.sort_values(
            by=["selection_density", target_col, "__row_id__"],
            ascending=[True, True, True],
            kind="stable",
        )
        .groupby("cluster_id", sort=True, as_index=False)
        .head(1)
        .reset_index(drop=True)
    )
    test_cap = resolve_test_cap(len(work_df), test_ratio)
    selected_parts: list[pd.DataFrame] = []
    neighbor_map: dict[str, Any] = {}
    seen: set[int] = set()
    full_matrix = density_context.x_space.matrix
    trace_enriched = enrich_rows_for_trace(work_df, target_col, density_context.density_scores)
    for order_idx, seed_row in seed_rows.iterrows():
        seed_row_id = int(seed_row["__row_id__"])
        seed_index = density_context.x_space.row_id_to_index[seed_row_id]
        distances = np.linalg.norm(full_matrix - full_matrix[seed_index], axis=1)
        ranked_indices = np.argsort(distances)
        proposed_ids = [
            int(work_df.iloc[idx]["__row_id__"]) for idx in ranked_indices[: neighbors_per_seed + 1]
        ]
        actual_ids: list[int] = []
        for row_id in proposed_ids:
            if len(seen) >= test_cap:
                break
            if row_id in seen:
                continue
            seen.add(row_id)
            actual_ids.append(row_id)
        selected_frame = trace_enriched[trace_enriched["__row_id__"].isin(actual_ids)].copy()
        selected_frame["seed_row_id"] = seed_row_id
        selected_frame["cluster_id"] = int(seed_row["cluster_id"])
        selected_frame["selection_order"] = order_idx
        selected_frame["distance_to_seed"] = selected_frame["__row_id__"].map(
            {
                int(work_df.iloc[idx]["__row_id__"]): float(distances[idx])
                for idx in ranked_indices[: neighbors_per_seed + 1]
            }
        )
        if not selected_frame.empty:
            selected_parts.append(selected_frame)
        neighbor_map[str(seed_row_id)] = {
            "seed_row_id": seed_row_id,
            "cluster_id": int(seed_row["cluster_id"]),
            "candidate_neighbor_row_ids": proposed_ids,
            "selected_neighbor_row_ids": actual_ids,
        }
    selected_test_rows = (
        pd.concat(selected_parts, ignore_index=True) if selected_parts else pd.DataFrame()
    )
    selected_test_ids = selected_test_rows["__row_id__"].tolist()
    selected_set = {int(row_id) for row_id in selected_test_ids}
    train_ids = [
        int(row_id) for row_id in work_df["__row_id__"].tolist() if row_id not in selected_set
    ]
    train_label, test_label = resolve_split_labels(split_strategy)
    cluster_assignments = candidate_pool[["__row_id__", "cluster_id"]].copy()
    cluster_assignments["cluster_role"] = "candidate_cluster"
    if not selected_test_rows.empty:
        expansion_assignments = selected_test_rows[
            ["__row_id__", "cluster_id", "seed_row_id", "distance_to_seed"]
        ].copy()
        expansion_assignments["cluster_role"] = "neighbor_expansion"
        cluster_assignments = pd.concat(
            [cluster_assignments, expansion_assignments], ignore_index=True, sort=False
        )
    trace = build_trace_artifacts(
        work_df=work_df,
        target_col=target_col,
        density_context=density_context,
        split_strategy=split_strategy,
        train_label=train_label,
        test_label=test_label,
        test_row_ids=selected_test_ids,
        candidate_pool=candidate_pool,
        selected_test_rows=selected_test_rows,
        cluster_assignments=cluster_assignments,
        neighbor_map=neighbor_map,
        metadata={
            "candidate_pool_size_actual": actual_candidate_pool_size,
            "cluster_count_actual": actual_cluster_count,
            "neighbors_per_seed": neighbors_per_seed,
        },
    )
    return make_prepared_split(
        work_df=work_df,
        target_col=target_col,
        split_strategy=split_strategy,
        train_row_ids=train_ids,
        test_row_ids=selected_test_ids,
        trace=trace,
        extra_summary={
            "selection_space": density_space,
            "cluster_space": "projection_2d",
            "neighbor_space": "x_feature_euclidean",
            "sparse_candidate_pool_size_requested": int(candidate_pool_size),
            "sparse_candidate_pool_size_actual": int(actual_candidate_pool_size),
            "sparse_cluster_count_requested": int(cluster_count),
            "sparse_cluster_count_actual": int(actual_cluster_count),
            "sparse_neighbors_per_seed": int(neighbors_per_seed),
            "sparse_kde_bandwidth": float(density_context.selection_bandwidth),
        },
    )


def prepare_loco_folds(
    df: pd.DataFrame,
    target_col: str,
    cluster_count: int,
    random_state: int,
    processing_cols: Sequence[str] | None = None,
) -> list[PreparedFold]:
    work_df = prepare_work_dataframe(df, target_col)
    cluster_count = ensure_positive_int("loco_cluster_count", cluster_count)
    density_context = build_density_context(
        work_df=work_df,
        target_col=target_col,
        random_state=random_state,
        selection_space="x",
        include_y_curve=False,
        processing_cols=processing_cols,
    )
    projection_matrix = density_context.x_space.matrix
    effective_cluster_count = min(cluster_count, len(work_df))
    if effective_cluster_count == 1:
        labels = np.zeros(len(work_df), dtype=int)
    else:
        model = KMeans(n_clusters=effective_cluster_count, random_state=random_state, n_init=10)
        labels = model.fit_predict(projection_matrix)
    cluster_assignments = pd.DataFrame(
        {
            "__row_id__": work_df["__row_id__"].to_numpy(),
            "cluster_id": labels,
            "cluster_role": "loco_cluster",
        }
    )
    cluster_size_table = (
        cluster_assignments.groupby("cluster_id", as_index=False)
        .size()
        .rename(columns={"size": "cluster_size"})
        .sort_values("cluster_id", kind="stable")
        .reset_index(drop=True)
    )
    folds: list[PreparedFold] = []
    train_label, test_label = resolve_split_labels("loco")
    for fold_index, cluster_id in enumerate(cluster_size_table["cluster_id"].tolist()):
        test_ids = cluster_assignments.loc[
            cluster_assignments["cluster_id"] == cluster_id, "__row_id__"
        ].tolist()
        train_ids = cluster_assignments.loc[
            cluster_assignments["cluster_id"] != cluster_id, "__row_id__"
        ].tolist()
        selected_test_rows = enrich_rows_for_trace(
            work_df, target_col, density_context.density_scores, test_ids
        )
        selected_test_rows["held_out_cluster_id"] = int(cluster_id)
        trace = build_trace_artifacts(
            work_df=work_df,
            target_col=target_col,
            density_context=density_context,
            split_strategy="loco",
            train_label=train_label,
            test_label=test_label,
            test_row_ids=test_ids,
            candidate_pool=selected_test_rows,
            selected_test_rows=selected_test_rows,
            cluster_assignments=cluster_assignments,
            cluster_size_table=cluster_size_table,
            metadata={"fold_index": fold_index, "held_out_cluster_id": int(cluster_id)},
        )
        split = make_prepared_split(
            work_df=work_df,
            target_col=target_col,
            split_strategy="loco",
            train_row_ids=train_ids,
            test_row_ids=test_ids,
            trace=trace,
            train_label=train_label,
            test_label=test_label,
            extra_summary={
                "selection_space": "x",
                "loco_cluster_count_requested": int(cluster_count),
                "loco_cluster_count_actual": int(effective_cluster_count),
                "held_out_cluster_id": int(cluster_id),
                "fold_index": int(fold_index),
            },
        )
        folds.append(
            PreparedFold(
                fold_index=fold_index,
                held_out_cluster_id=int(cluster_id),
                split=split,
                metadata={
                    "fold_index": int(fold_index),
                    "held_out_cluster_id": int(cluster_id),
                    "cluster_size": len(test_ids),
                },
            )
        )
    return folds


def prepare_random_cv_baseline_folds(
    df: pd.DataFrame,
    target_col: str,
    num_folds: int,
    random_state: int,
    processing_cols: Sequence[str] | None = None,
) -> list[PreparedFold]:
    work_df = prepare_work_dataframe(df, target_col)
    num_folds = ensure_positive_int("baseline_num_folds", num_folds)
    if num_folds < 2:
        raise ValueError("baseline_num_folds must be at least 2")
    if num_folds > len(work_df):
        raise ValueError("baseline_num_folds cannot exceed the number of valid rows")
    density_context = build_density_context(
        work_df=work_df,
        target_col=target_col,
        random_state=random_state,
        selection_space="x",
        include_y_curve=False,
        processing_cols=processing_cols,
    )
    folds: list[PreparedFold] = []
    train_label, test_label = resolve_split_labels("random_cv_baseline")
    splitter = KFold(n_splits=num_folds, shuffle=True, random_state=random_state)
    row_ids = work_df["__row_id__"].to_numpy()
    for fold_index, (train_idx, test_idx) in enumerate(splitter.split(row_ids)):
        train_ids = row_ids[train_idx].tolist()
        test_ids = row_ids[test_idx].tolist()
        selected_test_rows = enrich_rows_for_trace(
            work_df, target_col, density_context.density_scores, test_ids
        )
        selected_test_rows["outer_fold_index"] = int(fold_index)
        selected_test_rows["split_mode"] = "random_cv"
        trace = build_trace_artifacts(
            work_df=work_df,
            target_col=target_col,
            density_context=density_context,
            split_strategy="random_cv_baseline",
            train_label=train_label,
            test_label=test_label,
            test_row_ids=test_ids,
            candidate_pool=selected_test_rows,
            selected_test_rows=selected_test_rows,
            metadata={
                "fold_index": int(fold_index),
                "outer_fold_index": int(fold_index),
                "outer_fold_count": int(num_folds),
                "split_mode": "random_cv",
            },
        )
        split = make_prepared_split(
            work_df=work_df,
            target_col=target_col,
            split_strategy="random_cv_baseline",
            train_row_ids=train_ids,
            test_row_ids=test_ids,
            trace=trace,
            train_label=train_label,
            test_label=test_label,
            extra_summary={
                "selection_space": "x",
                "outer_fold_count": int(num_folds),
                "outer_fold_index": int(fold_index),
                "fold_index": int(fold_index),
                "split_mode": "random_cv",
            },
        )
        folds.append(
            PreparedFold(
                fold_index=fold_index,
                held_out_cluster_id=-1,
                split=split,
                metadata={
                    "fold_index": int(fold_index),
                    "outer_fold_index": int(fold_index),
                    "outer_fold_count": int(num_folds),
                    "split_mode": "random_cv",
                    "test_size": len(test_ids),
                    "train_size": len(train_ids),
                },
            )
        )
    return folds


HYBRID_OUTER_TEST_SET_NAME = "test_extrapolation_high20"
HYBRID_INNER_TEST_SET_NAME = "test_inner_ood"
HYBRID_SOURCE_ID_COLUMN = "hybrid_source_id"
HYBRID_STRATEGY_PREFIX = "hybrid_extrapolation_"
HYBRID_INNER_STRATEGIES = {
    "random_cv",
    "sparse_x_single",
    "sparse_y_single",
    "sparse_x_cluster",
    "sparse_y_cluster",
    "loco",
}


def is_hybrid_split_strategy(split_strategy: str) -> bool:
    return split_strategy.startswith(HYBRID_STRATEGY_PREFIX)


def inner_strategy_from_hybrid(split_strategy: str) -> str:
    if not is_hybrid_split_strategy(split_strategy):
        raise ValueError(f"Not a hybrid split strategy: {split_strategy}")
    inner_strategy = split_strategy[len(HYBRID_STRATEGY_PREFIX) :]
    if inner_strategy not in HYBRID_INNER_STRATEGIES:
        raise ValueError(
            f"Unsupported hybrid inner strategy '{inner_strategy}'. Supported inner strategies: {', '.join(sorted(HYBRID_INNER_STRATEGIES))}"
        )
    return inner_strategy


def _select_high_target_outer_ids(
    work_df: pd.DataFrame, target_col: str, outer_test_ratio: float
) -> list[int]:
    ordered = work_df.sort_values(by=target_col, ascending=True, kind="stable").reset_index(
        drop=True
    )
    outer_count = resolve_test_cap(len(work_df), outer_test_ratio)
    return [int(row_id) for row_id in ordered.tail(outer_count)["__row_id__"].tolist()]


def _hybrid_inner_input(work_df: pd.DataFrame, outer_test_ids: Sequence[int]) -> pd.DataFrame:
    if HYBRID_SOURCE_ID_COLUMN in work_df.columns:
        raise ValueError(
            f"Input data already contains reserved hybrid column '{HYBRID_SOURCE_ID_COLUMN}'"
        )
    outer_set = {int(row_id) for row_id in outer_test_ids}
    inner_work = work_df.loc[~work_df["__row_id__"].isin(outer_set)].copy()
    inner_work = inner_work.sort_values("__original_order__", kind="stable").reset_index(drop=True)
    inner_input = drop_helper_columns(inner_work).copy()
    inner_input[HYBRID_SOURCE_ID_COLUMN] = inner_work["__row_id__"].to_numpy(dtype=int)
    return inner_input


def _extract_hybrid_source_ids(frame: pd.DataFrame) -> list[int]:
    if HYBRID_SOURCE_ID_COLUMN not in frame.columns:
        raise ValueError(f"Hybrid inner split is missing '{HYBRID_SOURCE_ID_COLUMN}'")
    values = pd.to_numeric(frame[HYBRID_SOURCE_ID_COLUMN], errors="coerce")
    if values.isna().any():
        raise ValueError("Hybrid inner split contains invalid source row ids")
    return [int(value) for value in values.tolist()]


def _prepare_hybrid_inner_split(
    inner_input: pd.DataFrame,
    target_col: str,
    inner_strategy: str,
    test_ratio: float,
    candidate_pool_size: int,
    cluster_count: int,
    samples_per_cluster: int,
    neighbors_per_seed: int,
    random_state: int,
    kde_bandwidth: float | None,
    processing_cols: Sequence[str] | None,
) -> PreparedSplit | list[PreparedFold]:
    if inner_strategy == "sparse_x_single":
        return prepare_sparse_single_split(
            df=inner_input,
            target_col=target_col,
            split_strategy=inner_strategy,
            density_space="x",
            test_ratio=test_ratio,
            candidate_pool_size=candidate_pool_size,
            cluster_count=cluster_count,
            samples_per_cluster=samples_per_cluster,
            random_state=random_state,
            kde_bandwidth=kde_bandwidth,
            processing_cols=processing_cols,
        )
    if inner_strategy == "sparse_y_single":
        return prepare_sparse_single_split(
            df=inner_input,
            target_col=target_col,
            split_strategy=inner_strategy,
            density_space="y",
            test_ratio=test_ratio,
            candidate_pool_size=candidate_pool_size,
            cluster_count=cluster_count,
            samples_per_cluster=samples_per_cluster,
            random_state=random_state,
            kde_bandwidth=kde_bandwidth,
            processing_cols=processing_cols,
        )
    if inner_strategy == "sparse_x_cluster":
        return prepare_sparse_cluster_split(
            df=inner_input,
            target_col=target_col,
            split_strategy=inner_strategy,
            density_space="x",
            test_ratio=test_ratio,
            candidate_pool_size=candidate_pool_size,
            cluster_count=cluster_count,
            neighbors_per_seed=neighbors_per_seed,
            random_state=random_state,
            processing_cols=processing_cols,
        )
    if inner_strategy == "sparse_y_cluster":
        return prepare_sparse_cluster_split(
            df=inner_input,
            target_col=target_col,
            split_strategy=inner_strategy,
            density_space="y",
            test_ratio=test_ratio,
            candidate_pool_size=candidate_pool_size,
            cluster_count=cluster_count,
            neighbors_per_seed=neighbors_per_seed,
            random_state=random_state,
            processing_cols=processing_cols,
        )
    if inner_strategy == "loco":
        return prepare_loco_folds(
            df=inner_input,
            target_col=target_col,
            cluster_count=cluster_count,
            random_state=random_state,
            processing_cols=processing_cols,
        )
    if inner_strategy == "random_cv":
        return prepare_random_cv_baseline_folds(
            df=inner_input,
            target_col=target_col,
            num_folds=cluster_count,
            random_state=random_state,
            processing_cols=processing_cols,
        )
    raise ValueError(f"Unsupported hybrid inner strategy: {inner_strategy}")


def _hybrid_trace(
    work_df: pd.DataFrame,
    target_col: str,
    split_strategy: str,
    inner_strategy: str,
    outer_test_ids: Sequence[int],
    inner_test_ids: Sequence[int],
    random_state: int,
    processing_cols: Sequence[str] | None,
    fold_metadata: dict[str, Any] | None = None,
) -> TraceArtifacts:
    selection_space = "y" if inner_strategy.startswith("sparse_y") else "x"
    density_context = build_density_context(
        work_df=work_df,
        target_col=target_col,
        random_state=random_state,
        selection_space=selection_space,
        include_y_curve=selection_space == "y",
        processing_cols=processing_cols,
    )
    combined_ids = [int(row_id) for row_id in [*outer_test_ids, *inner_test_ids]]
    selected_test_rows = enrich_rows_for_trace(
        work_df, target_col, density_context.density_scores, combined_ids
    )
    outer_set = {int(row_id) for row_id in outer_test_ids}
    selected_test_rows["test_set"] = selected_test_rows["__row_id__"].map(
        lambda row_id: (
            HYBRID_OUTER_TEST_SET_NAME if int(row_id) in outer_set else HYBRID_INNER_TEST_SET_NAME
        )
    )
    metadata = {
        "outer_strategy": "target_extrapolation_high20",
        "outer_extrapolation_side": "low_to_high",
        "inner_strategy": inner_strategy,
        "outer_test_set_name": HYBRID_OUTER_TEST_SET_NAME,
        "inner_test_set_name": HYBRID_INNER_TEST_SET_NAME,
        "outer_test_size": len(outer_test_ids),
        "inner_test_size": len(inner_test_ids),
        "combined_test_size": len(combined_ids),
    }
    if fold_metadata:
        metadata.update(fold_metadata)
    train_label, test_label = resolve_split_labels(split_strategy)
    return build_trace_artifacts(
        work_df=work_df,
        target_col=target_col,
        density_context=density_context,
        split_strategy=split_strategy,
        train_label=train_label,
        test_label=test_label,
        test_row_ids=combined_ids,
        candidate_pool=selected_test_rows,
        selected_test_rows=selected_test_rows,
        metadata=metadata,
    )


def _make_hybrid_split(
    work_df: pd.DataFrame,
    target_col: str,
    split_strategy: str,
    inner_strategy: str,
    outer_test_ids: Sequence[int],
    inner_test_ids: Sequence[int],
    outer_test_ratio: float,
    inner_test_ratio: float,
    random_state: int,
    processing_cols: Sequence[str] | None,
    fold_metadata: dict[str, Any] | None = None,
) -> PreparedSplit:
    outer_ids = [int(row_id) for row_id in outer_test_ids]
    inner_ids = [int(row_id) for row_id in inner_test_ids]
    overlap = sorted(set(outer_ids).intersection(inner_ids))
    if overlap:
        raise ValueError(f"Hybrid split produced overlapping outer/inner test ids: {overlap[:10]}")
    test_ids = [*outer_ids, *inner_ids]
    test_set = {int(row_id) for row_id in test_ids}
    train_ids = [
        int(row_id) for row_id in work_df["__row_id__"].tolist() if int(row_id) not in test_set
    ]
    trace = _hybrid_trace(
        work_df=work_df,
        target_col=target_col,
        split_strategy=split_strategy,
        inner_strategy=inner_strategy,
        outer_test_ids=outer_ids,
        inner_test_ids=inner_ids,
        random_state=random_state,
        processing_cols=processing_cols,
        fold_metadata=fold_metadata,
    )
    extra_summary: dict[str, Any] = {
        "outer_strategy": "target_extrapolation_high20",
        "outer_extrapolation_side": "low_to_high",
        "inner_strategy": inner_strategy,
        "outer_test_set_name": HYBRID_OUTER_TEST_SET_NAME,
        "inner_test_set_name": HYBRID_INNER_TEST_SET_NAME,
        "outer_test_ratio_requested": float(outer_test_ratio),
        "inner_test_ratio_requested": float(inner_test_ratio),
        "outer_test_size": len(outer_ids),
        "inner_test_size": len(inner_ids),
        "combined_test_size": len(test_ids),
        "test_set_names": [HYBRID_OUTER_TEST_SET_NAME, HYBRID_INNER_TEST_SET_NAME],
    }
    if fold_metadata:
        extra_summary.update(fold_metadata)
    train_label, test_label = resolve_split_labels(split_strategy)
    return make_prepared_split(
        work_df=work_df,
        target_col=target_col,
        split_strategy=split_strategy,
        train_row_ids=train_ids,
        test_row_ids=test_ids,
        trace=trace,
        train_label=train_label,
        test_label=test_label,
        extra_summary=extra_summary,
        test_set_row_ids={
            HYBRID_OUTER_TEST_SET_NAME: outer_ids,
            HYBRID_INNER_TEST_SET_NAME: inner_ids,
        },
    )


def prepare_hybrid_extrapolation_split(
    df: pd.DataFrame,
    target_col: str,
    split_strategy: str,
    inner_strategy: str,
    outer_test_ratio: float,
    inner_test_ratio: float,
    random_state: int,
    candidate_pool_size: int = 500,
    cluster_count: int = 5,
    samples_per_cluster: int = 1,
    neighbors_per_seed: int = 5,
    kde_bandwidth: float | None = None,
    processing_cols: Sequence[str] | None = None,
) -> PreparedSplit | list[PreparedFold]:
    if inner_strategy_from_hybrid(split_strategy) != inner_strategy:
        raise ValueError(
            f"Hybrid strategy '{split_strategy}' does not match inner strategy '{inner_strategy}'"
        )
    work_df = prepare_work_dataframe(df, target_col)
    outer_test_ids = _select_high_target_outer_ids(work_df, target_col, outer_test_ratio)
    inner_input = _hybrid_inner_input(work_df, outer_test_ids)
    inner_result = _prepare_hybrid_inner_split(
        inner_input=inner_input,
        target_col=target_col,
        inner_strategy=inner_strategy,
        test_ratio=inner_test_ratio,
        candidate_pool_size=candidate_pool_size,
        cluster_count=cluster_count,
        samples_per_cluster=samples_per_cluster,
        neighbors_per_seed=neighbors_per_seed,
        random_state=random_state,
        kde_bandwidth=kde_bandwidth,
        processing_cols=processing_cols,
    )
    if isinstance(inner_result, list):
        folds: list[PreparedFold] = []
        for inner_fold in inner_result:
            inner_test_ids = _extract_hybrid_source_ids(inner_fold.split.test_df)
            fold_metadata = {
                "fold_index": int(inner_fold.fold_index),
                "held_out_cluster_id": int(inner_fold.held_out_cluster_id),
                "inner_strategy": inner_strategy,
                "inner_fold_metadata": inner_fold.metadata,
            }
            if "outer_fold_index" in inner_fold.metadata:
                fold_metadata["outer_fold_index"] = int(inner_fold.metadata["outer_fold_index"])
            if "outer_fold_count" in inner_fold.metadata:
                fold_metadata["outer_fold_count"] = int(inner_fold.metadata["outer_fold_count"])
            split = _make_hybrid_split(
                work_df=work_df,
                target_col=target_col,
                split_strategy=split_strategy,
                inner_strategy=inner_strategy,
                outer_test_ids=outer_test_ids,
                inner_test_ids=inner_test_ids,
                outer_test_ratio=outer_test_ratio,
                inner_test_ratio=inner_test_ratio,
                random_state=random_state,
                processing_cols=processing_cols,
                fold_metadata=fold_metadata,
            )
            folds.append(
                PreparedFold(
                    fold_index=int(inner_fold.fold_index),
                    held_out_cluster_id=int(inner_fold.held_out_cluster_id),
                    split=split,
                    metadata={
                        **fold_metadata,
                        "outer_test_size": len(outer_test_ids),
                        "inner_test_size": len(inner_test_ids),
                        "combined_test_size": int(len(outer_test_ids) + len(inner_test_ids)),
                    },
                )
            )
        return folds
    inner_test_ids = _extract_hybrid_source_ids(inner_result.test_df)
    return _make_hybrid_split(
        work_df=work_df,
        target_col=target_col,
        split_strategy=split_strategy,
        inner_strategy=inner_strategy,
        outer_test_ids=outer_test_ids,
        inner_test_ids=inner_test_ids,
        outer_test_ratio=outer_test_ratio,
        inner_test_ratio=inner_test_ratio,
        random_state=random_state,
        processing_cols=processing_cols,
    )

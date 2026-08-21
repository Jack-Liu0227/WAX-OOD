from __future__ import annotations

import hashlib
import itertools
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

from .loco_cluster_reporting import (
    FIGURE5_METHOD_MAP,
    FIGURE5_TASK_MAP,
    FOLD_COLORS,
    FOLD_LABELS,
    FOLD_ORDER,
    FORBIDDEN_FIGURE_SUFFIXES,
    METHOD_LABELS,
    METHOD_ORDER,
    MODEL_ID_BY_LABEL,
    TASK_INFO,
    TASK_ORDER,
)


PROTOCOL_ORDER: tuple[str, ...] = (
    "RandomCV",
    "LOCO",
    "Extrapolation",
    "SparseXsingle",
    "SparseXcluster",
    "SparseYsingle",
    "SparseYcluster",
)
PROTOCOL_TO_BASE_STRATEGY: dict[str, str] = {
    "RandomCV": "random_cv",
    "LOCO": "loco",
    "Extrapolation": "target_extrapolation",
    "SparseXsingle": "sparse_x_single",
    "SparseXcluster": "sparse_x_cluster",
    "SparseYsingle": "sparse_y_single",
    "SparseYcluster": "sparse_y_cluster",
}
BASE_STRATEGY_TO_PROTOCOL: dict[str, str] = {
    value: key for key, value in PROTOCOL_TO_BASE_STRATEGY.items()
}
PROTOCOL_LABELS: dict[str, str] = {
    "RandomCV": "RandomCV",
    "LOCO": "LOCO",
    "Extrapolation": "Extrapolation",
    "SparseXsingle": "SparseXsingle",
    "SparseXcluster": "SparseXcluster",
    "SparseYsingle": "SparseYsingle",
    "SparseYcluster": "SparseYcluster",
}

SCORE_ORDER: tuple[str, ...] = ("total", "composition", "processing")
SCORE_COLUMNS: dict[str, str] = {
    "total": "total_wax_intensity",
    "composition": "composition_wax_intensity",
    "processing": "processing_wax_intensity",
}
SCORE_PERCENTILE_COLUMNS: dict[str, str] = {
    score: f"{score}_wax_percentile" for score in SCORE_ORDER
}
SCORE_LABELS: dict[str, str] = {
    "total": "Total WaX",
    "composition": "Composition WaX",
    "processing": "Processing WaX",
}

FIGURE_DPI = 600
SCHEMA_VERSION = 1
ABSOLUTE_ERROR_TOLERANCE = 1.1e-4


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _finite_numeric(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all():
            raise ValueError(f"{label} contains non-finite {column!r} values")
        frame[column] = values


def _sort_frame(frame: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    rank_maps = {
        "task_id": {value: index for index, value in enumerate(TASK_ORDER)},
        "protocol": {value: index for index, value in enumerate(PROTOCOL_ORDER)},
        "method_series": {value: index for index, value in enumerate(METHOD_ORDER)},
        "score_type": {value: index for index, value in enumerate(SCORE_ORDER)},
        "fold_label": {value: index for index, value in enumerate(FOLD_ORDER)},
    }
    output = frame.copy()
    sort_columns: list[str] = []
    temporary: list[str] = []
    for column in columns:
        if column in rank_maps:
            rank_column = f"_{column}_rank"
            output[rank_column] = output[column].map(rank_maps[column])
            if output[rank_column].isna().any():
                unknown = sorted(output.loc[output[rank_column].isna(), column].unique())
                raise ValueError(f"cannot order unknown {column} values: {unknown}")
            sort_columns.append(rank_column)
            temporary.append(rank_column)
        else:
            sort_columns.append(column)
    return (
        output.sort_values(sort_columns, kind="stable")
        .drop(columns=temporary)
        .reset_index(drop=True)
    )


def load_figure5_protocol_summary(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Figure 5 task-method summary not found: {source}")
    frame = pd.read_csv(source)
    _require_columns(
        frame,
        {
            "task_id",
            "protocol",
            "method",
            "selected_model",
            "tier_spearman_error",
            "sample_n",
            "confidence_source",
        },
        "Figure 5 task-method summary",
    )
    frame = frame[frame["protocol"].astype(str).isin(PROTOCOL_ORDER)].copy()
    frame["figure5_task_id"] = frame["task_id"].astype(str)
    frame["task_id"] = frame["figure5_task_id"].map(FIGURE5_TASK_MAP)
    frame["method_series"] = frame["method"].map(FIGURE5_METHOD_MAP)
    frame["model_id"] = frame["selected_model"].map(MODEL_ID_BY_LABEL)
    frame["base_strategy"] = frame["protocol"].map(PROTOCOL_TO_BASE_STRATEGY)
    for label, values, source_column in (
        ("task_id", frame["task_id"], "figure5_task_id"),
        ("method_series", frame["method_series"], "method"),
        ("model_id", frame["model_id"], "selected_model"),
        ("base_strategy", frame["base_strategy"], "protocol"),
    ):
        if values.isna().any():
            unknown = sorted(frame.loc[values.isna(), source_column].astype(str).unique())
            raise ValueError(f"Figure 5 summary has unmapped {label}: {unknown}")
    _finite_numeric(frame, ("sample_n",), "Figure 5 summary")
    confidence = pd.to_numeric(frame["tier_spearman_error"], errors="coerce")
    if np.isinf(confidence.to_numpy(dtype=float)).any():
        raise ValueError("Figure 5 summary contains infinite tier_spearman_error values")
    frame["tier_spearman_error"] = confidence
    if not np.allclose(frame["sample_n"], np.round(frame["sample_n"])):
        raise ValueError("Figure 5 sample_n values must be integers")
    frame["expected_sample_n"] = frame["sample_n"].astype(int)
    if frame["expected_sample_n"].lt(3).any():
        raise ValueError("Figure 5 rows must contain at least three samples")
    duplicated = frame.duplicated(["task_id", "protocol", "method_series"], keep=False)
    if duplicated.any():
        keys = frame.loc[
            duplicated, ["task_id", "protocol", "method_series"]
        ].to_dict("records")
        raise ValueError(f"Figure 5 summary has duplicate task-protocol-method rows: {keys}")
    model_duplicates = frame.duplicated(["task_id", "protocol", "model_id"], keep=False)
    if model_duplicates.any():
        keys = frame.loc[
            model_duplicates, ["task_id", "protocol", "model_id"]
        ].to_dict("records")
        raise ValueError(f"Figure 5 methods map to duplicate selected models: {keys}")
    expected_rows = len(TASK_ORDER) * len(PROTOCOL_ORDER) * len(METHOD_ORDER)
    if len(frame) != expected_rows:
        raise ValueError(
            "Figure 5 summary must contain exactly 8 tasks x 7 protocols x 6 methods; "
            f"found {len(frame)} rows"
        )
    if set(frame["task_id"]) != set(TASK_ORDER):
        raise ValueError("Figure 5 summary does not contain the expected eight tasks")
    if set(frame["protocol"]) != set(PROTOCOL_ORDER):
        raise ValueError("Figure 5 summary does not contain the expected seven protocols")
    if set(frame["method_series"]) != set(METHOD_ORDER):
        raise ValueError("Figure 5 summary does not contain the expected six methods")
    task_sizes = frame.groupby(["task_id", "protocol"], sort=False)[
        "expected_sample_n"
    ].nunique()
    if task_sizes.ne(1).any():
        raise ValueError("Figure 5 sample_n must agree across methods within task/protocol")
    frame["task_label"] = frame["task_id"].map(lambda value: TASK_INFO[value][0])
    frame["target_unit"] = frame["task_id"].map(lambda value: TASK_INFO[value][1])
    frame["method_label"] = frame["method_series"].map(METHOD_LABELS)
    return _sort_frame(
        frame.rename(columns={"tier_spearman_error": "confidence_rho"})[
            [
                "figure5_task_id",
                "task_id",
                "task_label",
                "target_unit",
                "protocol",
                "base_strategy",
                "method_series",
                "method_label",
                "model_id",
                "selected_model",
                "confidence_rho",
                "expected_sample_n",
                "confidence_source",
            ]
        ],
        ("task_id", "protocol", "method_series"),
    )


def load_wax_error_samples(database: str | Path, analysis_id: str) -> pd.DataFrame:
    database_path = Path(database)
    if not database_path.is_file():
        raise FileNotFoundError(f"local-support database not found: {database_path}")
    with duckdb.connect(str(database_path), read_only=True) as connection:
        run = connection.execute(
            """
            SELECT attribution_mode, status
            FROM analysis_runs
            WHERE analysis_id = ?
            """,
            [analysis_id],
        ).fetchdf()
        if len(run) != 1:
            raise ValueError(f"expected one analysis run for {analysis_id!r}; found {len(run)}")
        if run.iloc[0]["attribution_mode"] != "coupling_conditioned":
            raise ValueError("WaX-error relationship requires coupling_conditioned attribution")
        if run.iloc[0]["status"] != "complete":
            raise ValueError(f"analysis run {analysis_id!r} is not complete")
        frame = connection.execute(
            """
            SELECT v.task_id, v.base_strategy, v.strategy_family, v.fold_label,
                   v.split_id, v.model_id, v.sample_id, v.y_true, v.y_pred,
                   v.absolute_error, v.wax_distance, v.sample_wax_intensity,
                   v.composition_wax_relevance, v.process_wax_relevance,
                   s.test_n
            FROM v_samples AS v
            INNER JOIN splits AS s USING (split_id)
            WHERE v.analysis_id = ?
              AND v.base_strategy IN (
                  'random_cv', 'loco', 'target_extrapolation',
                  'sparse_x_single', 'sparse_x_cluster',
                  'sparse_y_single', 'sparse_y_cluster'
              )
            """,
            [analysis_id],
        ).fetchdf()
    if frame.empty:
        raise ValueError(f"analysis run {analysis_id!r} has no supported sample rows")
    frame["protocol"] = frame["base_strategy"].map(BASE_STRATEGY_TO_PROTOCOL)
    if frame["protocol"].isna().any():
        unknown = sorted(frame.loc[frame["protocol"].isna(), "base_strategy"].unique())
        raise ValueError(f"local-support data has unmapped base strategies: {unknown}")
    _finite_numeric(
        frame,
        (
            "y_true",
            "y_pred",
            "absolute_error",
            "wax_distance",
            "sample_wax_intensity",
            "composition_wax_relevance",
            "process_wax_relevance",
            "test_n",
        ),
        "local-support samples",
    )
    if not np.allclose(frame["test_n"], np.round(frame["test_n"])):
        raise ValueError("local-support test_n values must be integers")
    frame["test_n"] = frame["test_n"].astype(int)
    nonnegative = (
        "absolute_error",
        "wax_distance",
        "sample_wax_intensity",
        "composition_wax_relevance",
        "process_wax_relevance",
    )
    if any(frame[column].lt(-1e-12).any() for column in nonnegative):
        raise ValueError("WaX scores, relevance values, and absolute errors must be non-negative")
    expected_error = np.abs(frame["y_true"] - frame["y_pred"])
    if not np.allclose(
        frame["absolute_error"], expected_error, rtol=0.0, atol=ABSOLUTE_ERROR_TOLERANCE
    ):
        raise ValueError("absolute_error does not match abs(y_true - y_pred)")
    zero_distance = frame["wax_distance"].eq(0.0)
    if (
        frame.loc[zero_distance, ["composition_wax_relevance", "process_wax_relevance"]]
        .abs()
        .gt(1e-12)
        .any(axis=None)
    ):
        raise ValueError("zero-distance splits contain non-zero role relevance")
    scale = np.divide(
        frame["test_n"].to_numpy(dtype=float),
        frame["wax_distance"].to_numpy(dtype=float),
        out=np.zeros(len(frame), dtype=float),
        where=frame["wax_distance"].to_numpy(dtype=float) > 0.0,
    )
    frame["total_wax_intensity"] = frame.pop("sample_wax_intensity")
    frame["composition_wax_intensity"] = (
        scale * frame["composition_wax_relevance"].to_numpy(dtype=float)
    )
    frame["processing_wax_intensity"] = (
        scale * frame["process_wax_relevance"].to_numpy(dtype=float)
    )
    role_sum = frame["composition_wax_intensity"] + frame["processing_wax_intensity"]
    if not np.allclose(
        frame["total_wax_intensity"], role_sum, rtol=1e-9, atol=1e-10
    ):
        maximum = float(np.max(np.abs(frame["total_wax_intensity"] - role_sum)))
        raise ValueError(f"role-specific WaX intensities do not sum to total; max diff={maximum}")
    frame["sample_id"] = frame["sample_id"].astype(str)
    if frame["sample_id"].str.strip().eq("").any():
        raise ValueError("local-support samples contain blank sample IDs")
    duplicates = frame.duplicated(
        ["task_id", "protocol", "model_id", "sample_id"], keep=False
    )
    if duplicates.any():
        example = frame.loc[
            duplicates,
            ["task_id", "protocol", "model_id", "sample_id", "fold_label"],
        ].head(10)
        raise ValueError(
            "sample IDs must be unique across folds within task/protocol/model; "
            f"duplicates include {example.to_dict('records')}"
        )
    identity_columns = [
        "y_true",
        "test_n",
        "total_wax_intensity",
        "composition_wax_intensity",
        "processing_wax_intensity",
    ]
    variation = frame.groupby(
        ["task_id", "protocol", "split_id", "sample_id"], sort=False
    )[identity_columns].nunique(dropna=False)
    if variation.gt(1).any(axis=None):
        raise ValueError("sample identity, target, or WaX scores vary across models")
    return frame[
        [
            "task_id",
            "protocol",
            "base_strategy",
            "strategy_family",
            "fold_label",
            "split_id",
            "model_id",
            "sample_id",
            "y_true",
            "y_pred",
            "absolute_error",
            "test_n",
            "total_wax_intensity",
            "composition_wax_intensity",
            "processing_wax_intensity",
        ]
    ].copy()


def align_selected_wax_error_samples(
    samples: pd.DataFrame,
    selection: pd.DataFrame,
) -> pd.DataFrame:
    aligned = samples.merge(
        selection,
        on=["task_id", "protocol", "base_strategy", "model_id"],
        how="inner",
        validate="many_to_one",
    )
    if aligned.empty:
        raise ValueError("Figure 5 model selections do not match local-support rows")
    expected_keys = set(
        zip(
            selection["task_id"],
            selection["protocol"],
            selection["method_series"],
            strict=True,
        )
    )
    found_keys = set(
        zip(
            aligned["task_id"],
            aligned["protocol"],
            aligned["method_series"],
            strict=True,
        )
    )
    missing = sorted(expected_keys.difference(found_keys))
    if missing:
        raise ValueError(f"selected Figure 5 models are missing from local-support data: {missing}")
    duplicates = aligned.duplicated(
        ["task_id", "protocol", "method_series", "sample_id"], keep=False
    )
    if duplicates.any():
        example = aligned.loc[
            duplicates,
            ["task_id", "protocol", "method_series", "sample_id", "fold_label"],
        ].head(10)
        raise ValueError(
            "selected samples must be unique across folds; duplicates include "
            f"{example.to_dict('records')}"
        )
    for (task_id, protocol, method), group in aligned.groupby(
        ["task_id", "protocol", "method_series"], sort=False
    ):
        expected_n = int(group["expected_sample_n"].iloc[0])
        if len(group) != expected_n or group["sample_id"].nunique() != expected_n:
            raise ValueError(
                f"{task_id}/{protocol}/{method} sample mismatch: "
                f"local-support={len(group)}, Figure 5={expected_n}"
            )
        if protocol == "LOCO" and set(group["fold_label"].astype(str)) != set(FOLD_ORDER):
            raise ValueError(f"{task_id}/{method} must contain all five LOCO folds")
        if group["absolute_error"].nunique() < 2:
            raise ValueError(f"{task_id}/{protocol}/{method} has constant absolute error")
    sample_alignment = aligned.groupby(
        ["task_id", "protocol", "sample_id"], sort=False
    ).agg(method_n=("method_series", "nunique"), y_true_n=("y_true", "nunique"))
    if sample_alignment["method_n"].ne(len(METHOD_ORDER)).any():
        raise ValueError("methods do not share identical sample IDs within task/protocol")
    if sample_alignment["y_true_n"].ne(1).any():
        raise ValueError("methods do not share identical true targets within task/protocol")
    grouping = ["task_id", "protocol", "method_series"]
    for score, column in SCORE_COLUMNS.items():
        aligned[SCORE_PERCENTILE_COLUMNS[score]] = aligned.groupby(grouping, sort=False)[
            column
        ].rank(method="average", pct=True)
    aligned["error_percentile"] = aligned.groupby(grouping, sort=False)[
        "absolute_error"
    ].rank(method="average", pct=True)
    return _sort_frame(
        aligned,
        ("task_id", "protocol", "method_series", "split_id", "sample_id"),
    )


def _spearman_result(
    x: pd.Series,
    y: pd.Series,
    *,
    minimum_n: int = 3,
) -> tuple[float, bool, str]:
    if len(x) < minimum_n:
        return np.nan, False, f"fewer_than_{minimum_n}_samples"
    if x.nunique(dropna=False) < 2:
        return np.nan, False, "constant_wax_score"
    if y.nunique(dropna=False) < 2:
        return np.nan, False, "constant_absolute_error"
    result = stats.spearmanr(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
    value = float(result.statistic)
    if not np.isfinite(value):
        return np.nan, False, "non_finite_spearman"
    return value, True, ""


def build_loco_fold_correlations(aligned: pd.DataFrame) -> pd.DataFrame:
    loco = aligned[aligned["protocol"].eq("LOCO")]
    records: list[dict[str, Any]] = []
    for (task_id, method, fold), group in loco.groupby(
        ["task_id", "method_series", "fold_label"], sort=False
    ):
        for score in SCORE_ORDER:
            rho, valid, reason = _spearman_result(
                group[SCORE_COLUMNS[score]], group["absolute_error"]
            )
            records.append(
                {
                    "task_id": task_id,
                    "task_label": group["task_label"].iloc[0],
                    "method_series": method,
                    "method_label": group["method_label"].iloc[0],
                    "selected_model": group["selected_model"].iloc[0],
                    "fold_label": fold,
                    "score_type": score,
                    "sample_n": len(group),
                    "score_unique_n": group[SCORE_COLUMNS[score]].nunique(),
                    "fold_rho": rho,
                    "valid": valid,
                    "invalid_reason": reason,
                }
            )
    output = _sort_frame(
        pd.DataFrame.from_records(records),
        ("task_id", "method_series", "fold_label", "score_type"),
    )
    expected = len(TASK_ORDER) * len(METHOD_ORDER) * len(FOLD_ORDER) * len(SCORE_ORDER)
    if len(output) != expected:
        raise ValueError(f"expected {expected} LOCO fold correlations; found {len(output)}")
    return output


def build_task_method_protocol_correlations(
    aligned: pd.DataFrame,
    fold_correlations: pd.DataFrame,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for (task_id, protocol, method), group in aligned.groupby(
        ["task_id", "protocol", "method_series"], sort=False
    ):
        for score in SCORE_ORDER:
            rho, valid, reason = _spearman_result(
                group[SCORE_COLUMNS[score]], group["absolute_error"]
            )
            fold_equal = np.nan
            valid_fold_count = 0
            if protocol == "LOCO":
                selected = fold_correlations[
                    fold_correlations["task_id"].eq(task_id)
                    & fold_correlations["method_series"].eq(method)
                    & fold_correlations["score_type"].eq(score)
                ]
                valid_folds = selected[selected["valid"]]
                valid_fold_count = len(valid_folds)
                if valid_fold_count:
                    fold_equal = float(valid_folds["fold_rho"].mean())
            records.append(
                {
                    "task_id": task_id,
                    "task_label": group["task_label"].iloc[0],
                    "protocol": protocol,
                    "base_strategy": group["base_strategy"].iloc[0],
                    "method_series": method,
                    "method_label": group["method_label"].iloc[0],
                    "model_id": group["model_id"].iloc[0],
                    "selected_model": group["selected_model"].iloc[0],
                    "confidence_source": group["confidence_source"].iloc[0],
                    "confidence_rho": float(group["confidence_rho"].iloc[0]),
                    "score_type": score,
                    "sample_n": len(group),
                    "fold_count": group["fold_label"].nunique(),
                    "score_unique_n": group[SCORE_COLUMNS[score]].nunique(),
                    "pooled_rho": rho,
                    "valid": valid,
                    "invalid_reason": reason,
                    "fold_equal_rho": fold_equal,
                    "valid_fold_count": valid_fold_count,
                }
            )
    output = _sort_frame(
        pd.DataFrame.from_records(records),
        ("task_id", "protocol", "method_series", "score_type"),
    )
    expected = len(TASK_ORDER) * len(PROTOCOL_ORDER) * len(METHOD_ORDER) * len(SCORE_ORDER)
    if len(output) != expected:
        raise ValueError(f"expected {expected} task-method-protocol correlations; found {len(output)}")
    return output


def _partial_spearman_result(
    target: pd.Series,
    error: pd.Series,
    control: pd.Series,
) -> tuple[float, bool, str]:
    if len(target) < 4:
        return np.nan, False, "fewer_than_4_samples"
    if target.nunique(dropna=False) < 2:
        return np.nan, False, "constant_target_score"
    if error.nunique(dropna=False) < 2:
        return np.nan, False, "constant_absolute_error"
    if control.nunique(dropna=False) < 2:
        return np.nan, False, "constant_control_score"
    target_rank = stats.rankdata(target.to_numpy(dtype=float))
    error_rank = stats.rankdata(error.to_numpy(dtype=float))
    control_rank = stats.rankdata(control.to_numpy(dtype=float))
    design = np.column_stack([np.ones(len(control_rank)), control_rank])
    target_residual = target_rank - design @ np.linalg.lstsq(
        design, target_rank, rcond=None
    )[0]
    error_residual = error_rank - design @ np.linalg.lstsq(
        design, error_rank, rcond=None
    )[0]
    if np.std(target_residual) <= 1e-12 or np.std(error_residual) <= 1e-12:
        return np.nan, False, "degenerate_rank_residual"
    value = float(stats.pearsonr(target_residual, error_residual).statistic)
    if not np.isfinite(value):
        return np.nan, False, "non_finite_partial_spearman"
    return value, True, ""


def build_role_partial_correlations(aligned: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    relationships = (
        ("composition", "processing"),
        ("processing", "composition"),
    )
    for (task_id, protocol, method), group in aligned.groupby(
        ["task_id", "protocol", "method_series"], sort=False
    ):
        for target_score, control_score in relationships:
            rho, valid, reason = _partial_spearman_result(
                group[SCORE_COLUMNS[target_score]],
                group["absolute_error"],
                group[SCORE_COLUMNS[control_score]],
            )
            records.append(
                {
                    "task_id": task_id,
                    "task_label": group["task_label"].iloc[0],
                    "protocol": protocol,
                    "method_series": method,
                    "method_label": group["method_label"].iloc[0],
                    "selected_model": group["selected_model"].iloc[0],
                    "target_score": target_score,
                    "control_score": control_score,
                    "sample_n": len(group),
                    "partial_rho": rho,
                    "valid": valid,
                    "invalid_reason": reason,
                }
            )
    output = _sort_frame(
        pd.DataFrame.from_records(records).rename(columns={"target_score": "score_type"}),
        ("task_id", "protocol", "method_series", "score_type"),
    ).rename(columns={"score_type": "target_score"})
    expected = len(TASK_ORDER) * len(PROTOCOL_ORDER) * len(METHOD_ORDER) * 2
    if len(output) != expected:
        raise ValueError(f"expected {expected} partial correlations; found {len(output)}")
    return output


def _bootstrap_ci(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    if len(finite) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(finite), size=(draws, len(finite)))
    means = finite[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _sign_flip_p(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) < 2:
        return np.nan
    observed = abs(float(finite.mean()))
    statistics = [
        abs(float(np.mean(finite * np.asarray(signs, dtype=float))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(finite))
    ]
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def build_task_equal_protocol_summary(
    correlations: pd.DataFrame,
    *,
    bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    grouped = correlations.groupby(
        ["protocol", "method_series", "score_type"], sort=False
    )
    for group_index, ((protocol, method, score), group) in enumerate(grouped):
        valid = group[group["valid"] & group["pooled_rho"].notna()]
        values = valid["pooled_rho"].to_numpy(dtype=float)
        ci_low, ci_high = _bootstrap_ci(values, bootstrap, seed + group_index)
        records.append(
            {
                "protocol": protocol,
                "method_series": method,
                "method_label": METHOD_LABELS[method],
                "score_type": score,
                "task_count": len(TASK_ORDER),
                "valid_task_count": len(valid),
                "mean_rho": float(values.mean()) if len(values) else np.nan,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "sign_flip_p": _sign_flip_p(values),
                "positive_task_count": int(np.sum(values > 0.0)),
                "negative_task_count": int(np.sum(values < 0.0)),
            }
        )
    output = _sort_frame(
        pd.DataFrame.from_records(records),
        ("protocol", "method_series", "score_type"),
    )
    expected = len(PROTOCOL_ORDER) * len(METHOD_ORDER) * len(SCORE_ORDER)
    if len(output) != expected:
        raise ValueError(f"expected {expected} task-equal summaries; found {len(output)}")
    return output


def build_loco_wax_confidence_comparison(correlations: pd.DataFrame) -> pd.DataFrame:
    output = correlations[
        correlations["protocol"].eq("LOCO") & correlations["score_type"].eq("total")
    ].copy()
    if len(output) != len(TASK_ORDER) * len(METHOD_ORDER):
        raise ValueError("LOCO total-WaX comparison must contain 8 tasks x 6 methods")
    if not output["valid"].all():
        invalid = output.loc[
            ~output["valid"], ["task_id", "method_series", "invalid_reason"]
        ].to_dict("records")
        raise ValueError(f"LOCO total WaX contains invalid correlations: {invalid}")
    if output["confidence_rho"].isna().any():
        raise ValueError("LOCO confidence correlations must be finite for the delta panel")
    output["wax_minus_confidence"] = output["pooled_rho"] - output["confidence_rho"]
    return _sort_frame(
        output.rename(columns={"pooled_rho": "total_wax_rho"})[
            [
                "task_id",
                "task_label",
                "method_series",
                "method_label",
                "model_id",
                "selected_model",
                "sample_n",
                "confidence_rho",
                "total_wax_rho",
                "fold_equal_rho",
                "wax_minus_confidence",
            ]
        ],
        ("task_id", "method_series"),
    )


def _apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "font.size": 7,
            "axes.titlesize": 9,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{destination.stem}.",
        suffix=destination.suffix,
        dir=destination.parent,
    )
    os.close(descriptor)
    return Path(raw_path)


def _save_png(figure: plt.Figure, destination: Path, *, dpi: int) -> None:
    if destination.suffix.lower() != ".png":
        raise ValueError(f"figure destination must use a .png suffix: {destination}")
    temporary = _temporary_path(destination)
    try:
        figure.savefig(temporary, dpi=dpi, format="png", bbox_inches="tight")
        if temporary.stat().st_size == 0:
            raise RuntimeError(f"empty figure generated for {destination}")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_to_csv(frame: pd.DataFrame, destination: Path) -> None:
    temporary = _temporary_path(destination)
    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(text: str, destination: Path) -> None:
    temporary = _temporary_path(destination)
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _annotate_heatmap(
    axis: plt.Axes,
    values: pd.DataFrame,
    counts: pd.DataFrame | None = None,
) -> None:
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = float(values.iloc[row, column])
            if not np.isfinite(value):
                label = "NA"
                color = "#555555"
            else:
                label = f"{value:.2f}"
                if counts is not None:
                    label += f"\n{int(counts.iloc[row, column])}/8"
                color = "white" if abs(value) >= 0.58 else "#222222"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=5.8,
                color=color,
            )


def _draw_protocol_heatmap(
    axis: plt.Axes,
    summary: pd.DataFrame,
    score_type: str,
    *,
    title: str,
    panel_label: str | None = None,
) -> mpl.image.AxesImage:
    selected = summary[summary["score_type"].eq(score_type)]
    values = (
        selected.pivot(index="method_series", columns="protocol", values="mean_rho")
        .reindex(index=METHOD_ORDER, columns=PROTOCOL_ORDER)
    )
    counts = (
        selected.pivot(
            index="method_series", columns="protocol", values="valid_task_count"
        )
        .reindex(index=METHOD_ORDER, columns=PROTOCOL_ORDER)
    )
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("#E6E6E6")
    image = axis.imshow(
        np.ma.masked_invalid(values.to_numpy(dtype=float)),
        cmap=cmap,
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
    )
    axis.set_xticks(
        np.arange(len(PROTOCOL_ORDER)),
        [PROTOCOL_LABELS[value] for value in PROTOCOL_ORDER],
        rotation=38,
        ha="right",
    )
    axis.set_yticks(
        np.arange(len(METHOD_ORDER)),
        [METHOD_LABELS[value] for value in METHOD_ORDER],
    )
    axis.set_title(title, pad=7)
    _annotate_heatmap(axis, values, counts)
    axis.spines[:].set_visible(True)
    axis.spines[:].set_linewidth(0.55)
    if panel_label is not None:
        axis.text(
            -0.10,
            1.035,
            panel_label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )
    return image


def _draw_task_protocol_heatmap(
    axis: plt.Axes,
    correlations: pd.DataFrame,
    task_id: str,
    score_type: str,
    *,
    title: str,
    panel_label: str,
) -> mpl.image.AxesImage:
    selected = correlations[
        correlations["task_id"].eq(task_id)
        & correlations["score_type"].eq(score_type)
    ]
    values = (
        selected.pivot(index="method_series", columns="protocol", values="pooled_rho")
        .reindex(index=METHOD_ORDER, columns=PROTOCOL_ORDER)
    )
    cmap = mpl.colormaps["RdBu_r"].copy()
    cmap.set_bad("#E6E6E6")
    image = axis.imshow(
        np.ma.masked_invalid(values.to_numpy(dtype=float)),
        cmap=cmap,
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
    )
    axis.set_xticks(
        np.arange(len(PROTOCOL_ORDER)),
        [PROTOCOL_LABELS[value] for value in PROTOCOL_ORDER],
        rotation=38,
        ha="right",
    )
    axis.set_yticks(
        np.arange(len(METHOD_ORDER)),
        [METHOD_LABELS[value] for value in METHOD_ORDER],
    )
    axis.set_title(title, pad=7)
    _annotate_heatmap(axis, values)
    axis.spines[:].set_visible(True)
    axis.spines[:].set_linewidth(0.55)
    axis.text(
        -0.10,
        1.035,
        panel_label,
        transform=axis.transAxes,
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )
    return image


def _draw_delta_heatmap(
    axis: plt.Axes,
    comparison: pd.DataFrame,
    *,
    title: str,
    panel_label: str | None = None,
) -> mpl.image.AxesImage:
    values = (
        comparison.pivot(
            index="method_series", columns="task_id", values="wax_minus_confidence"
        )
        .reindex(index=METHOD_ORDER, columns=TASK_ORDER)
    )
    image = axis.imshow(
        values.to_numpy(dtype=float),
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        aspect="auto",
    )
    axis.set_xticks(
        np.arange(len(TASK_ORDER)),
        [
            "Matbench\nSteel-YS" if value == "matbench_steel_ys" else TASK_INFO[value][0]
            for value in TASK_ORDER
        ],
        rotation=35,
        ha="right",
    )
    axis.set_yticks(
        np.arange(len(METHOD_ORDER)),
        [METHOD_LABELS[value] for value in METHOD_ORDER],
    )
    axis.set_title(title, pad=7)
    _annotate_heatmap(axis, values)
    axis.spines[:].set_visible(True)
    axis.spines[:].set_linewidth(0.55)
    if panel_label is not None:
        axis.text(
            -0.10,
            1.035,
            panel_label,
            transform=axis.transAxes,
            fontsize=10,
            fontweight="bold",
            va="bottom",
        )
    return image


def write_overview_figures(
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    output_dir: Path,
    *,
    dpi: int = FIGURE_DPI,
) -> list[Path]:
    _apply_style()
    panels_dir = output_dir / "panels"
    outputs: list[Path] = []
    panel_specs = (
        ("total", "panel_a_total_wax_error.png", "a", "Total WaX-error correlation"),
        (
            "composition",
            "panel_b_composition_wax_error.png",
            "b",
            "Composition WaX-error correlation",
        ),
        (
            "processing",
            "panel_c_processing_wax_error.png",
            "c",
            "Processing WaX-error correlation",
        ),
    )
    for score, filename, label, title in panel_specs:
        figure, axis = plt.subplots(figsize=(7.2, 4.1))
        image = _draw_protocol_heatmap(
            axis, summary, score, title=title, panel_label=label
        )
        colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
        colorbar.set_label("Task-equal mean Spearman rho")
        figure.tight_layout(pad=1.0)
        destination = panels_dir / filename
        _save_png(figure, destination, dpi=dpi)
        plt.close(figure)
        outputs.append(destination)

    figure, axis = plt.subplots(figsize=(7.6, 4.1))
    image = _draw_delta_heatmap(
        axis,
        comparison,
        title="LOCO: total WaX minus confidence error-ranking rho",
        panel_label="d",
    )
    colorbar = figure.colorbar(image, ax=axis, fraction=0.035, pad=0.025)
    colorbar.set_label("Delta rho (WaX - confidence)")
    figure.tight_layout(pad=1.0)
    delta_destination = panels_dir / "panel_d_loco_wax_minus_confidence.png"
    _save_png(figure, delta_destination, dpi=dpi)
    plt.close(figure)
    outputs.append(delta_destination)

    figure = plt.figure(figsize=(10.8, 8.8))
    grid = figure.add_gridspec(
        3,
        3,
        width_ratios=(1.0, 1.0, 0.035),
        height_ratios=(1.0, 1.0, 1.0),
        left=0.11,
        right=0.94,
        bottom=0.14,
        top=0.96,
        wspace=0.34,
        hspace=0.55,
    )
    total_axis = figure.add_subplot(grid[0, :2])
    composition_axis = figure.add_subplot(grid[1, 0])
    processing_axis = figure.add_subplot(grid[1, 1])
    delta_axis = figure.add_subplot(grid[2, :2])
    color_axis = figure.add_subplot(grid[:, 2])
    image = _draw_protocol_heatmap(
        total_axis,
        summary,
        "total",
        title="Total WaX-error correlation",
        panel_label="a",
    )
    _draw_protocol_heatmap(
        composition_axis,
        summary,
        "composition",
        title="Composition WaX-error correlation",
        panel_label="b",
    )
    _draw_protocol_heatmap(
        processing_axis,
        summary,
        "processing",
        title="Processing WaX-error correlation",
        panel_label="c",
    )
    _draw_delta_heatmap(
        delta_axis,
        comparison,
        title="LOCO: total WaX minus confidence error-ranking rho",
        panel_label="d",
    )
    colorbar = figure.colorbar(image, cax=color_axis)
    colorbar.set_label("Spearman rho or delta rho")
    figure.text(
        0.11,
        0.018,
        "Cells in a-c report the task-equal mean and valid tasks/8. Positive rho means "
        "higher WaX ranks higher absolute error; positive d means WaX exceeds confidence.",
        fontsize=6.2,
        color="#444444",
    )
    overview_destination = output_dir / "figure_wax_error_overview.png"
    _save_png(figure, overview_destination, dpi=dpi)
    plt.close(figure)
    outputs.insert(0, overview_destination)
    return outputs


def write_task_protocol_overview_figures(
    correlations: pd.DataFrame,
    output_dir: Path,
    *,
    dpi: int = FIGURE_DPI,
) -> list[Path]:
    _apply_style()
    outputs: list[Path] = []
    for task_id in TASK_ORDER:
        figure = plt.figure(figsize=(10.8, 6.4))
        grid = figure.add_gridspec(
            2,
            3,
            width_ratios=(1.0, 1.0, 0.035),
            height_ratios=(1.0, 1.0),
            left=0.11,
            right=0.94,
            bottom=0.16,
            top=0.90,
            wspace=0.34,
            hspace=0.62,
        )
        total_axis = figure.add_subplot(grid[0, :2])
        composition_axis = figure.add_subplot(grid[1, 0])
        processing_axis = figure.add_subplot(grid[1, 1])
        color_axis = figure.add_subplot(grid[:, 2])
        image = _draw_task_protocol_heatmap(
            total_axis,
            correlations,
            task_id,
            "total",
            title="Total WaX-error correlation",
            panel_label="a",
        )
        _draw_task_protocol_heatmap(
            composition_axis,
            correlations,
            task_id,
            "composition",
            title="Composition WaX-error correlation",
            panel_label="b",
        )
        _draw_task_protocol_heatmap(
            processing_axis,
            correlations,
            task_id,
            "processing",
            title="Processing WaX-error correlation",
            panel_label="c",
        )
        colorbar = figure.colorbar(image, cax=color_axis)
        colorbar.set_label("Sample-level Spearman rho")
        figure.suptitle(
            f"{TASK_INFO[task_id][0]}: WaX-error relationship by OOD protocol",
            y=0.985,
            fontsize=10,
        )
        figure.text(
            0.11,
            0.025,
            "Each cell is the within-task Spearman correlation between sample WaX "
            "intensity and absolute error. Grey NA cells have no varying role score.",
            fontsize=6.2,
            color="#444444",
        )
        destination = output_dir / f"figure_wax_error_overview_{task_id}.png"
        _save_png(figure, destination, dpi=dpi)
        plt.close(figure)
        outputs.append(destination)
    return outputs


def _format_rho(value: Any) -> str:
    numeric = float(value)
    return f"{numeric:.2f}" if np.isfinite(numeric) else "NA"


def write_loco_task_figures(
    aligned: pd.DataFrame,
    correlations: pd.DataFrame,
    output_dir: Path,
    *,
    dpi: int = FIGURE_DPI,
) -> list[Path]:
    _apply_style()
    loco = aligned[aligned["protocol"].eq("LOCO")]
    outputs: list[Path] = []
    for score in SCORE_ORDER:
        percentile_column = SCORE_PERCENTILE_COLUMNS[score]
        score_correlations = correlations[
            correlations["protocol"].eq("LOCO")
            & correlations["score_type"].eq(score)
        ]
        role_dir = output_dir / score
        for task_id in TASK_ORDER:
            task_samples = loco[loco["task_id"].eq(task_id)]
            task_correlations = score_correlations[
                score_correlations["task_id"].eq(task_id)
            ].set_index("method_series")
            figure, axes = plt.subplots(
                2, 3, figsize=(8.2, 5.7), sharex=True, sharey=True
            )
            for axis, method in zip(axes.ravel(), METHOD_ORDER, strict=True):
                group = task_samples[task_samples["method_series"].eq(method)]
                row = task_correlations.loc[method]
                for fold in FOLD_ORDER:
                    selected = group[group["fold_label"].astype(str).eq(fold)]
                    axis.scatter(
                        selected[percentile_column],
                        selected["error_percentile"],
                        s=7,
                        alpha=0.38,
                        color=FOLD_COLORS[fold],
                        edgecolors="none",
                        rasterized=True,
                    )
                if bool(row["valid"]):
                    x = group[percentile_column].to_numpy(dtype=float)
                    y = group["error_percentile"].to_numpy(dtype=float)
                    slope, intercept = np.polyfit(x, y, 1)
                    line_x = np.asarray([0.0, 1.0])
                    axis.plot(
                        line_x,
                        intercept + slope * line_x,
                        color="#222222",
                        linewidth=0.8,
                    )
                axis.axhline(0.5, color="#BBBBBB", linewidth=0.45, linestyle=":")
                axis.axvline(0.5, color="#BBBBBB", linewidth=0.45, linestyle=":")
                axis.set_xlim(0.0, 1.0)
                axis.set_ylim(0.0, 1.0)
                axis.set_xticks((0.0, 0.5, 1.0))
                axis.set_yticks((0.0, 0.5, 1.0))
                axis.set_aspect("equal", adjustable="box")
                axis.set_title(
                    f"{METHOD_LABELS[method]}\n{row['selected_model']}", pad=4
                )
                axis.text(
                    0.03,
                    0.97,
                    f"{SCORE_LABELS[score]} rho {_format_rho(row['pooled_rho'])} | "
                    f"conf. {float(row['confidence_rho']):.2f}\n"
                    f"fold-equal {_format_rho(row['fold_equal_rho'])} "
                    f"({int(row['valid_fold_count'])}/5) | n={int(row['sample_n'])}",
                    transform=axis.transAxes,
                    ha="left",
                    va="top",
                    fontsize=5.25,
                    bbox={
                        "facecolor": "white",
                        "edgecolor": "none",
                        "alpha": 0.80,
                        "pad": 1.35,
                    },
                )
                if not bool(row["valid"]):
                    axis.text(
                        0.5,
                        0.08,
                        str(row["invalid_reason"]).replace("_", " "),
                        transform=axis.transAxes,
                        ha="center",
                        va="bottom",
                        fontsize=5.2,
                        color="#555555",
                    )
            for axis in axes[:, 0]:
                axis.set_ylabel("Absolute-error percentile")
            for axis in axes[1, :]:
                axis.set_xlabel(f"{SCORE_LABELS[score]} percentile")
            handles = [
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    linestyle="none",
                    markersize=4,
                    markerfacecolor=FOLD_COLORS[fold],
                    markeredgecolor="none",
                    label=FOLD_LABELS[fold],
                )
                for fold in FOLD_ORDER
            ]
            figure.legend(
                handles=handles,
                loc="upper center",
                ncol=5,
                bbox_to_anchor=(0.5, 0.93),
            )
            figure.suptitle(
                f"{TASK_INFO[task_id][0]}: LOCO {SCORE_LABELS[score]}-error ranking",
                y=0.985,
                fontsize=9,
            )
            figure.text(
                0.5,
                0.017,
                "Pooled rho combines five disjoint LOCO clusters; fold-equal is a "
                "sensitivity estimate. * Retrospective family envelope.",
                ha="center",
                fontsize=5.7,
                color="#444444",
            )
            figure.tight_layout(rect=(0.03, 0.055, 0.99, 0.90), h_pad=1.4, w_pad=1.0)
            destination = role_dir / f"figure_loco_{score}_wax_{task_id}.png"
            _save_png(figure, destination, dpi=dpi)
            plt.close(figure)
            outputs.append(destination)
    return outputs


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_versions() -> dict[str, str]:
    packages = ("duckdb", "matplotlib", "numpy", "pandas", "scipy")
    output: dict[str, str] = {}
    for package in packages:
        try:
            output[package] = version(package)
        except PackageNotFoundError:
            output[package] = "unknown"
    return output


def _report(
    summary: pd.DataFrame,
    comparison: pd.DataFrame,
    partial: pd.DataFrame,
) -> str:
    lines = [
        "# Calibration WaX-error relationship audit",
        "",
        "Sample-level absolute error is correlated directly with total, composition, and ",
        "processing WaX intensity. Each heatmap cell is an equal mean across valid tasks; ",
        "the sample rows are not treated as independent inference units.",
        "",
        "## Method-average protocol overview",
        "",
        "| Score | Protocol | Mean rho across methods | Valid tasks (range) |",
        "|---|---|---:|---:|",
    ]
    for score in SCORE_ORDER:
        for protocol in PROTOCOL_ORDER:
            selected = summary[
                summary["score_type"].eq(score) & summary["protocol"].eq(protocol)
            ]
            valid_counts = selected["valid_task_count"].astype(int)
            lines.append(
                f"| {SCORE_LABELS[score]} | {protocol} | "
                f"{selected['mean_rho'].mean(skipna=True):.3f} | "
                f"{valid_counts.min()}-{valid_counts.max()}/8 |"
            )
    lines.extend(
        [
            "",
            "## LOCO total WaX versus confidence",
            "",
            "| Method | Confidence rho | Total WaX rho | Delta rho | Positive tasks |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for method in METHOD_ORDER:
        selected = comparison[comparison["method_series"].eq(method)]
        lines.append(
            f"| {METHOD_LABELS[method]} | {selected['confidence_rho'].mean():.3f} | "
            f"{selected['total_wax_rho'].mean():.3f} | "
            f"{selected['wax_minus_confidence'].mean():.3f} | "
            f"{int(selected['wax_minus_confidence'].gt(0).sum())}/8 |"
        )
    invalid_partial = partial[~partial["valid"]]
    lines.extend(
        [
            "",
            "## Role-specific interpretation",
            "",
            "Composition and processing correlations are computed independently. Partial ",
            "Spearman rows are secondary association checks and are not causal estimates.",
            f" Invalid partial-correlation rows: {len(invalid_partial)} of {len(partial)}.",
            "",
        ]
    )
    return "\n".join(lines)


def _validate_outputs(root: Path, expected_figures: set[Path]) -> None:
    actual = set(root.rglob("*.png"))
    if actual != expected_figures:
        missing = sorted(str(path) for path in expected_figures.difference(actual))
        extra = sorted(str(path) for path in actual.difference(expected_figures))
        raise RuntimeError(f"figure output mismatch; missing={missing}, extra={extra}")
    forbidden = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in FORBIDDEN_FIGURE_SUFFIXES
    ]
    if forbidden:
        raise RuntimeError(f"forbidden non-PNG figure outputs found: {forbidden}")
    empty = [path for path in expected_figures if path.stat().st_size == 0]
    if empty:
        raise RuntimeError(f"empty PNG outputs found: {empty}")


def write_wax_error_relationship_report(
    database: str | Path,
    figure5_summary: str | Path,
    output_dir: str | Path,
    *,
    analysis_id: str = "local_support_v3_coupling_conditioned",
    bootstrap: int = 2_000,
    seed: int = 20_260_815,
    dpi: int = FIGURE_DPI,
) -> Path:
    if bootstrap <= 0:
        raise ValueError("bootstrap draws must be positive")
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    database_path = Path(database).resolve()
    summary_path = Path(figure5_summary).resolve()
    root = Path(output_dir).resolve()
    data_dir = root / "data"
    overview_dir = root / "figures" / "overview"
    taskwise_dir = root / "figures" / "taskwise_loco"
    task_overview_dir = root / "figures" / "taskwise_overview"
    data_dir.mkdir(parents=True, exist_ok=True)
    overview_dir.mkdir(parents=True, exist_ok=True)
    taskwise_dir.mkdir(parents=True, exist_ok=True)
    task_overview_dir.mkdir(parents=True, exist_ok=True)

    selection = load_figure5_protocol_summary(summary_path)
    samples = load_wax_error_samples(database_path, analysis_id)
    aligned = align_selected_wax_error_samples(samples, selection)
    fold_correlations = build_loco_fold_correlations(aligned)
    correlations = build_task_method_protocol_correlations(aligned, fold_correlations)
    task_equal = build_task_equal_protocol_summary(
        correlations, bootstrap=bootstrap, seed=seed
    )
    partial = build_role_partial_correlations(aligned)
    comparison = build_loco_wax_confidence_comparison(correlations)

    sample_path = data_dir / "sample_wax_error_records.csv"
    correlation_path = data_dir / "task_method_protocol_correlations.csv"
    task_equal_path = data_dir / "task_equal_protocol_summary.csv"
    fold_path = data_dir / "loco_fold_level_correlations.csv"
    comparison_path = data_dir / "loco_wax_confidence_comparison.csv"
    partial_path = data_dir / "role_partial_correlations.csv"
    _atomic_to_csv(aligned, sample_path)
    _atomic_to_csv(correlations, correlation_path)
    _atomic_to_csv(task_equal, task_equal_path)
    _atomic_to_csv(fold_correlations, fold_path)
    _atomic_to_csv(comparison, comparison_path)
    _atomic_to_csv(partial, partial_path)

    overview_figures = write_overview_figures(
        task_equal, comparison, overview_dir, dpi=dpi
    )
    task_figures = write_loco_task_figures(
        aligned, correlations, taskwise_dir, dpi=dpi
    )
    task_overview_figures = write_task_protocol_overview_figures(
        correlations, task_overview_dir, dpi=dpi
    )
    expected_figures = {
        *overview_figures,
        *task_figures,
        *task_overview_figures,
    }
    _validate_outputs(root, expected_figures)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overview": {
            "composite": str(overview_figures[0].relative_to(root)),
            "panels": [str(path.relative_to(root)) for path in overview_figures[1:]],
        },
        "taskwise_loco": {
            score: [
                str(path.relative_to(root))
                for path in task_figures
                if path.parent.name == score
            ]
            for score in SCORE_ORDER
        },
        "taskwise_overview": [
            str(path.relative_to(root)) for path in task_overview_figures
        ],
        "source_data": [
            str(path.relative_to(root))
            for path in (
                sample_path,
                correlation_path,
                task_equal_path,
                fold_path,
                comparison_path,
                partial_path,
            )
        ],
    }
    manifest_path = root / "figure_manifest.json"
    report_path = root / "report.md"
    _atomic_write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", manifest_path)
    _atomic_write_text(_report(task_equal, comparison, partial), report_path)

    config = {
        "schema_version": SCHEMA_VERSION,
        "analysis_id": analysis_id,
        "attribution_mode": "coupling_conditioned",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "database": str(database_path),
            "database_sha256": _sha256(database_path),
            "figure5_task_method_summary": str(summary_path),
            "figure5_task_method_summary_sha256": _sha256(summary_path),
        },
        "statistics": {
            "sample_error": "absolute_error = abs(y_true - y_pred)",
            "primary": "within-task sample-level Spearman(WaX intensity, absolute error)",
            "multi_fold_primary": "pool mutually exclusive test folds within task/protocol",
            "loco_sensitivity": "equal mean of valid fold-specific Spearman correlations",
            "task_aggregation": "equal mean across valid tasks for each method/protocol",
            "inference": "task bootstrap CI and exact task sign-flip",
            "role_intensity": "test_n * role_wax_relevance / wax_distance",
            "partial": "rank-residual partial Spearman controlling the other role",
            "bootstrap": int(bootstrap),
            "seed": int(seed),
        },
        "counts": {
            "tasks": len(TASK_ORDER),
            "protocols": len(PROTOCOL_ORDER),
            "methods": len(METHOD_ORDER),
            "score_types": len(SCORE_ORDER),
            "sample_rows": len(aligned),
            "task_method_protocol_correlations": len(correlations),
            "task_equal_summary_rows": len(task_equal),
            "loco_fold_correlations": len(fold_correlations),
            "loco_wax_confidence_rows": len(comparison),
            "role_partial_correlations": len(partial),
            "figures": len(expected_figures),
        },
        "orders": {
            "tasks": list(TASK_ORDER),
            "protocols": list(PROTOCOL_ORDER),
            "methods": list(METHOD_ORDER),
            "scores": list(SCORE_ORDER),
        },
        "protocol_mapping": PROTOCOL_TO_BASE_STRATEGY,
        "selected_models": selection[
            [
                "task_id",
                "protocol",
                "method_series",
                "model_id",
                "selected_model",
            ]
        ].to_dict("records"),
        "figure_contract": {
            "core_conclusion": (
                "WaX error-ranking ability is heterogeneous across tasks and protocols; "
                "composition and processing contributions require separate auditing."
            ),
            "archetype": "quantitative_grid",
            "backend": "python_matplotlib",
            "format": "png",
            "dpi": int(dpi),
            "overview_panels": {
                "a": "total WaX-error task-equal heatmap",
                "b": "composition WaX-error task-equal heatmap",
                "c": "processing WaX-error task-equal heatmap",
                "d": "LOCO taskwise total WaX minus confidence heatmap",
            },
            "taskwise_overview_panels": {
                "a": "within-task total WaX-error protocol heatmap",
                "b": "within-task composition WaX-error protocol heatmap",
                "c": "within-task processing WaX-error protocol heatmap",
            },
        },
        "environment": {
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
        "outputs": sorted(
            [
                *(str(path.relative_to(root)) for path in expected_figures),
                *(str(path.relative_to(root)) for path in data_dir.glob("*.csv")),
                "figure_manifest.json",
                "report.md",
                "run_config.json",
            ]
        ),
    }
    _atomic_write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", root / "run_config.json"
    )
    return root

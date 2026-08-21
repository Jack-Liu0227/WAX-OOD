from __future__ import annotations

import hashlib
import itertools
import json
import os
import platform
import tempfile
from importlib.metadata import version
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


TASK_ORDER: tuple[str, ...] = (
    "al_uts",
    "hea_el",
    "hea_uts",
    "matbench_steel_ys",
    "steel_el",
    "steel_uts",
    "ti_el",
    "ti_uts",
)
TASK_LABELS: dict[str, str] = {
    "al_uts": "Al-UTS",
    "hea_el": "HEA-El",
    "hea_uts": "HEA-UTS",
    "matbench_steel_ys": "Matbench Steel-YS",
    "steel_el": "Steel-El",
    "steel_uts": "Steel-UTS",
    "ti_el": "Ti-El",
    "ti_uts": "Ti-UTS",
}
FIGURE5_TASK_MAP: dict[str, str] = {
    "Al__aluminum__UTS_MPa": "al_uts",
    "HEA__hea__El": "hea_el",
    "HEA__hea__UTS_MPa": "hea_uts",
    "Matbench_Steel__matbench_steels_ood__yield_strength": "matbench_steel_ys",
    "Steel__steel__El": "steel_el",
    "Steel__steel__UTS_MPa": "steel_uts",
    "Ti__titanium__El": "ti_el",
    "Ti__titanium__UTS_MPa": "ti_uts",
}

METHOD_ORDER: tuple[str, ...] = (
    "traditional_best",
    "bert_best",
    "tabpfn25p_numeric",
    "tabpfn25p_text",
    "llmprop",
    "fewshot_gpt54",
)
FIGURE5_METHOD_MAP: dict[str, str] = {
    "Traditional-best": "traditional_best",
    "BERT-best": "bert_best",
    "TabPFN-2.5-Plus-Numeric": "tabpfn25p_numeric",
    "TabPFN-2.5-Plus-Text": "tabpfn25p_text",
    "LLM-Prop": "llmprop",
    "GPT-5.4": "fewshot_gpt54",
}
METHOD_LABELS: dict[str, str] = {
    "traditional_best": "Traditional-best*",
    "bert_best": "BERT-best*",
    "tabpfn25p_numeric": "TabPFN numeric",
    "tabpfn25p_text": "TabPFN text",
    "llmprop": "LLM-Prop",
    "fewshot_gpt54": "GPT-5.4",
}
MODEL_ID_BY_LABEL: dict[str, str] = {
    "CatBoost": "catboost",
    "LightGBM": "lightgbm",
    "MLP": "mlp",
    "RF": "sklearn_rf",
    "XGB": "xgboost",
    "MatSciBERT": "matscibert",
    "SciBERT": "scibert",
    "SteelBERT": "steelbert",
    "TabPFN-2.5-Plus-Numeric": "tabpfn25p_numeric",
    "TabPFN-2.5-Plus-Text": "tabpfn25p_text",
    "LLM-Prop": "llmprop",
    "GPT-5.4": "fewshot_gpt54",
}

FOLD_COLORS: tuple[str, ...] = (
    "#4477AA",
    "#EE6677",
    "#228833",
    "#CCBB44",
    "#66CCEE",
)
FIGURE_DPI = 600
SCHEMA_VERSION = 1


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


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    task_rank = {task: index for index, task in enumerate(TASK_ORDER)}
    method_rank = {method: index for index, method in enumerate(METHOD_ORDER)}
    output = frame.assign(
        _task_rank=frame["task_id"].map(task_rank),
        _method_rank=frame["method_series"].map(method_rank),
    ).sort_values(["_task_rank", "_method_rank"], kind="stable")
    return output.drop(columns=["_task_rank", "_method_rank"]).reset_index(drop=True)


def load_figure5_loco_summary(path: str | Path) -> pd.DataFrame:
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
    frame = frame[frame["protocol"].astype(str).eq("LOCO")].copy()
    frame["figure5_task_id"] = frame["task_id"].astype(str)
    frame["task_id"] = frame["figure5_task_id"].map(FIGURE5_TASK_MAP)
    frame["method_series"] = frame["method"].map(FIGURE5_METHOD_MAP)
    frame["model_id"] = frame["selected_model"].map(MODEL_ID_BY_LABEL)
    mappings = {
        "task_id": frame["task_id"],
        "method_series": frame["method_series"],
        "model_id": frame["model_id"],
    }
    for label, values in mappings.items():
        if values.isna().any():
            unknown_column = {
                "task_id": "figure5_task_id",
                "method_series": "method",
                "model_id": "selected_model",
            }[label]
            unknown = sorted(frame.loc[values.isna(), unknown_column].astype(str).unique())
            raise ValueError(f"Figure 5 summary has unmapped {label}: {unknown}")
    _finite_numeric(frame, ("tier_spearman_error", "sample_n"), "Figure 5 summary")
    if not np.allclose(frame["sample_n"], np.round(frame["sample_n"])):
        raise ValueError("Figure 5 sample_n values must be integers")
    frame["sample_n"] = frame["sample_n"].astype(int)
    if frame["sample_n"].lt(3).any():
        raise ValueError("Figure 5 LOCO rows must contain at least three samples")
    duplicated = frame.duplicated(["task_id", "method_series"], keep=False)
    if duplicated.any():
        keys = frame.loc[duplicated, ["task_id", "method_series"]].to_dict("records")
        raise ValueError(f"Figure 5 LOCO summary has duplicate task-method rows: {keys}")
    found_tasks = set(frame["task_id"])
    found_methods = set(frame["method_series"])
    if found_tasks != set(TASK_ORDER) or found_methods != set(METHOD_ORDER) or len(frame) != 48:
        raise ValueError(
            "Figure 5 LOCO summary must contain exactly 8 tasks x 6 methods; "
            f"found {len(frame)} rows, tasks={sorted(found_tasks)}, "
            f"methods={sorted(found_methods)}"
        )
    frame["task_label"] = frame["task_id"].map(TASK_LABELS)
    frame["method_label"] = frame["method_series"].map(METHOD_LABELS)
    return _ordered(
        frame.rename(
            columns={
                "tier_spearman_error": "confidence_rho",
                "sample_n": "confidence_sample_n",
            }
        )[
            [
                "task_id",
                "task_label",
                "method_series",
                "method_label",
                "model_id",
                "selected_model",
                "confidence_rho",
                "confidence_sample_n",
                "confidence_source",
            ]
        ]
    )


def load_loco_samples(database: str | Path, analysis_id: str) -> pd.DataFrame:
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
            raise ValueError("taskwise support audit requires coupling_conditioned attribution")
        if run.iloc[0]["status"] != "complete":
            raise ValueError(f"analysis run {analysis_id!r} is not complete")
        frame = connection.execute(
            """
            SELECT task_id, fold_label, split_id, model_id, sample_id,
                   sample_wax_intensity, absolute_error
            FROM v_samples
            WHERE analysis_id = ? AND base_strategy = 'loco'
            """,
            [analysis_id],
        ).fetchdf()
    if frame.empty:
        raise ValueError(f"analysis run {analysis_id!r} has no LOCO sample rows")
    _finite_numeric(frame, ("sample_wax_intensity", "absolute_error"), "LOCO samples")
    if frame["sample_wax_intensity"].lt(0).any() or frame["absolute_error"].lt(0).any():
        raise ValueError("LOCO sample support intensities and absolute errors must be non-negative")
    duplicates = frame.duplicated(["task_id", "model_id", "sample_id"], keep=False)
    if duplicates.any():
        example = frame.loc[
            duplicates, ["task_id", "model_id", "sample_id", "fold_label"]
        ].head(10)
        raise ValueError(
            "LOCO sample IDs must be disjoint across folds within each task/model; "
            f"duplicates include {example.to_dict('records')}"
        )
    score_variation = frame.groupby(["task_id", "split_id", "sample_id"], sort=False)[
        "sample_wax_intensity"
    ].nunique(dropna=False)
    if score_variation.gt(1).any():
        raise ValueError("sample_wax_intensity must be model-independent within each split/sample")
    return frame


def align_selected_samples(samples: pd.DataFrame, confidence: pd.DataFrame) -> pd.DataFrame:
    aligned = samples.merge(
        confidence,
        on=["task_id", "model_id"],
        how="inner",
        validate="many_to_one",
    )
    if aligned.empty:
        raise ValueError("Figure 5 model selections do not match any LOCO prediction rows")
    expected_keys = set(zip(confidence["task_id"], confidence["method_series"], strict=True))
    found_keys = set(zip(aligned["task_id"], aligned["method_series"], strict=True))
    missing = sorted(expected_keys.difference(found_keys))
    if missing:
        raise ValueError(f"selected Figure 5 models are missing from the local-support data: {missing}")
    duplicated = aligned.duplicated(
        ["task_id", "method_series", "sample_id"], keep=False
    )
    if duplicated.any():
        example = aligned.loc[
            duplicated, ["task_id", "method_series", "sample_id", "fold_label"]
        ].head(10)
        raise ValueError(
            "selected LOCO samples must be unique across folds; duplicates include "
            f"{example.to_dict('records')}"
        )
    for (task_id, method), group in aligned.groupby(
        ["task_id", "method_series"], sort=False
    ):
        fold_count = group["fold_label"].nunique()
        if fold_count != 5:
            raise ValueError(
                f"{task_id}/{method} must contain five LOCO folds; found {fold_count}"
            )
        sample_n = group["sample_id"].nunique()
        expected_n = int(group["confidence_sample_n"].iloc[0])
        if sample_n != len(group) or sample_n != expected_n:
            raise ValueError(
                f"{task_id}/{method} sample alignment mismatch: local-support={sample_n}, "
                f"rows={len(group)}, Figure 5={expected_n}"
            )
        if group["sample_wax_intensity"].nunique() < 2:
            raise ValueError(f"{task_id}/{method} has a constant sample_wax_intensity")
        if group["absolute_error"].nunique() < 2:
            raise ValueError(f"{task_id}/{method} has a constant absolute_error")
    aligned["wax_percentile"] = aligned.groupby(
        ["task_id", "method_series"], sort=False
    )["sample_wax_intensity"].rank(method="average", pct=True)
    aligned["error_percentile"] = aligned.groupby(
        ["task_id", "method_series"], sort=False
    )["absolute_error"].rank(method="average", pct=True)
    return _ordered(aligned)


def _spearman(x: pd.Series, y: pd.Series, label: str) -> float:
    result = stats.spearmanr(x.to_numpy(dtype=float), y.to_numpy(dtype=float))
    value = float(result.statistic)
    if not np.isfinite(value):
        raise ValueError(f"{label} produced a non-finite Spearman correlation")
    return value


def build_taskwise_tables(
    aligned: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    fold_records: list[dict[str, Any]] = []
    for (task_id, method, fold), group in aligned.groupby(
        ["task_id", "method_series", "fold_label"], sort=False
    ):
        if len(group) < 3:
            raise ValueError(f"{task_id}/{method}/{fold} has fewer than three samples")
        fold_records.append(
            {
                "task_id": task_id,
                "task_label": group["task_label"].iloc[0],
                "method_series": method,
                "method_label": group["method_label"].iloc[0],
                "selected_model": group["selected_model"].iloc[0],
                "fold_label": fold,
                "sample_n": len(group),
                "fold_wax_rho": _spearman(
                    group["sample_wax_intensity"],
                    group["absolute_error"],
                    f"{task_id}/{method}/{fold}",
                ),
            }
        )
    fold_frame = pd.DataFrame.from_records(fold_records)
    comparison_records: list[dict[str, Any]] = []
    for (task_id, method), group in aligned.groupby(
        ["task_id", "method_series"], sort=False
    ):
        selected_folds = fold_frame[
            fold_frame["task_id"].eq(task_id)
            & fold_frame["method_series"].eq(method)
        ]
        pooled = _spearman(
            group["sample_wax_intensity"],
            group["absolute_error"],
            f"{task_id}/{method}/pooled",
        )
        fold_equal = float(selected_folds["fold_wax_rho"].mean())
        confidence_rho = float(group["confidence_rho"].iloc[0])
        comparison_records.append(
            {
                "task_id": task_id,
                "task_label": group["task_label"].iloc[0],
                "method_series": method,
                "method_label": group["method_label"].iloc[0],
                "model_id": group["model_id"].iloc[0],
                "selected_model": group["selected_model"].iloc[0],
                "confidence_source": group["confidence_source"].iloc[0],
                "sample_n": len(group),
                "fold_count": group["fold_label"].nunique(),
                "confidence_rho": confidence_rho,
                "pooled_wax_rho": pooled,
                "fold_equal_wax_rho": fold_equal,
                "wax_minus_confidence": pooled - confidence_rho,
                "pooled_minus_fold_equal_wax": pooled - fold_equal,
            }
        )
    comparison = _ordered(pd.DataFrame.from_records(comparison_records))
    fold_frame = _ordered(fold_frame)
    if len(comparison) != 48 or len(fold_frame) != 240:
        raise ValueError(
            "expected 48 task-method comparisons and 240 task-method-fold correlations; "
            f"found {len(comparison)} and {len(fold_frame)}"
        )
    return comparison, fold_frame, aligned


def _bootstrap_ci(values: np.ndarray, draws: int, seed: int) -> tuple[float, float]:
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    finite = np.asarray(values, dtype=float)
    if not np.isfinite(finite).all() or len(finite) < 2:
        raise ValueError("bootstrap input must contain at least two finite values")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(finite), size=(draws, len(finite)))
    means = finite[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _sign_flip_p(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    if not np.isfinite(finite).all() or not len(finite):
        raise ValueError("sign-flip input must contain finite values")
    observed = abs(float(finite.mean()))
    statistics = [
        abs(float(np.mean(finite * np.asarray(signs, dtype=float))))
        for signs in itertools.product((-1.0, 1.0), repeat=len(finite))
    ]
    return float(np.mean(np.asarray(statistics) >= observed - 1e-15))


def build_task_equal_summary(
    comparison: pd.DataFrame,
    *,
    bootstrap: int,
    seed: int,
) -> pd.DataFrame:
    task_records: list[dict[str, Any]] = []
    for task_id, group in comparison.groupby("task_id", sort=False):
        sample_counts = group["sample_n"].unique()
        if len(sample_counts) != 1:
            raise ValueError(f"{task_id} methods do not share the same LOCO sample count")
        task_records.append(
            {
                "summary_level": "task",
                "task_id": task_id,
                "task_label": group["task_label"].iloc[0],
                "task_count": 1,
                "method_count": len(group),
                "sample_n": int(sample_counts[0]),
                "confidence_mean_rho": float(group["confidence_rho"].mean()),
                "wax_mean_rho": float(group["pooled_wax_rho"].mean()),
                "fold_equal_wax_mean_rho": float(group["fold_equal_wax_rho"].mean()),
                "wax_minus_confidence_mean_rho": float(
                    group["wax_minus_confidence"].mean()
                ),
                "positive_wax_methods": int(group["pooled_wax_rho"].gt(0).sum()),
                "confidence_ci_low": np.nan,
                "confidence_ci_high": np.nan,
                "wax_ci_low": np.nan,
                "wax_ci_high": np.nan,
                "delta_ci_low": np.nan,
                "delta_ci_high": np.nan,
                "confidence_sign_flip_p": np.nan,
                "wax_sign_flip_p": np.nan,
                "delta_sign_flip_p": np.nan,
                "positive_delta_tasks": np.nan,
            }
        )
    task = pd.DataFrame.from_records(task_records)
    task = task.set_index("task_id").reindex(TASK_ORDER).reset_index()
    confidence_values = task["confidence_mean_rho"].to_numpy(dtype=float)
    wax_values = task["wax_mean_rho"].to_numpy(dtype=float)
    delta_values = task["wax_minus_confidence_mean_rho"].to_numpy(dtype=float)
    confidence_ci = _bootstrap_ci(confidence_values, bootstrap, seed)
    wax_ci = _bootstrap_ci(wax_values, bootstrap, seed + 1)
    delta_ci = _bootstrap_ci(delta_values, bootstrap, seed + 2)
    overall = pd.DataFrame.from_records(
        [
            {
                "summary_level": "task_equal",
                "task_id": "__task_equal__",
                "task_label": "Task-equal mean",
                "task_count": len(task),
                "method_count": int(task["method_count"].iloc[0]),
                "sample_n": int(task["sample_n"].sum()),
                "confidence_mean_rho": float(confidence_values.mean()),
                "wax_mean_rho": float(wax_values.mean()),
                "fold_equal_wax_mean_rho": float(
                    task["fold_equal_wax_mean_rho"].mean()
                ),
                "wax_minus_confidence_mean_rho": float(delta_values.mean()),
                "positive_wax_methods": int(task["positive_wax_methods"].sum()),
                "confidence_ci_low": confidence_ci[0],
                "confidence_ci_high": confidence_ci[1],
                "wax_ci_low": wax_ci[0],
                "wax_ci_high": wax_ci[1],
                "delta_ci_low": delta_ci[0],
                "delta_ci_high": delta_ci[1],
                "confidence_sign_flip_p": _sign_flip_p(confidence_values),
                "wax_sign_flip_p": _sign_flip_p(wax_values),
                "delta_sign_flip_p": _sign_flip_p(delta_values),
                "positive_delta_tasks": int(np.sum(delta_values > 0)),
            }
        ]
    )
    return pd.concat([task, overall], ignore_index=True)


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.titlesize": 8,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def _temporary_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, raw_path = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=destination.suffix, dir=destination.parent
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


def _heatmap(
    axis: plt.Axes,
    matrix: pd.DataFrame,
    *,
    title: str,
    show_y: bool,
) -> mpl.image.AxesImage:
    image = axis.imshow(matrix.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    axis.set_xticks(
        np.arange(len(METHOD_ORDER)),
        [METHOD_LABELS[method] for method in METHOD_ORDER],
        rotation=33,
        ha="right",
    )
    axis.set_yticks(np.arange(len(TASK_ORDER)))
    if show_y:
        axis.set_yticklabels(matrix.index)
    else:
        axis.set_yticklabels([])
        axis.tick_params(axis="y", length=0)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = float(matrix.iloc[row, column])
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.3,
                color="white" if abs(value) >= 0.30 else "#222222",
            )
    axis.set_title(title)
    axis.spines[:].set_visible(True)
    axis.spines[:].set_linewidth(0.5)
    return image


def write_overview_figure(
    comparison: pd.DataFrame,
    summary: pd.DataFrame,
    destination: Path,
    *,
    dpi: int = FIGURE_DPI,
) -> None:
    _style()
    task_rows = summary[summary["summary_level"].eq("task")].copy()
    overall = summary[summary["summary_level"].eq("task_equal")].iloc[0]
    sample_lookup = task_rows.set_index("task_id")["sample_n"]
    row_labels = [f"{TASK_LABELS[task]} (n={int(sample_lookup[task])})" for task in TASK_ORDER]
    confidence = (
        comparison.pivot(index="task_id", columns="method_series", values="confidence_rho")
        .reindex(index=TASK_ORDER, columns=METHOD_ORDER)
    )
    wax = (
        comparison.pivot(index="task_id", columns="method_series", values="pooled_wax_rho")
        .reindex(index=TASK_ORDER, columns=METHOD_ORDER)
    )
    confidence.index = row_labels
    wax.index = row_labels

    figure = plt.figure(figsize=(11.2, 5.4))
    grid = figure.add_gridspec(
        1,
        4,
        width_ratios=(1.35, 1.35, 1.05, 0.055),
        left=0.13,
        right=0.965,
        bottom=0.20,
        top=0.91,
        wspace=0.38,
    )
    confidence_axis = figure.add_subplot(grid[0, 0])
    wax_axis = figure.add_subplot(grid[0, 1])
    pair_axis = figure.add_subplot(grid[0, 2])
    color_axis = figure.add_subplot(grid[0, 3])
    image = _heatmap(
        confidence_axis, confidence, title="Internal confidence", show_y=True
    )
    _heatmap(wax_axis, wax, title="Transport burden", show_y=False)
    figure.colorbar(image, cax=color_axis, label="Spearman rho")

    y = np.arange(len(task_rows), dtype=float)
    confidence_values = task_rows["confidence_mean_rho"].to_numpy(dtype=float)
    wax_values = task_rows["wax_mean_rho"].to_numpy(dtype=float)
    for index in range(len(task_rows)):
        pair_axis.plot(
            [confidence_values[index], wax_values[index]],
            [y[index], y[index]],
            color="#C7C7C7",
            linewidth=1.0,
            zorder=1,
        )
    pair_axis.scatter(
        confidence_values,
        y,
        color="#666666",
        s=22,
        label="Confidence",
        zorder=2,
    )
    pair_axis.scatter(
        wax_values,
        y,
        color="#007C73",
        marker="s",
        s=22,
        label="WaX",
        zorder=3,
    )
    overall_y = len(task_rows) + 0.7
    pair_axis.errorbar(
        float(overall["confidence_mean_rho"]),
        overall_y - 0.10,
        xerr=[
            [float(overall["confidence_mean_rho"] - overall["confidence_ci_low"])],
            [float(overall["confidence_ci_high"] - overall["confidence_mean_rho"])],
        ],
        fmt="o",
        color="#666666",
        markersize=4,
        capsize=2,
    )
    pair_axis.errorbar(
        float(overall["wax_mean_rho"]),
        overall_y + 0.10,
        xerr=[
            [float(overall["wax_mean_rho"] - overall["wax_ci_low"])],
            [float(overall["wax_ci_high"] - overall["wax_mean_rho"])],
        ],
        fmt="s",
        color="#007C73",
        markersize=4,
        capsize=2,
    )
    pair_axis.axvline(0.0, color="#333333", linewidth=0.7)
    pair_axis.axhline(len(task_rows) - 0.3, color="#AAAAAA", linewidth=0.6)
    pair_axis.set_yticks(
        [*y, overall_y],
        [*[TASK_LABELS[task] for task in TASK_ORDER], "Task-equal mean"],
    )
    pair_axis.set_ylim(-0.7, overall_y + 0.7)
    pair_axis.invert_yaxis()
    pair_axis.set_xlim(-0.30, 0.30)
    pair_axis.set_xlabel("Method-average Spearman rho")
    pair_axis.set_title("Task-level comparison")
    pair_axis.grid(axis="x", alpha=0.18)
    pair_axis.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        borderaxespad=0.0,
    )

    for label, axis in zip("abc", (confidence_axis, wax_axis, pair_axis), strict=True):
        axis.text(
            -0.16,
            1.035,
            label,
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            va="bottom",
        )
    figure.text(
        0.13,
        0.045,
        "LOCO; five disjoint folds pooled within task. * Retrospective family envelope. "
        "Intervals are task-bootstrap 95% CIs.",
        fontsize=6,
        color="#444444",
    )
    _save_png(figure, destination, dpi=dpi)
    plt.close(figure)


def write_task_figures(
    aligned: pd.DataFrame,
    comparison: pd.DataFrame,
    output_dir: Path,
    *,
    dpi: int = FIGURE_DPI,
) -> list[Path]:
    _style()
    fold_order = sorted(aligned["fold_label"].astype(str).unique())
    if len(fold_order) != 5:
        raise ValueError(f"expected five LOCO fold labels; found {fold_order}")
    fold_color = dict(zip(fold_order, FOLD_COLORS, strict=True))
    outputs: list[Path] = []
    for task_id in TASK_ORDER:
        task_samples = aligned[aligned["task_id"].eq(task_id)]
        task_comparison = comparison[comparison["task_id"].eq(task_id)].set_index(
            "method_series"
        )
        figure, axes = plt.subplots(2, 3, figsize=(8.2, 5.6), sharex=True, sharey=True)
        for axis, method in zip(axes.ravel(), METHOD_ORDER, strict=True):
            group = task_samples[task_samples["method_series"].eq(method)]
            row = task_comparison.loc[method]
            for fold in fold_order:
                selected = group[group["fold_label"].astype(str).eq(fold)]
                axis.scatter(
                    selected["wax_percentile"],
                    selected["error_percentile"],
                    s=7,
                    alpha=0.38,
                    color=fold_color[fold],
                    edgecolors="none",
                    rasterized=True,
                )
            x = group["wax_percentile"].to_numpy(dtype=float)
            y = group["error_percentile"].to_numpy(dtype=float)
            slope, intercept = np.polyfit(x, y, 1)
            line_x = np.asarray([0.0, 1.0])
            axis.plot(line_x, intercept + slope * line_x, color="#222222", linewidth=0.8)
            axis.axhline(0.5, color="#BBBBBB", linewidth=0.45, linestyle=":")
            axis.axvline(0.5, color="#BBBBBB", linewidth=0.45, linestyle=":")
            axis.set_xlim(0.0, 1.0)
            axis.set_ylim(0.0, 1.0)
            axis.set_xticks((0.0, 0.5, 1.0))
            axis.set_yticks((0.0, 0.5, 1.0))
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(f"{METHOD_LABELS[method]}\n{row['selected_model']}", pad=4)
            axis.text(
                0.03,
                0.97,
                f"WaX {row['pooled_wax_rho']:.2f} | conf. {row['confidence_rho']:.2f}\n"
                f"fold-equal {row['fold_equal_wax_rho']:.2f} | n={int(row['sample_n'])}",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=5.5,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "pad": 1.4},
            )
        for axis in axes[:, 0]:
            axis.set_ylabel("Absolute-error percentile")
        for axis in axes[1, :]:
            axis.set_xlabel("WaX-intensity percentile")
        handles = [
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=4,
                markerfacecolor=fold_color[fold],
                markeredgecolor="none",
                label=fold.replace("fold_", "Fold "),
            )
            for fold in fold_order
        ]
        figure.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.93))
        figure.suptitle(f"{TASK_LABELS[task_id]}: LOCO sample-error ranking", y=0.985, fontsize=9)
        figure.text(
            0.5,
            0.017,
            "Spearman values use pooled disjoint LOCO folds; confidence is the Figure 5 "
            "tier-risk correlation. * Retrospective family envelope.",
            ha="center",
            fontsize=5.8,
            color="#444444",
        )
        figure.tight_layout(rect=(0.03, 0.055, 0.99, 0.90), h_pad=1.4, w_pad=1.0)
        destination = output_dir / f"figure_task_{task_id}.png"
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
    return {
        name: version(name)
        for name in ("duckdb", "matplotlib", "numpy", "pandas", "scipy")
    }


def _report(comparison: pd.DataFrame, summary: pd.DataFrame) -> str:
    overall = summary[summary["summary_level"].eq("task_equal")].iloc[0]
    task_rows = summary[summary["summary_level"].eq("task")]
    lines = [
        "# Taskwise LOCO confidence-WaX audit",
        "",
        "## Estimand",
        "",
        "For each task and Figure 5 method series, the five disjoint LOCO folds are pooled",
        "and sample-level WaX transport intensity is correlated with native-unit absolute",
        "prediction error. Figure 5 selected-model identities are reused exactly. The existing",
        "fold-equal correlation is retained as a sensitivity estimate.",
        "",
        "## Taskwise results",
        "",
        "| Task | Unique samples | Confidence rho | WaX rho | WaX - confidence | Positive WaX methods |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in task_rows.itertuples(index=False):
        lines.append(
            f"| {row.task_label} | {int(row.sample_n)} | {row.confidence_mean_rho:.3f} | "
            f"{row.wax_mean_rho:.3f} | {row.wax_minus_confidence_mean_rho:.3f} | "
            f"{int(row.positive_wax_methods)}/6 |"
        )
    lines.extend(
        [
            "",
            "## Task-equal inference",
            "",
            f"- Confidence: mean rho={overall['confidence_mean_rho']:.3f} "
            f"(95% task-bootstrap CI {overall['confidence_ci_low']:.3f} to "
            f"{overall['confidence_ci_high']:.3f}).",
            f"- WaX: mean rho={overall['wax_mean_rho']:.3f} "
            f"(95% task-bootstrap CI {overall['wax_ci_low']:.3f} to "
            f"{overall['wax_ci_high']:.3f}; exact sign-flip "
            f"p={overall['wax_sign_flip_p']:.4f}).",
            f"- Paired rescue contrast (WaX - confidence): mean={overall['wax_minus_confidence_mean_rho']:.3f} "
            f"(95% task-bootstrap CI {overall['delta_ci_low']:.3f} to "
            f"{overall['delta_ci_high']:.3f}; positive tasks "
            f"{int(overall['positive_delta_tasks'])}/8; exact sign-flip "
            f"p={overall['delta_sign_flip_p']:.4f}).",
            f"- Fold-equal WaX sensitivity: mean rho={overall['fold_equal_wax_mean_rho']:.3f}.",
            "",
            "## Interpretation",
            "",
            "The taskwise expansion shows heterogeneous effects and does not support a general",
            "claim that external WaX transport burden rescues error ranking when internal",
            "confidence is weak. Individual task estimates are descriptive and are not used to",
            "select a favorable case. Traditional-best and BERT-best are retrospective family",
            "envelopes; the other four series are fixed models.",
            "",
            "The 48 task-method estimates are repeated views of eight task units. Sample-level",
            "records and method series are not treated as independent inferential replicates.",
            "",
            "## Model selections",
            "",
            "| Task | Method series | Figure 5 selected model | Confidence rho | WaX rho | Fold-equal WaX rho |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for row in comparison.itertuples(index=False):
        lines.append(
            f"| {row.task_label} | {row.method_label} | {row.selected_model} | "
            f"{row.confidence_rho:.3f} | {row.pooled_wax_rho:.3f} | "
            f"{row.fold_equal_wax_rho:.3f} |"
        )
    return "\n".join(lines) + "\n"


def _validate_outputs(output_dir: Path, expected_figures: set[Path]) -> None:
    actual = set(output_dir.glob("*.png"))
    if actual != expected_figures:
        missing = sorted(str(path) for path in expected_figures.difference(actual))
        extra = sorted(str(path) for path in actual.difference(expected_figures))
        raise RuntimeError(f"figure output mismatch; missing={missing}, extra={extra}")
    forbidden = [
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".svg", ".tif", ".tiff", ".eps"}
    ]
    if forbidden:
        raise RuntimeError(f"forbidden non-PNG figure outputs found: {forbidden}")
    empty = [path for path in expected_figures if path.stat().st_size == 0]
    if empty:
        raise RuntimeError(f"empty PNG outputs found: {empty}")


def write_taskwise_support_audit(
    database: str | Path,
    confidence_summary: str | Path,
    output_dir: str | Path,
    *,
    analysis_id: str = "local_support_v3_coupling_conditioned",
    bootstrap: int = 2_000,
    seed: int = 20_260_813,
    dpi: int = FIGURE_DPI,
) -> Path:
    database_path = Path(database).resolve()
    confidence_path = Path(confidence_summary).resolve()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    confidence = load_figure5_loco_summary(confidence_path)
    samples = load_loco_samples(database_path, analysis_id)
    aligned = align_selected_samples(samples, confidence)
    comparison, folds, aligned = build_taskwise_tables(aligned)
    summary = build_task_equal_summary(comparison, bootstrap=bootstrap, seed=seed)

    comparison_path = root / "task_method_comparison.csv"
    folds_path = root / "fold_level_wax_correlations.csv"
    summary_path = root / "task_equal_summary.csv"
    report_path = root / "report.md"
    overview_path = root / "figure_taskwise_support_overview.png"
    _atomic_to_csv(comparison, comparison_path)
    _atomic_to_csv(folds, folds_path)
    _atomic_to_csv(summary, summary_path)
    _atomic_write_text(_report(comparison, summary), report_path)
    write_overview_figure(comparison, summary, overview_path, dpi=dpi)
    task_figures = write_task_figures(aligned, comparison, root, dpi=dpi)
    expected_figures = {overview_path, *task_figures}
    _validate_outputs(root, expected_figures)

    config = {
        "schema_version": SCHEMA_VERSION,
        "analysis_id": analysis_id,
        "protocol": "loco",
        "attribution_mode": "coupling_conditioned",
        "inputs": {
            "database": str(database_path),
            "database_sha256": _sha256(database_path),
            "figure5_task_method_summary": str(confidence_path),
            "figure5_task_method_summary_sha256": _sha256(confidence_path),
        },
        "statistics": {
            "primary": "Spearman after pooling five disjoint LOCO folds within task",
            "sensitivity": "equal mean of five fold-specific Spearman correlations",
            "task_summary": "equal mean across six method series within each task",
            "inference": "equal mean across eight tasks; task bootstrap and exact sign-flip",
            "bootstrap": int(bootstrap),
            "seed": int(seed),
        },
        "counts": {
            "tasks": len(TASK_ORDER),
            "methods": len(METHOD_ORDER),
            "task_method_comparisons": len(comparison),
            "fold_correlations": len(folds),
            "unique_loco_task_samples": int(
                aligned[["task_id", "sample_id"]].drop_duplicates().shape[0]
            ),
        },
        "task_order": list(TASK_ORDER),
        "method_order": list(METHOD_ORDER),
        "selected_models": comparison[
            ["task_id", "method_series", "model_id", "selected_model"]
        ].to_dict("records"),
        "figure_contract": {
            "core_conclusion": (
                "LOCO task effects are heterogeneous and WaX does not provide a general "
                "confidence-rescue signal."
            ),
            "archetype": "quantitative_grid",
            "backend": "python_matplotlib",
            "format": "png",
            "dpi": int(dpi),
        },
        "environment": {
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
        "outputs": sorted(
            {
                *(path.name for path in root.iterdir() if path.is_file()),
                "run_config.json",
            }
        ),
    }
    _atomic_write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", root / "run_config.json"
    )
    return root

from __future__ import annotations

import hashlib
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
from matplotlib.ticker import MaxNLocator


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
TASK_INFO: dict[str, tuple[str, str]] = {
    "al_uts": ("Al-UTS", "MPa"),
    "hea_el": ("HEA-El", "%"),
    "hea_uts": ("HEA-UTS", "MPa"),
    "matbench_steel_ys": ("Matbench Steel-YS", "MPa"),
    "steel_el": ("Steel-El", "%"),
    "steel_uts": ("Steel-UTS", "MPa"),
    "ti_el": ("Ti-El", "%"),
    "ti_uts": ("Ti-UTS", "MPa"),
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

FOLD_ORDER: tuple[str, ...] = tuple(f"fold_{index}" for index in range(5))
FOLD_LABELS: dict[str, str] = {
    fold: f"Cluster {index}" for index, fold in enumerate(FOLD_ORDER)
}
FOLD_COLORS: dict[str, str] = dict(
    zip(
        FOLD_ORDER,
        ("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE"),
        strict=True,
    )
)
FIGURE_FILENAMES: dict[str, str] = {
    task_id: f"figure_loco_cluster_{task_id}.png" for task_id in TASK_ORDER
}
FORBIDDEN_FIGURE_SUFFIXES: frozenset[str] = frozenset(
    {".pdf", ".svg", ".tif", ".tiff", ".eps"}
)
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


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    task_rank = {task_id: index for index, task_id in enumerate(TASK_ORDER)}
    method_rank = {method: index for index, method in enumerate(METHOD_ORDER)}
    fold_rank = {fold: index for index, fold in enumerate(FOLD_ORDER)}
    ordered = frame.assign(
        _task_rank=frame["task_id"].map(task_rank),
        _method_rank=frame["method_series"].map(method_rank),
        _fold_rank=frame["fold_label"].map(fold_rank),
    ).sort_values(
        ["_task_rank", "_method_rank", "_fold_rank", "sample_id"],
        kind="stable",
    )
    return ordered.drop(columns=["_task_rank", "_method_rank", "_fold_rank"]).reset_index(
        drop=True
    )


def load_figure5_loco_selection(path: str | Path) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Figure 5 task-method summary not found: {source}")
    frame = pd.read_csv(source)
    _require_columns(
        frame,
        {"task_id", "protocol", "method", "selected_model", "sample_n"},
        "Figure 5 task-method summary",
    )
    frame = frame[frame["protocol"].astype(str).eq("LOCO")].copy()
    frame["figure5_task_id"] = frame["task_id"].astype(str)
    frame["task_id"] = frame["figure5_task_id"].map(FIGURE5_TASK_MAP)
    frame["method_series"] = frame["method"].map(FIGURE5_METHOD_MAP)
    frame["model_id"] = frame["selected_model"].map(MODEL_ID_BY_LABEL)
    for label, values in {
        "task_id": frame["task_id"],
        "method_series": frame["method_series"],
        "model_id": frame["model_id"],
    }.items():
        if values.isna().any():
            unknown_column = {
                "task_id": "figure5_task_id",
                "method_series": "method",
                "model_id": "selected_model",
            }[label]
            unknown = sorted(frame.loc[values.isna(), unknown_column].astype(str).unique())
            raise ValueError(f"Figure 5 summary has unmapped {label}: {unknown}")
    _finite_numeric(frame, ("sample_n",), "Figure 5 task-method summary")
    if not np.allclose(frame["sample_n"], np.round(frame["sample_n"])):
        raise ValueError("Figure 5 sample_n values must be integers")
    frame["expected_task_n"] = frame["sample_n"].astype(int)
    duplicated = frame.duplicated(["task_id", "method_series"], keep=False)
    if duplicated.any():
        keys = frame.loc[duplicated, ["task_id", "method_series"]].to_dict("records")
        raise ValueError(f"Figure 5 summary has duplicate task-method rows: {keys}")
    model_duplicates = frame.duplicated(["task_id", "model_id"], keep=False)
    if model_duplicates.any():
        keys = frame.loc[model_duplicates, ["task_id", "model_id"]].to_dict("records")
        raise ValueError(f"Figure 5 methods map to duplicate task-model rows: {keys}")
    found_tasks = set(frame["task_id"])
    found_methods = set(frame["method_series"])
    if found_tasks != set(TASK_ORDER) or found_methods != set(METHOD_ORDER) or len(frame) != 48:
        raise ValueError(
            "Figure 5 LOCO summary must contain exactly 8 tasks x 6 methods; "
            f"found {len(frame)} rows, tasks={sorted(found_tasks)}, "
            f"methods={sorted(found_methods)}"
        )
    frame["task_label"] = frame["task_id"].map(lambda value: TASK_INFO[value][0])
    frame["target_unit"] = frame["task_id"].map(lambda value: TASK_INFO[value][1])
    frame["method_label"] = frame["method_series"].map(METHOD_LABELS)
    task_sizes = frame.groupby("task_id")["expected_task_n"].nunique()
    if task_sizes.ne(1).any():
        raise ValueError("Figure 5 sample_n must be identical across methods within each task")
    return frame[
        [
            "figure5_task_id",
            "task_id",
            "task_label",
            "target_unit",
            "method_series",
            "method_label",
            "model_id",
            "selected_model",
            "expected_task_n",
        ]
    ].sort_values(
        ["task_id", "method_series"],
        key=lambda column: column.map(
            {**{task: index for index, task in enumerate(TASK_ORDER)},
             **{method: index for index, method in enumerate(METHOD_ORDER)}}
        ),
        kind="stable",
    ).reset_index(drop=True)


def load_loco_prediction_cache(
    database: str | Path,
    analysis_id: str,
) -> tuple[pd.DataFrame, dict[str, str]]:
    database_path = Path(database)
    if not database_path.is_file():
        raise FileNotFoundError(f"prediction cache database not found: {database_path}")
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
        if str(run.iloc[0]["status"]) != "complete":
            raise ValueError(f"analysis run {analysis_id!r} is not complete")
        frame = connection.execute(
            """
            SELECT task_id, fold_label, fold_index, split_id, model_id, sample_id,
                   y_true, y_pred, absolute_error
            FROM v_samples
            WHERE analysis_id = ? AND base_strategy = 'loco'
            """,
            [analysis_id],
        ).fetchdf()
    if frame.empty:
        raise ValueError(f"analysis run {analysis_id!r} has no LOCO prediction rows")
    _require_columns(
        frame,
        {
            "task_id",
            "fold_label",
            "fold_index",
            "split_id",
            "model_id",
            "sample_id",
            "y_true",
            "y_pred",
            "absolute_error",
        },
        "LOCO prediction cache",
    )
    _finite_numeric(frame, ("y_true", "y_pred", "absolute_error"), "LOCO prediction cache")
    if frame["absolute_error"].lt(0).any():
        raise ValueError("LOCO prediction cache contains negative absolute_error values")
    expected_error = np.abs(frame["y_true"].to_numpy() - frame["y_pred"].to_numpy())
    consistency_delta = np.abs(expected_error - frame["absolute_error"].to_numpy())
    max_consistency_delta = float(consistency_delta.max())
    if max_consistency_delta > ABSOLUTE_ERROR_TOLERANCE:
        raise ValueError(
            "LOCO prediction cache absolute_error does not match abs(y_true - y_pred) "
            f"within tolerance {ABSOLUTE_ERROR_TOLERANCE:g}; "
            f"maximum difference is {max_consistency_delta:g}"
        )
    frame["fold_label"] = frame["fold_label"].astype(str)
    unexpected_folds = sorted(set(frame["fold_label"]).difference(FOLD_ORDER))
    if unexpected_folds:
        raise ValueError(f"LOCO prediction cache has unexpected folds: {unexpected_folds}")
    blank_ids = frame["sample_id"].astype(str).str.strip().eq("")
    if blank_ids.any():
        raise ValueError("LOCO prediction cache contains blank sample IDs")
    duplicates = frame.duplicated(["task_id", "model_id", "sample_id"], keep=False)
    if duplicates.any():
        example = frame.loc[
            duplicates, ["task_id", "model_id", "sample_id", "fold_label"]
        ].head(10)
        raise ValueError(
            "LOCO sample IDs must be unique across folds within each task/model; "
            f"duplicates include {example.to_dict('records')}"
        )
    metadata = {
        "analysis_id": analysis_id,
        "attribution_mode": str(run.iloc[0]["attribution_mode"]),
        "status": str(run.iloc[0]["status"]),
        "absolute_error_consistency_tolerance": f"{ABSOLUTE_ERROR_TOLERANCE:.8g}",
        "maximum_absolute_error_consistency_delta": f"{max_consistency_delta:.8g}",
    }
    return frame, metadata


def align_selected_predictions(
    predictions: pd.DataFrame,
    selection: pd.DataFrame,
) -> pd.DataFrame:
    aligned = predictions.merge(
        selection,
        on=["task_id", "model_id"],
        how="inner",
        validate="many_to_one",
    )
    if aligned.empty:
        raise ValueError("Figure 5 model selections do not match any LOCO prediction rows")
    expected_keys = set(zip(selection["task_id"], selection["method_series"], strict=True))
    found_keys = set(zip(aligned["task_id"], aligned["method_series"], strict=True))
    missing = sorted(expected_keys.difference(found_keys))
    if missing:
        raise ValueError(f"selected Figure 5 models are missing from the cache: {missing}")
    duplicates = aligned.duplicated(
        ["task_id", "method_series", "sample_id"], keep=False
    )
    if duplicates.any():
        example = aligned.loc[
            duplicates, ["task_id", "method_series", "sample_id", "fold_label"]
        ].head(10)
        raise ValueError(
            "selected LOCO predictions must be unique across folds; duplicates include "
            f"{example.to_dict('records')}"
        )
    for (task_id, method), group in aligned.groupby(
        ["task_id", "method_series"], sort=False
    ):
        folds = set(group["fold_label"])
        if folds != set(FOLD_ORDER):
            raise ValueError(
                f"{task_id}/{method} must contain folds {list(FOLD_ORDER)}; "
                f"found {sorted(folds)}"
            )
        sample_n = group["sample_id"].nunique()
        expected_n = int(group["expected_task_n"].iloc[0])
        if sample_n != len(group) or sample_n != expected_n:
            raise ValueError(
                f"{task_id}/{method} sample count mismatch: cache={sample_n}, "
                f"rows={len(group)}, Figure 5={expected_n}"
            )
    sample_coverage = aligned.groupby(
        ["task_id", "fold_label", "sample_id"], sort=False
    )["method_series"].nunique()
    if sample_coverage.ne(len(METHOD_ORDER)).any():
        examples = sample_coverage[sample_coverage.ne(len(METHOD_ORDER))].head(10)
        raise ValueError(
            "LOCO sample coverage must be identical across the six methods; "
            f"mismatches include {examples.to_dict()}"
        )
    truth_variation = aligned.groupby(
        ["task_id", "fold_label", "sample_id"], sort=False
    )["y_true"].nunique(dropna=False)
    if truth_variation.gt(1).any():
        raise ValueError("LOCO y_true values must match across methods for each test sample")
    split_variation = aligned.groupby(
        ["task_id", "fold_label", "sample_id"], sort=False
    )["split_id"].nunique(dropna=False)
    if split_variation.gt(1).any():
        raise ValueError("LOCO split IDs must match across methods for each test sample")
    aligned["cluster_label"] = aligned["fold_label"].map(FOLD_LABELS)
    return _ordered(aligned)


def build_cluster_metrics(aligned: pd.DataFrame) -> pd.DataFrame:
    metrics = (
        aligned.groupby(
            [
                "figure5_task_id",
                "task_id",
                "task_label",
                "target_unit",
                "method_series",
                "method_label",
                "model_id",
                "selected_model",
                "fold_label",
                "cluster_label",
            ],
            sort=False,
        )
        .agg(sample_n=("sample_id", "size"), mae=("absolute_error", "mean"))
        .reset_index()
    )
    if len(metrics) != len(TASK_ORDER) * len(METHOD_ORDER) * len(FOLD_ORDER):
        raise ValueError(f"expected 240 task-cluster-method metrics; found {len(metrics)}")
    sample_counts = metrics.groupby(["task_id", "fold_label"])["sample_n"].nunique()
    if sample_counts.ne(1).any():
        raise ValueError("cluster sample_n must be identical across methods within each task")
    return _ordered(metrics.assign(sample_id="")).drop(columns="sample_id")


def _apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 6.5,
            "axes.titlesize": 7.2,
            "axes.labelsize": 6.5,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _task_limits(frame: pd.DataFrame) -> tuple[float, float]:
    values = np.concatenate(
        [frame["y_true"].to_numpy(dtype=float), frame["y_pred"].to_numpy(dtype=float)]
    )
    lower = float(np.min(values))
    upper = float(np.max(values))
    span = upper - lower
    if span <= 0:
        span = max(abs(lower), 1.0)
    padding = 0.045 * span
    return lower - padding, upper + padding


def _panel_title(method: str, selected_model: str) -> str:
    label = METHOD_LABELS[method]
    if method in {"traditional_best", "bert_best"}:
        return f"{label}\n{selected_model}"
    return label


def _annotated_heatmap(
    axis: plt.Axes,
    task_metrics: pd.DataFrame,
    *,
    target_unit: str,
) -> mpl.image.AxesImage:
    matrix = task_metrics.pivot(
        index="fold_label", columns="method_series", values="mae"
    ).reindex(index=FOLD_ORDER, columns=METHOD_ORDER)
    values = matrix.to_numpy(dtype=float)
    vmin = float(values.min())
    vmax = float(values.max())
    if np.isclose(vmin, vmax):
        vmax = vmin + 1.0
    image = axis.imshow(values, cmap="cividis", aspect="auto", vmin=vmin, vmax=vmax)
    axis.set_xticks(np.arange(len(METHOD_ORDER)))
    axis.set_xticklabels(
        [METHOD_LABELS[method] for method in METHOD_ORDER], rotation=20, ha="right"
    )
    fold_sizes = (
        task_metrics.groupby("fold_label", sort=False)["sample_n"].first().reindex(FOLD_ORDER)
    )
    axis.set_yticks(np.arange(len(FOLD_ORDER)))
    axis.set_yticklabels(
        [f"C{index} (n={int(fold_sizes.iloc[index])})" for index in range(len(FOLD_ORDER))]
    )
    axis.set_title("Cluster-level test MAE", loc="left", pad=4, fontweight="bold")
    axis.tick_params(length=0)
    for spine in axis.spines.values():
        spine.set_visible(False)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = mpl.colormaps["cividis"]
    decimals = 2 if target_unit == "%" else 1
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            value = float(values[row, column])
            red, green, blue, _ = cmap(norm(value))
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            axis.text(
                column,
                row,
                f"{value:.{decimals}f}",
                ha="center",
                va="center",
                fontsize=5.7,
                color="white" if luminance < 0.52 else "#202020",
            )
    return image


def plot_task_cluster_predictions(
    aligned: pd.DataFrame,
    metrics: pd.DataFrame,
    task_id: str,
) -> plt.Figure:
    task = aligned[aligned["task_id"].eq(task_id)].copy()
    task_metrics = metrics[metrics["task_id"].eq(task_id)].copy()
    if task.empty or task_metrics.empty:
        raise ValueError(f"missing aligned predictions or metrics for task {task_id!r}")
    task_label, target_unit = TASK_INFO[task_id]
    lower, upper = _task_limits(task)
    _apply_style()
    figure = plt.figure(figsize=(7.2, 8.35))
    grid = figure.add_gridspec(
        3,
        3,
        height_ratios=(1.0, 1.0, 0.72),
        left=0.09,
        right=0.96,
        bottom=0.07,
        top=0.85,
        hspace=0.42,
        wspace=0.28,
    )
    panel_labels = "abcdef"
    for index, method in enumerate(METHOD_ORDER):
        axis = figure.add_subplot(grid[index // 3, index % 3])
        method_frame = task[task["method_series"].eq(method)]
        selected_model = str(method_frame["selected_model"].iloc[0])
        for fold in FOLD_ORDER:
            cluster = method_frame[method_frame["fold_label"].eq(fold)]
            axis.scatter(
                cluster["y_true"],
                cluster["y_pred"],
                s=8,
                alpha=0.58,
                color=FOLD_COLORS[fold],
                edgecolors="none",
                rasterized=True,
            )
        axis.plot(
            [lower, upper],
            [lower, upper],
            color="#303030",
            linewidth=0.9,
            linestyle=(0, (3, 2)),
            zorder=0,
        )
        axis.set_xlim(lower, upper)
        axis.set_ylim(lower, upper)
        axis.set_aspect("equal", adjustable="box")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.grid(color="#D8D8D8", linewidth=0.45, alpha=0.65)
        axis.set_axisbelow(True)
        axis.set_title(_panel_title(method, selected_model), pad=4)
        if index % 3 == 0:
            axis.set_ylabel(f"Predicted ({target_unit})")
        if index // 3 == 1:
            axis.set_xlabel(f"Observed ({target_unit})")
        axis.text(
            -0.16,
            1.06,
            panel_labels[index],
            transform=axis.transAxes,
            fontsize=8,
            fontweight="bold",
            ha="left",
            va="bottom",
        )
    heatmap_axis = figure.add_subplot(grid[2, :])
    image = _annotated_heatmap(heatmap_axis, task_metrics, target_unit=target_unit)
    heatmap_axis.text(
        -0.035,
        1.08,
        "g",
        transform=heatmap_axis.transAxes,
        fontsize=8,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    colorbar = figure.colorbar(image, ax=heatmap_axis, fraction=0.02, pad=0.018)
    colorbar.set_label(f"MAE ({target_unit})")
    colorbar.ax.tick_params(labelsize=5.5, width=0.6, length=2)
    fold_sizes = (
        task_metrics.groupby("fold_label", sort=False)["sample_n"].first().reindex(FOLD_ORDER)
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=4.5,
            markerfacecolor=FOLD_COLORS[fold],
            markeredgecolor="none",
            label=f"{FOLD_LABELS[fold]} (n={int(fold_sizes.loc[fold])})",
        )
        for fold in FOLD_ORDER
    ]
    figure.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.905),
        ncol=5,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    figure.suptitle(
        f"{task_label}: LOCO cluster test predictions",
        x=0.09,
        y=0.975,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    figure.text(
        0.09,
        0.943,
        "Each point is one held-out test sample; the dashed line marks perfect prediction.",
        ha="left",
        va="top",
        fontsize=6.3,
        color="#4D4D4D",
    )
    return figure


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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_versions() -> dict[str, str]:
    packages = ("duckdb", "matplotlib", "numpy", "pandas")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "unknown"
    return versions


def _validate_no_forbidden_figures(root: Path) -> None:
    forbidden = sorted(
        path for path in root.rglob("*") if path.suffix.lower() in FORBIDDEN_FIGURE_SUFFIXES
    )
    if forbidden:
        raise ValueError(f"output directory contains forbidden figure formats: {forbidden}")


def _report(metrics: pd.DataFrame) -> str:
    lines = [
        "# Calibration LOCO cluster performance",
        "",
        "Each task is reported separately. Cluster MAE is the arithmetic mean of the",
        "sample-level absolute errors for that held-out LOCO test cluster.",
        "",
    ]
    for task_id in TASK_ORDER:
        task = metrics[metrics["task_id"].eq(task_id)]
        task_label, unit = TASK_INFO[task_id]
        cluster_medians = task.groupby("fold_label", sort=False)["mae"].median().reindex(
            FOLD_ORDER
        )
        hardest_fold = str(cluster_medians.idxmax())
        hardest = task[task["fold_label"].eq(hardest_fold)]
        largest_error = task.loc[task["mae"].idxmax()]
        largest_cluster = (
            task.groupby("fold_label", sort=False)["sample_n"].first().reindex(FOLD_ORDER).idxmax()
        )
        largest_n = int(
            task[task["fold_label"].eq(largest_cluster)]["sample_n"].iloc[0]
        )
        lines.extend(
            [
                f"## {task_label}",
                "",
                f"- Hardest cluster by median method MAE: {FOLD_LABELS[hardest_fold]} "
                f"(median MAE {hardest['mae'].median():.3f} {unit}).",
                f"- Largest cluster: {FOLD_LABELS[str(largest_cluster)]} (n={largest_n}).",
                f"- Largest cluster-method MAE: {largest_error['method_label']} / "
                f"{FOLD_LABELS[str(largest_error['fold_label'])]} = "
                f"{float(largest_error['mae']):.3f} {unit}.",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def write_loco_cluster_performance_report(
    database: str | Path,
    figure5_summary: str | Path,
    output_dir: str | Path,
    *,
    analysis_id: str = "local_support_v3_coupling_conditioned",
    dpi: int = FIGURE_DPI,
) -> Path:
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    database_path = Path(database).resolve()
    summary_path = Path(figure5_summary).resolve()
    root = Path(output_dir).resolve()
    figures_dir = root / "figures"
    data_dir = root / "data"
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    _validate_no_forbidden_figures(root)

    selection = load_figure5_loco_selection(summary_path)
    predictions, cache_metadata = load_loco_prediction_cache(database_path, analysis_id)
    aligned = align_selected_predictions(predictions, selection)
    metrics = build_cluster_metrics(aligned)

    source_columns = [
        "figure5_task_id",
        "task_id",
        "task_label",
        "target_unit",
        "method_series",
        "method_label",
        "model_id",
        "selected_model",
        "fold_label",
        "cluster_label",
        "split_id",
        "sample_id",
        "y_true",
        "y_pred",
        "absolute_error",
    ]
    source_data = aligned[source_columns].copy()
    _atomic_to_csv(source_data, data_dir / "sample_predictions.csv")
    _atomic_to_csv(metrics, data_dir / "cluster_metrics.csv")

    figure_paths: list[Path] = []
    for task_id in TASK_ORDER:
        figure = plot_task_cluster_predictions(aligned, metrics, task_id)
        destination = figures_dir / FIGURE_FILENAMES[task_id]
        try:
            _save_png(figure, destination, dpi=dpi)
        finally:
            plt.close(figure)
        figure_paths.append(destination)

    _atomic_write_text(_report(metrics), root / "report.md")
    outputs = [
        *(path.relative_to(root).as_posix() for path in figure_paths),
        "data/sample_predictions.csv",
        "data/cluster_metrics.csv",
        "report.md",
        "run_config.json",
    ]
    config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": "calibration-loco-cluster-performance",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "LOCO",
        "analysis_id": analysis_id,
        "cache_metadata": cache_metadata,
        "figure_contract": {
            "core_conclusion": (
                "LOCO prediction performance is heterogeneous across held-out clusters, "
                "with sample-level parity plots separating systematic bias from isolated errors."
            ),
            "archetype": "quantitative_grid",
            "backend": "python_matplotlib",
            "dpi": dpi,
            "format": "png",
            "panels": "six parity plots plus one cluster-by-method MAE heatmap per task",
        },
        "inputs": {
            "figure5_task_method_summary": str(summary_path),
            "figure5_task_method_summary_sha256": _sha256(summary_path),
            "prediction_cache": str(database_path),
            "prediction_cache_sha256": _sha256(database_path),
            "prediction_cache_role": "read-only aligned cache of calibration predictions",
        },
        "statistics": {
            "primary_metric": "cluster MAE",
            "mae_definition": "arithmetic mean of sample-level abs(y_true - y_pred)",
            "hardest_cluster_report_definition": "highest median MAE across six method series",
            "r2_included": False,
            "cross_task_average_included": False,
            "pooled_five_fold_metric_included": False,
        },
        "counts": {
            "tasks": len(TASK_ORDER),
            "methods": len(METHOD_ORDER),
            "clusters_per_task": len(FOLD_ORDER),
            "cluster_metrics": len(metrics),
            "sample_prediction_rows": len(source_data),
            "unique_task_samples": source_data[["task_id", "sample_id"]]
            .drop_duplicates()
            .shape[0],
        },
        "task_order": list(TASK_ORDER),
        "method_order": list(METHOD_ORDER),
        "cluster_colors": FOLD_COLORS,
        "selected_models": selection[
            ["task_id", "method_series", "model_id", "selected_model"]
        ].to_dict("records"),
        "environment": {
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
        "outputs": outputs,
    }
    _atomic_write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", root / "run_config.json"
    )
    _validate_no_forbidden_figures(root)
    return root

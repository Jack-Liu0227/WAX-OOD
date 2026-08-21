from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .loco_cluster_reporting import (
    FIGURE_DPI,
    FOLD_COLORS,
    FOLD_LABELS,
    FOLD_ORDER,
    FORBIDDEN_FIGURE_SUFFIXES,
    METHOD_ORDER,
    TASK_INFO,
    TASK_ORDER,
    _annotated_heatmap,
    _apply_style,
    _atomic_to_csv,
    _atomic_write_text,
    _package_versions,
    _panel_title,
    _save_png,
    _sha256,
    _task_limits,
    _validate_no_forbidden_figures,
    build_cluster_metrics,
    load_figure5_loco_selection,
)

CONFIDENCE_ORDER: tuple[str, ...] = ("High", "Medium", "Low")
CONFIDENCE_PLOT_ORDER: tuple[str, ...] = ("Medium", "High", "Low")
CONFIDENCE_STYLES: dict[str, dict[str, Any]] = {
    "High": {"marker": "o", "fill": "filled", "label": "High: filled circle"},
    "Medium": {"marker": "o", "fill": "open", "label": "Medium: open circle"},
    "Low": {"marker": "x", "fill": "line", "label": "Low: cross"},
}
GPT_TASK_PATH_MAP: dict[str, str] = {
    "al_uts_loco": "al_uts",
    "hea_el_loco": "hea_el",
    "hea_uts_loco": "hea_uts",
    "matbench_steel_ys_loco": "matbench_steel_ys",
    "steel_el_loco": "steel_el",
    "steel_uts_loco": "steel_uts",
    "ti_el_loco": "ti_el",
    "ti_uts_loco": "ti_uts",
}
FIGURE_FILENAMES: dict[str, str] = {
    task_id: f"figure_loco_cluster_confidence_{task_id}.png" for task_id in TASK_ORDER
}
VALUE_MATCH_TOLERANCE = 1.1e-4
SCHEMA_VERSION = 1
EXPECTED_SAMPLE_ROWS = 23_670
EXPECTED_NON_GPT_ROWS = 19_725
EXPECTED_GPT_ROWS = 3_945


def _require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} is missing required columns: {missing}")


def _normalize_confidence(values: pd.Series, label: str) -> pd.Series:
    normalized = values.astype(str).str.strip().str.casefold().map(
        {"high": "High", "medium": "Medium", "low": "Low"}
    )
    if normalized.isna().any():
        unknown = sorted(values[normalized.isna()].astype(str).unique())
        raise ValueError(f"{label} contains unknown confidence labels: {unknown}")
    return normalized


def load_non_gpt_confidence(
    calibration_samples: str | Path,
    selection: pd.DataFrame,
    *,
    expected_rows: int | None = EXPECTED_NON_GPT_ROWS,
) -> pd.DataFrame:
    source = Path(calibration_samples)
    if not source.is_file():
        raise FileNotFoundError(f"calibration sample table not found: {source}")
    pairs = selection[selection["method_series"].ne("fewshot_gpt54")][
        [
            "figure5_task_id",
            "task_id",
            "method_series",
            "selected_model",
        ]
    ].copy()
    with duckdb.connect() as connection:
        connection.register("selected_pairs", pairs)
        frame = connection.execute(
            """
            SELECT p.task_id, p.method_series, p.selected_model,
                   a.split_id AS fold_label, CAST(a.sample_id AS VARCHAR) AS sample_id,
                   a.y_true AS source_y_true, a.y_pred AS source_y_pred,
                   a.abs_error AS source_absolute_error,
                   a.uncertainty_score, a.confidence_tier
            FROM read_csv_auto(?) AS a
            INNER JOIN selected_pairs AS p
              ON a.task_id = p.figure5_task_id AND a.model = p.selected_model
            WHERE a.protocol = 'LOCO'
            """,
            [str(source)],
        ).fetchdf()
    if expected_rows is not None and len(frame) != expected_rows:
        raise ValueError(
            f"selected non-GPT confidence rows must total {expected_rows:,}; "
            f"found {len(frame):,}"
        )
    frame["confidence_tier"] = _normalize_confidence(
        frame["confidence_tier"], "non-GPT calibration samples"
    )
    for column in (
        "source_y_true",
        "source_y_pred",
        "source_absolute_error",
        "uncertainty_score",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any() or not np.isfinite(frame[column].to_numpy()).all():
            raise ValueError(f"non-GPT calibration samples contain non-finite {column}")
    expected_error = np.abs(frame["source_y_true"] - frame["source_y_pred"])
    if not np.allclose(
        frame["source_absolute_error"], expected_error, rtol=0.0, atol=VALUE_MATCH_TOLERANCE
    ):
        raise ValueError("non-GPT absolute errors do not match source predictions")
    if set(frame["fold_label"].astype(str)) != set(FOLD_ORDER):
        raise ValueError("non-GPT confidence samples must contain all five LOCO folds")
    frame["sample_id"] = frame["sample_id"].astype(str)
    if frame["sample_id"].str.strip().eq("").any():
        raise ValueError("non-GPT confidence samples contain blank sample IDs")
    frame["confidence_source"] = "uncertainty_tertile"
    frame["confidence_alignment_key"] = "sample_id"
    duplicates = frame.duplicated(
        ["task_id", "method_series", "fold_label", "sample_id"], keep=False
    )
    if duplicates.any():
        raise ValueError("selected non-GPT confidence rows are not one-to-one by sample")
    return frame


def _gpt_path_identity(path: Path) -> tuple[str, str]:
    task_matches = [task_id for token, task_id in GPT_TASK_PATH_MAP.items() if token in path.parts]
    fold_matches = [part for part in path.parts if part in FOLD_ORDER]
    if len(task_matches) != 1 or len(fold_matches) != 1:
        raise ValueError(f"cannot map GPT LOCO path to one task/fold: {path}")
    return task_matches[0], fold_matches[0]


def load_gpt_confidence(
    figure_manifest: str | Path,
    *,
    expected_rows: int | None = EXPECTED_GPT_ROWS,
) -> tuple[pd.DataFrame, list[Path]]:
    manifest_path = Path(figure_manifest)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Figure 5 manifest not found: {manifest_path}")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    try:
        file_records = payload["input_files"]["gpt_prediction_files"]
    except KeyError as error:
        raise ValueError("Figure 5 manifest is missing GPT prediction files") from error
    paths = [Path(record["path"]) for record in file_records if "loco" in record["path"].lower()]
    if len(paths) != 40:
        raise ValueError(f"Figure 5 manifest must contain 40 GPT LOCO files; found {len(paths)}")
    records: list[pd.DataFrame] = []
    identities: set[tuple[str, str]] = set()
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"GPT LOCO prediction file not found: {path}")
        task_id, fold_label = _gpt_path_identity(path)
        if (task_id, fold_label) in identities:
            raise ValueError(f"duplicate GPT task/fold source: {task_id}/{fold_label}")
        identities.add((task_id, fold_label))
        raw = pd.read_csv(path)
        _require_columns(raw, {"confidence"}, f"GPT source {task_id}/{fold_label}")
        true_columns = [column for column in raw.columns if column.endswith("_true")]
        predicted_columns = [column for column in raw.columns if column.endswith("_predicted")]
        if len(true_columns) != 1 or len(predicted_columns) != 1:
            raise ValueError(f"GPT source {task_id}/{fold_label} lacks one true/predicted pair")
        if task_id == "matbench_steel_ys":
            _require_columns(raw, {"__row_id__"}, f"GPT source {task_id}/{fold_label}")
            sample_id = (pd.to_numeric(raw["__row_id__"], errors="raise") + 1).astype(int).astype(str)
            alignment_key = "__row_id__ + 1"
        else:
            _require_columns(raw, {"ID"}, f"GPT source {task_id}/{fold_label}")
            sample_id = raw["ID"].astype(str)
            alignment_key = "ID"
        frame = pd.DataFrame(
            {
                "task_id": task_id,
                "method_series": "fewshot_gpt54",
                "selected_model": "GPT-5.4",
                "fold_label": fold_label,
                "sample_id": sample_id,
                "source_y_true": pd.to_numeric(raw[true_columns[0]], errors="coerce"),
                "source_y_pred": pd.to_numeric(raw[predicted_columns[0]], errors="coerce"),
                "confidence_tier": _normalize_confidence(
                    raw["confidence"], f"GPT source {task_id}/{fold_label}"
                ),
                "uncertainty_score": np.nan,
                "confidence_source": "semantic",
                "confidence_alignment_key": alignment_key,
            }
        )
        frame["source_absolute_error"] = np.abs(
            frame["source_y_true"] - frame["source_y_pred"]
        )
        records.append(frame)
    combined = pd.concat(records, ignore_index=True)
    expected_identities = {(task_id, fold) for task_id in TASK_ORDER for fold in FOLD_ORDER}
    if identities != expected_identities:
        raise ValueError("GPT manifest does not cover all eight tasks and five LOCO folds")
    if expected_rows is not None and len(combined) != expected_rows:
        raise ValueError(
            f"selected GPT confidence rows must total {expected_rows:,}; found {len(combined):,}"
        )
    numeric = combined[["source_y_true", "source_y_pred", "source_absolute_error"]]
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("GPT confidence sources contain non-finite true/predicted values")
    if combined["sample_id"].astype(str).str.strip().eq("").any():
        raise ValueError("GPT confidence sources contain blank sample IDs")
    duplicates = combined.duplicated(
        ["task_id", "method_series", "fold_label", "sample_id"], keep=False
    )
    if duplicates.any():
        raise ValueError("GPT confidence rows are not one-to-one by task/fold/sample")
    return combined, paths


def build_calibration_confidence_predictions(
    selection: pd.DataFrame,
    non_gpt: pd.DataFrame,
    gpt: pd.DataFrame,
    *,
    expected_rows: int | None = EXPECTED_SAMPLE_ROWS,
) -> pd.DataFrame:
    confidence = pd.concat([non_gpt, gpt], ignore_index=True)
    keys = ["task_id", "method_series", "selected_model", "fold_label", "sample_id"]
    if confidence.duplicated(keys, keep=False).any():
        raise ValueError("confidence sources contain duplicate task-method-sample rows")
    metadata_columns = [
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
    aligned = confidence.merge(
        selection[metadata_columns],
        on=["task_id", "method_series", "selected_model"],
        how="left",
        validate="many_to_one",
    )
    if aligned["figure5_task_id"].isna().any():
        raise ValueError("confidence sources include rows outside the Figure 5 model selection")
    if expected_rows is not None and len(aligned) != expected_rows:
        raise ValueError(
            f"combined confidence predictions must total {expected_rows:,}; "
            f"found {len(aligned):,}"
        )
    if set(aligned["task_id"]) != set(TASK_ORDER):
        raise ValueError("confidence predictions must contain the eight expected tasks")
    if set(aligned["method_series"]) != set(METHOD_ORDER):
        raise ValueError("confidence predictions must contain the six expected methods")
    if set(aligned["fold_label"].astype(str)) != set(FOLD_ORDER):
        raise ValueError("confidence predictions must contain fold_0 through fold_4")
    if set(aligned["confidence_tier"]) != set(CONFIDENCE_ORDER):
        raise ValueError("aligned confidence data must contain High, Medium, and Low")
    fold_counts = aligned.groupby(["task_id", "method_series"], sort=False)[
        "fold_label"
    ].nunique()
    if fold_counts.ne(len(FOLD_ORDER)).any():
        raise ValueError("each selected task-method must contain all five LOCO folds")
    task_method_counts = (
        aligned.groupby(["task_id", "method_series"], sort=False)["sample_id"]
        .nunique()
        .rename("sample_n")
        .reset_index()
        .merge(
            selection[["task_id", "method_series", "expected_task_n"]],
            on=["task_id", "method_series"],
            validate="one_to_one",
        )
    )
    if not task_method_counts["sample_n"].eq(task_method_counts["expected_task_n"]).all():
        raise ValueError("confidence sample counts do not match Figure 5 sample_n")
    sample_coverage = aligned.groupby(
        ["task_id", "fold_label", "sample_id"], sort=False
    )["method_series"].nunique()
    if sample_coverage.ne(len(METHOD_ORDER)).any():
        raise ValueError("confidence sample coverage must match across the six methods")
    truth_range = aligned.groupby(
        ["task_id", "fold_label", "sample_id"], sort=False
    )["source_y_true"].agg(lambda values: float(values.max() - values.min()))
    if truth_range.gt(VALUE_MATCH_TOLERANCE).any():
        raise ValueError("confidence y_true values must match across methods for each sample")
    aligned["fold_label"] = aligned["fold_label"].astype(str)
    aligned["cluster_label"] = aligned["fold_label"].map(FOLD_LABELS)
    aligned["split_id"] = aligned["fold_label"]
    aligned["y_true"] = aligned["source_y_true"]
    aligned["y_pred"] = aligned["source_y_pred"]
    aligned["absolute_error"] = aligned["source_absolute_error"]
    output_columns = [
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
        "confidence_tier",
        "uncertainty_score",
        "confidence_source",
        "confidence_alignment_key",
    ]
    task_rank = {task_id: index for index, task_id in enumerate(TASK_ORDER)}
    method_rank = {method: index for index, method in enumerate(METHOD_ORDER)}
    fold_rank = {fold: index for index, fold in enumerate(FOLD_ORDER)}
    return (
        aligned[output_columns]
        .assign(
            _task_rank=lambda frame: frame["task_id"].map(task_rank),
            _method_rank=lambda frame: frame["method_series"].map(method_rank),
            _fold_rank=lambda frame: frame["fold_label"].map(fold_rank),
        )
        .sort_values(
            ["_task_rank", "_method_rank", "_fold_rank", "sample_id"], kind="stable"
        )
        .drop(columns=["_task_rank", "_method_rank", "_fold_rank"])
        .reset_index(drop=True)
    )


def build_confidence_counts(aligned: pd.DataFrame) -> pd.DataFrame:
    group_columns = [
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
    ]
    observed = (
        aligned.groupby([*group_columns, "confidence_tier"], sort=False)
        .size()
        .rename("sample_n")
        .reset_index()
    )
    groups = aligned[group_columns].drop_duplicates()
    tiers = pd.DataFrame({"confidence_tier": CONFIDENCE_ORDER})
    groups["_join"] = 1
    tiers["_join"] = 1
    counts = groups.merge(tiers, on="_join").drop(columns="_join")
    counts = counts.merge(observed, on=[*group_columns, "confidence_tier"], how="left")
    counts["sample_n"] = counts["sample_n"].fillna(0).astype(int)
    counts["cluster_n"] = counts.groupby(group_columns, sort=False)["sample_n"].transform("sum")
    counts["proportion"] = counts["sample_n"] / counts["cluster_n"]
    if len(counts) != 8 * 5 * 6 * 3:
        raise ValueError(f"expected 720 confidence count rows; found {len(counts)}")
    if counts["sample_n"].sum() != len(aligned):
        raise ValueError("confidence counts do not sum to the aligned sample count")
    return counts


def _scatter_confidence(
    axis: plt.Axes,
    cluster: pd.DataFrame,
    *,
    fold_label: str,
    confidence_tier: str,
) -> None:
    color = FOLD_COLORS[fold_label]
    style = CONFIDENCE_STYLES[confidence_tier]
    common = {
        "x": cluster["y_true"],
        "y": cluster["y_pred"],
        "s": 10,
        "marker": style["marker"],
        "alpha": 0.62,
        "linewidths": 0.45,
        "rasterized": True,
    }
    if style["fill"] == "filled":
        axis.scatter(**common, facecolors=color, edgecolors="none")
    elif style["fill"] == "open":
        axis.scatter(**common, facecolors="none", edgecolors=color)
    else:
        axis.scatter(**common, color=color)


def plot_task_cluster_confidence(
    aligned: pd.DataFrame,
    metrics: pd.DataFrame,
    task_id: str,
) -> plt.Figure:
    task = aligned[aligned["task_id"].eq(task_id)].copy()
    task_metrics = metrics[metrics["task_id"].eq(task_id)].copy()
    if task.empty or task_metrics.empty:
        raise ValueError(f"missing confidence predictions or metrics for task {task_id!r}")
    task_label, target_unit = TASK_INFO[task_id]
    lower, upper = _task_limits(task)
    _apply_style()
    figure = plt.figure(figsize=(7.2, 8.55))
    grid = figure.add_gridspec(
        3,
        3,
        height_ratios=(1.0, 1.0, 0.72),
        left=0.09,
        right=0.96,
        bottom=0.07,
        top=0.80,
        hspace=0.42,
        wspace=0.28,
    )
    panel_labels = "abcdef"
    for index, method in enumerate(METHOD_ORDER):
        axis = figure.add_subplot(grid[index // 3, index % 3])
        method_frame = task[task["method_series"].eq(method)]
        selected_model = str(method_frame["selected_model"].iloc[0])
        for confidence_tier in CONFIDENCE_PLOT_ORDER:
            tier = method_frame[method_frame["confidence_tier"].eq(confidence_tier)]
            for fold_label in FOLD_ORDER:
                cluster = tier[tier["fold_label"].eq(fold_label)]
                if not cluster.empty:
                    _scatter_confidence(
                        axis,
                        cluster,
                        fold_label=fold_label,
                        confidence_tier=confidence_tier,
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
    cluster_handles = [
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
    confidence_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=4.5,
            markerfacecolor="#303030",
            markeredgecolor="none",
            label="High",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markersize=4.5,
            markerfacecolor="none",
            markeredgecolor="#303030",
            label="Medium",
        ),
        Line2D(
            [0],
            [0],
            marker="x",
            linestyle="none",
            markersize=4.5,
            markeredgecolor="#303030",
            label="Low",
        ),
    ]
    figure.legend(
        handles=cluster_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.925),
        ncol=5,
        handletextpad=0.35,
        columnspacing=0.9,
    )
    figure.legend(
        handles=confidence_handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.88),
        ncol=3,
        handletextpad=0.35,
        columnspacing=1.2,
        title="Confidence",
        title_fontsize=6,
    )
    figure.suptitle(
        f"{task_label}: LOCO predictions with confidence",
        x=0.09,
        y=0.98,
        ha="left",
        fontsize=10,
        fontweight="bold",
    )
    figure.text(
        0.09,
        0.949,
        "Color denotes held-out cluster; marker shape/fill denotes confidence tier.",
        ha="left",
        va="top",
        fontsize=6.3,
        color="#4D4D4D",
    )
    return figure


def _report(counts: pd.DataFrame) -> str:
    lines = [
        "# Calibration LOCO cluster confidence encoding",
        "",
        "The parity coordinates, absolute errors, confidence tiers, and cluster MAE values",
        "are computed from the same calibration prediction records. Cluster is encoded by",
        "color and confidence by marker shape and fill.",
        "",
    ]
    for task_id in TASK_ORDER:
        task = counts[counts["task_id"].eq(task_id)]
        task_label = TASK_INFO[task_id][0]
        total = task.groupby("confidence_tier", sort=False)["sample_n"].sum().reindex(
            CONFIDENCE_ORDER, fill_value=0
        )
        lines.extend(
            [
                f"## {task_label}",
                "",
                f"- High: {int(total['High'])} samples.",
                f"- Medium: {int(total['Medium'])} samples.",
                f"- Low: {int(total['Low'])} samples.",
                "",
            ]
        )
    return "\n".join(lines).rstrip() + "\n"


def _input_hash_records(paths: list[Path]) -> list[dict[str, str]]:
    return [{"path": str(path.resolve()), "sha256": _sha256(path)} for path in paths]


def write_loco_cluster_confidence_report(
    calibration_samples: str | Path,
    figure5_summary: str | Path,
    figure_manifest: str | Path,
    output_dir: str | Path,
    *,
    dpi: int = FIGURE_DPI,
    expected_sample_rows: int | None = EXPECTED_SAMPLE_ROWS,
    expected_non_gpt_rows: int | None = EXPECTED_NON_GPT_ROWS,
    expected_gpt_rows: int | None = EXPECTED_GPT_ROWS,
) -> Path:
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    calibration_path = Path(calibration_samples).resolve()
    summary_path = Path(figure5_summary).resolve()
    manifest_path = Path(figure_manifest).resolve()
    root = Path(output_dir).resolve()
    figures_dir = root / "figures"
    data_dir = root / "data"
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    _validate_no_forbidden_figures(root)

    selection = load_figure5_loco_selection(summary_path)
    non_gpt = load_non_gpt_confidence(
        calibration_path, selection, expected_rows=expected_non_gpt_rows
    )
    gpt, gpt_paths = load_gpt_confidence(manifest_path, expected_rows=expected_gpt_rows)
    source_data = build_calibration_confidence_predictions(
        selection,
        non_gpt,
        gpt,
        expected_rows=expected_sample_rows,
    )
    metrics = build_cluster_metrics(source_data)
    counts = build_confidence_counts(source_data)

    _atomic_to_csv(source_data, data_dir / "sample_predictions_with_confidence.csv")
    _atomic_to_csv(metrics, data_dir / "cluster_metrics.csv")
    _atomic_to_csv(counts, data_dir / "confidence_counts.csv")

    figure_paths: list[Path] = []
    for task_id in TASK_ORDER:
        figure = plot_task_cluster_confidence(source_data, metrics, task_id)
        destination = figures_dir / FIGURE_FILENAMES[task_id]
        try:
            _save_png(figure, destination, dpi=dpi)
        finally:
            plt.close(figure)
        figure_paths.append(destination)

    _atomic_write_text(_report(counts), root / "report.md")
    outputs = [
        *(path.relative_to(root).as_posix() for path in figure_paths),
        "data/sample_predictions_with_confidence.csv",
        "data/cluster_metrics.csv",
        "data/confidence_counts.csv",
        "report.md",
        "run_config.json",
    ]
    confidence_totals = (
        source_data["confidence_tier"].value_counts().reindex(CONFIDENCE_ORDER, fill_value=0)
    )
    gpt_totals = (
        source_data[source_data["method_series"].eq("fewshot_gpt54")]["confidence_tier"]
        .value_counts()
        .reindex(CONFIDENCE_ORDER, fill_value=0)
    )
    config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "stage": "calibration-loco-cluster-confidence",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": "LOCO",
        "figure_contract": {
            "core_conclusion": (
                "Confidence tiers can be inspected within the same LOCO parity geometry to "
                "test whether they occupy distinct prediction-error regions."
            ),
            "archetype": "quantitative_grid",
            "backend": "python_matplotlib",
            "dpi": dpi,
            "format": "png",
            "cluster_encoding": "color",
            "confidence_encoding": "marker shape and fill",
        },
        "inputs": {
            "calibration_samples": str(calibration_path),
            "calibration_samples_sha256": _sha256(calibration_path),
            "figure5_task_method_summary": str(summary_path),
            "figure5_task_method_summary_sha256": _sha256(summary_path),
            "figure5_manifest": str(manifest_path),
            "figure5_manifest_sha256": _sha256(manifest_path),
            "gpt_loco_prediction_files": _input_hash_records(gpt_paths),
        },
        "alignment": {
            "non_gpt": "figure5 task, selected model, LOCO fold, sample_id",
            "gpt_default": "task/fold and ID",
            "gpt_matbench_steel_ys": "task/fold and (__row_id__ + 1)",
            "prediction_coordinates": (
                "the calibration prediction record that supplies each confidence tier"
            ),
            "value_match_tolerance": VALUE_MATCH_TOLERANCE,
        },
        "statistics": {
            "cluster_mae_source": "sample_predictions_with_confidence.csv",
            "r2_included": False,
            "cross_task_average_included": False,
        },
        "confidence_encoding": {
            "order": list(CONFIDENCE_ORDER),
            "styles": CONFIDENCE_STYLES,
        },
        "counts": {
            "tasks": len(TASK_ORDER),
            "methods": len(METHOD_ORDER),
            "sample_rows": len(source_data),
            "non_gpt_rows": int(source_data["method_series"].ne("fewshot_gpt54").sum()),
            "gpt_rows": int(source_data["method_series"].eq("fewshot_gpt54").sum()),
            "cluster_metrics": len(metrics),
            "confidence_count_rows": len(counts),
            "confidence_totals": {tier: int(confidence_totals[tier]) for tier in CONFIDENCE_ORDER},
            "gpt_confidence_totals": {tier: int(gpt_totals[tier]) for tier in CONFIDENCE_ORDER},
        },
        "environment": {
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
        "outputs": outputs,
    }
    _atomic_write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", root / "run_config.json"
    )
    forbidden = [
        path for path in root.rglob("*") if path.suffix.lower() in FORBIDDEN_FIGURE_SUFFIXES
    ]
    if forbidden:
        raise ValueError(f"output directory contains forbidden figure formats: {forbidden}")
    return root

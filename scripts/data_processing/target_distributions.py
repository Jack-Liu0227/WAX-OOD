from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from .artifact_writer import safe_path_part
from .split_manifests import PartitionFiles, SplitManifestGroup, discover_split_manifests


TRAIN_COLOR = "tab:blue"
TEST_COLOR = "tab:orange"
SUMMARY_COLUMNS = [
    "alloy_type",
    "dataset_name",
    "data_file",
    "target_column",
    "split_strategy",
    "fold_index",
    "partition",
    "partition_label",
    "source_file",
    "total_count",
    "valid_count",
    "missing_count",
    "mean",
    "std",
    "min",
    "q25",
    "median",
    "q75",
    "max",
]
DATA_COLUMNS = [
    "alloy_type",
    "dataset_name",
    "data_file",
    "target_column",
    "split_strategy",
    "fold_index",
    "partition",
    "partition_label",
    "source_file",
    "source_row_index",
    "target_value",
]
GROUP_KEY_COLUMNS = [
    "alloy_type",
    "dataset_name",
    "target_column",
    "split_strategy",
]


@dataclass(frozen=True, slots=True)
class LoadedPartition:
    files: PartitionFiles
    train_values: pd.Series
    test_values: pd.Series
    train_total_count: int
    test_total_count: int


def _load_target_values(path: Path, target_column: str) -> tuple[pd.Series, int]:
    try:
        frame = pd.read_csv(path, usecols=[target_column])
    except ValueError as exc:
        raise ValueError(f"target column {target_column!r} not found in {path}") from exc
    numeric = pd.to_numeric(frame[target_column], errors="coerce")
    values = numeric.dropna().astype(float)
    if values.empty:
        raise ValueError(f"target column {target_column!r} contains no valid values in {path}")
    return values, int(len(numeric))


def load_group_partitions(group: SplitManifestGroup) -> list[LoadedPartition]:
    loaded: list[LoadedPartition] = []
    for files in group.partitions:
        train_values, train_total = _load_target_values(files.train_file, group.target_column)
        test_values, test_total = _load_target_values(files.test_file, group.target_column)
        loaded.append(
            LoadedPartition(
                files=files,
                train_values=train_values,
                test_values=test_values,
                train_total_count=train_total,
                test_total_count=test_total,
            )
        )
    return loaded


def _summary_row(
    group: SplitManifestGroup,
    loaded: LoadedPartition,
    *,
    partition: str,
) -> dict[str, Any]:
    if partition == "train":
        values = loaded.train_values
        total_count = loaded.train_total_count
        label = loaded.files.train_label
        source_file = loaded.files.train_file
    else:
        values = loaded.test_values
        total_count = loaded.test_total_count
        label = loaded.files.test_label
        source_file = loaded.files.test_file

    quantiles = values.quantile([0.25, 0.5, 0.75])
    return {
        "alloy_type": group.alloy_type,
        "dataset_name": group.dataset_name,
        "data_file": group.data_file,
        "target_column": group.target_column,
        "split_strategy": group.split_strategy,
        "fold_index": loaded.files.fold_index,
        "partition": partition,
        "partition_label": label,
        "source_file": str(source_file),
        "total_count": total_count,
        "valid_count": int(len(values)),
        "missing_count": int(total_count - len(values)),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else math.nan,
        "min": float(values.min()),
        "q25": float(quantiles.loc[0.25]),
        "median": float(quantiles.loc[0.5]),
        "q75": float(quantiles.loc[0.75]),
        "max": float(values.max()),
    }


def summarize_group(
    group: SplitManifestGroup,
    loaded_partitions: Sequence[LoadedPartition],
) -> pd.DataFrame:
    rows = [
        _summary_row(group, loaded, partition=partition)
        for loaded in loaded_partitions
        for partition in ("train", "test")
    ]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def build_group_distribution_data(
    group: SplitManifestGroup,
    loaded_partitions: Sequence[LoadedPartition],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for loaded in loaded_partitions:
        partitions = (
            (
                "train",
                loaded.files.train_label,
                loaded.files.train_file,
                loaded.train_values,
            ),
            (
                "test",
                loaded.files.test_label,
                loaded.files.test_file,
                loaded.test_values,
            ),
        )
        for partition, label, source_file, values in partitions:
            for source_row_index, target_value in values.items():
                rows.append(
                    {
                        "alloy_type": group.alloy_type,
                        "dataset_name": group.dataset_name,
                        "data_file": group.data_file,
                        "target_column": group.target_column,
                        "split_strategy": group.split_strategy,
                        "fold_index": loaded.files.fold_index,
                        "partition": partition,
                        "partition_label": label,
                        "source_file": str(source_file),
                        "source_row_index": int(source_row_index),
                        "target_value": float(target_value),
                    }
                )
    return pd.DataFrame(rows, columns=DATA_COLUMNS)


def _distribution_bounds(loaded_partitions: Sequence[LoadedPartition]) -> tuple[float, float]:
    values = np.concatenate(
        [
            series.to_numpy(dtype=float)
            for loaded in loaded_partitions
            for series in (loaded.train_values, loaded.test_values)
        ]
    )
    lower = float(np.min(values))
    upper = float(np.max(values))
    if math.isclose(lower, upper):
        padding = max(abs(lower) * 0.05, 0.5)
        return lower - padding, upper + padding
    padding = (upper - lower) * 0.02
    return lower - padding, upper + padding


def _plot_kde(axes, values: pd.Series, grid: np.ndarray, *, color: str, label: str) -> None:
    array = values.to_numpy(dtype=float)
    if len(array) < 2 or np.unique(array).size < 2:
        return
    try:
        density = gaussian_kde(array)(grid)
    except (ValueError, np.linalg.LinAlgError):
        return
    axes.plot(grid, density, color=color, linewidth=1.8, label=label)


def _plot_partition_panel(
    axes,
    loaded: LoadedPartition,
    *,
    target_column: str,
    bin_edges: np.ndarray,
    grid: np.ndarray,
) -> None:
    axes.hist(
        loaded.train_values,
        bins=bin_edges,
        density=True,
        alpha=0.28,
        color=TRAIN_COLOR,
        label=f"{loaded.files.train_label} histogram",
    )
    axes.hist(
        loaded.test_values,
        bins=bin_edges,
        density=True,
        alpha=0.36,
        color=TEST_COLOR,
        label=f"{loaded.files.test_label} histogram",
    )
    _plot_kde(
        axes,
        loaded.train_values,
        grid,
        color=TRAIN_COLOR,
        label=f"{loaded.files.train_label} KDE",
    )
    _plot_kde(
        axes,
        loaded.test_values,
        grid,
        color=TEST_COLOR,
        label=f"{loaded.files.test_label} KDE",
    )
    fold_title = "single split" if loaded.files.fold_index is None else f"fold {loaded.files.fold_index}"
    axes.set_title(
        f"{fold_title} | train n={len(loaded.train_values)}, test n={len(loaded.test_values)}"
    )
    axes.set_xlabel(target_column)
    axes.set_ylabel("density")
    axes.grid(alpha=0.18)


def render_group_plot(
    group: SplitManifestGroup,
    loaded_partitions: Sequence[LoadedPartition],
    output_path: Path,
    *,
    bins: int,
    dpi: int,
    max_panels_per_figure: int = 10,
) -> list[Path]:
    if max_panels_per_figure <= 0:
        raise ValueError("--max-panels-per-figure must be a positive integer")
    lower, upper = _distribution_bounds(loaded_partitions)
    bin_edges = np.linspace(lower, upper, bins + 1)
    grid = np.linspace(lower, upper, 400)
    total_panels = len(loaded_partitions)
    page_count = math.ceil(total_panels / max_panels_per_figure)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    for stale in output_path.parent.glob(f"{output_path.stem}*.png"):
        if stale.is_file():
            stale.unlink()

    written: list[Path] = []
    for page_index in range(page_count):
        start = page_index * max_panels_per_figure
        page_partitions = loaded_partitions[start : start + max_panels_per_figure]
        panel_count = len(page_partitions)
        columns = 1 if panel_count == 1 else 2
        rows = math.ceil(panel_count / columns)
        figure, axes_grid = plt.subplots(
            rows,
            columns,
            figsize=(8 * columns, 4.8 * rows),
            squeeze=False,
            sharex=True,
        )
        axes_list = list(axes_grid.flat)
        for axes, loaded in zip(axes_list[:panel_count], page_partitions, strict=True):
            _plot_partition_panel(
                axes,
                loaded,
                target_column=group.target_column,
                bin_edges=bin_edges,
                grid=grid,
            )
            axes.set_xlim(lower, upper)
        for axes in axes_list[panel_count:]:
            axes.set_visible(False)

        handles, labels = axes_list[0].get_legend_handles_labels()
        if handles:
            figure.legend(handles, labels, loc="upper right", fontsize=8)
        page_label = "" if page_count == 1 else f" | page {page_index + 1}/{page_count}"
        figure.suptitle(
            f"{group.alloy_type} / {group.dataset_name} / {group.target_column}\n"
            f"{group.split_strategy}{page_label}",
            fontsize=13,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        page_path = (
            output_path
            if page_count == 1
            else output_path.with_name(
                f"{output_path.stem}_page_{page_index + 1:02d}{output_path.suffix}"
            )
        )
        figure.savefig(page_path, dpi=dpi)
        plt.close(figure)
        written.append(page_path)
    return written


def _group_output_dir(output_root: Path, group: SplitManifestGroup) -> Path:
    return (
        output_root
        / safe_path_part(group.alloy_type)
        / safe_path_part(group.dataset_name)
        / safe_path_part(group.target_column)
        / safe_path_part(group.split_strategy)
    )


def _merge_report_frame(
    existing_path: Path,
    generated: pd.DataFrame,
    *,
    merge_existing: bool,
) -> pd.DataFrame:
    if not merge_existing or not existing_path.is_file():
        return generated.reset_index(drop=True)
    existing = pd.read_csv(existing_path)
    missing = [column for column in GROUP_KEY_COLUMNS if column not in existing.columns]
    if missing:
        raise ValueError(
            f"cannot merge {existing_path}; missing group columns: {', '.join(missing)}"
        )
    generated_keys = pd.MultiIndex.from_frame(generated.loc[:, GROUP_KEY_COLUMNS])
    existing_keys = pd.MultiIndex.from_frame(existing.loc[:, GROUP_KEY_COLUMNS])
    retained = existing.loc[~existing_keys.isin(generated_keys)].copy()
    return pd.concat([retained, generated], ignore_index=True)


def _write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    temporary.replace(path)


def generate_distribution_reports(
    groups: Sequence[SplitManifestGroup],
    *,
    output_root: Path,
    bins: int,
    dpi: int,
    max_panels_per_figure: int = 10,
    merge_existing: bool = False,
) -> dict[str, Any]:
    if bins <= 0:
        raise ValueError("--bins must be a positive integer")
    if dpi <= 0:
        raise ValueError("--dpi must be a positive integer")
    if max_panels_per_figure <= 0:
        raise ValueError("--max-panels-per-figure must be a positive integer")

    summary_frames: list[pd.DataFrame] = []
    data_frames: list[pd.DataFrame] = []
    plot_paths: list[Path] = []
    for group in groups:
        loaded = load_group_partitions(group)
        group_output = _group_output_dir(output_root, group)
        plot_path = group_output / "target_distribution.png"
        stats_path = group_output / "distribution_stats.csv"
        data_path = group_output / "target_distribution_data.csv"
        written_plots = render_group_plot(
            group,
            loaded,
            plot_path,
            bins=bins,
            dpi=dpi,
            max_panels_per_figure=max_panels_per_figure,
        )
        group_summary = summarize_group(group, loaded)
        group_data = build_group_distribution_data(group, loaded)
        group_output.mkdir(parents=True, exist_ok=True)
        group_summary.to_csv(stats_path, index=False, encoding="utf-8-sig")
        group_data.to_csv(data_path, index=False, encoding="utf-8-sig")
        summary_frames.append(group_summary)
        data_frames.append(group_data)
        plot_paths.extend(written_plots)

    generated_summary = pd.concat(summary_frames, ignore_index=True)
    generated_data = pd.concat(data_frames, ignore_index=True)
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "distribution_stats.csv"
    data_path = output_root / "target_distribution_data.csv"
    combined = _merge_report_frame(
        summary_path,
        generated_summary,
        merge_existing=merge_existing,
    )
    combined_data = _merge_report_frame(
        data_path,
        generated_data,
        merge_existing=merge_existing,
    )
    _write_csv_atomic(combined, summary_path)
    _write_csv_atomic(combined_data, data_path)
    return {
        "manifest_count": len(groups),
        "plot_count": len(plot_paths),
        "partition_count": sum(len(group.partitions) for group in groups),
        "summary_row_count": int(len(combined)),
        "summary_file": str(summary_path.resolve()),
        "data_row_count": int(len(combined_data)),
        "data_file": str(data_path.resolve()),
        "output_root": str(output_root.resolve()),
    }


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Plot train/test target-property distributions from OOD split manifests"
    )
    parser.add_argument("--input-root", default="output/ood_splits")
    parser.add_argument("--output-root", default="output/target_distributions")
    parser.add_argument("--alloy", action="append")
    parser.add_argument("--target", action="append")
    parser.add_argument("--strategy", action="append")
    parser.add_argument("--bins", type=int, default=30)
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--max-panels-per-figure", type=int, default=10)
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="replace selected groups in the root aggregate CSVs without dropping other groups",
    )
    return parser


def _resolve_from_project(path_value: str, project_root: Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else project_root / path


def run_cli(argv: list[str] | None, *, project_root: Path) -> int:
    args = build_argument_parser().parse_args(argv)
    input_root = _resolve_from_project(args.input_root, project_root)
    output_root = _resolve_from_project(args.output_root, project_root)
    try:
        groups = discover_split_manifests(
            input_root,
            project_root=project_root,
            alloys=args.alloy,
            targets=args.target,
            strategies=args.strategy,
        )
        report = generate_distribution_reports(
            groups,
            output_root=output_root,
            bins=args.bins,
            dpi=args.dpi,
            max_panels_per_figure=args.max_panels_per_figure,
            merge_existing=args.merge_existing,
        )
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0

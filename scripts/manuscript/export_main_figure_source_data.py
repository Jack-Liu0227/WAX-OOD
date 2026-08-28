"""Export panel-level source data for the finalized main-figure PNG files.

Figure 1 is intentionally excluded. Figure 3 is rebuilt from ``OOD/results`` using
exactly the manuscript's canonical-data pipeline before its three mean-rank panels
are exported. The other figures are traced to the source tables named in the final
analysis outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
MAIN_FIGURE_DIR = ROOT / "manuscript" / "submission_package" / "figures" / "main"
DEFAULT_OUTPUT_ROOT = MAIN_FIGURE_DIR / "source_data"
EXPORTER = (
    ROOT
    / ".agents"
    / "skills"
    / "figure-source-data-export"
    / "scripts"
    / "export_figure_bundle.py"
)
FRAMEWORK_SOURCE_DIR = ROOT / "output" / "paper_figures" / "wx_wy_wax_framework_v6"
CALIBRATION_ROOT = ROOT / "output" / "calibration" / "figures" / "final_with_gpt"
TRAINING_SIZE_ROOT = ROOT / "output" / "training_size_ood"
CANONICAL_REBUILD_SCRIPT = (
    ROOT / "manuscript" / "draft-v6" / "scripts" / "rebuild_canonical_data.py"
)
CANONICAL_ARCHIVE = ROOT / "manuscript" / "draft-v6" / "data" / "canonical_model_performance.csv"

TASK_ORDER = (
    "Al-UTS",
    "HEA-El",
    "HEA-UTS",
    "Matbench Steel-YS",
    "Steel-El",
    "Steel-UTS",
    "Ti-El",
    "Ti-UTS",
)
RANK_METHOD_ORDER = (
    "Traditional-best",
    "BERT-best",
    "TabPFN Numeric",
    "TabPFN Text",
    "LLM-Prop",
    "GPT-5.4",
)
CALIBRATION_METHOD_ORDER = (
    "Traditional-best",
    "BERT-best",
    "LLM-Prop",
    "TabPFN-2.5-Plus-Numeric",
    "TabPFN-2.5-Plus-Text",
    "GPT-5.4",
)
TRAINING_METHOD_ORDER = (
    "Traditional-best",
    "BERT-best",
    "LLM-Prop",
    "TabPFN Numeric",
    "TabPFN Text",
    "GPT-5.4",
)
TRAINING_DISPLAY_LABELS = {
    "Traditional-best": "Traditional (best)",
    "BERT-best": "BERT (best)",
    "LLM-Prop": "LLM-Prop",
    "TabPFN Numeric": "TabPFN-2.5+ (Numeric)",
    "TabPFN Text": "TabPFN-2.5+ (Text)",
    "GPT-5.4": "GPT-5.4",
}
CALIBRATION_DISPLAY_LABELS = {
    "Traditional-best": "Traditional-best",
    "BERT-best": "BERT-best",
    "LLM-Prop": "LLM-Prop",
    "TabPFN-2.5-Plus-Numeric": "TabPFN Numeric",
    "TabPFN-2.5-Plus-Text": "TabPFN Text",
    "GPT-5.4": "GPT-5.4",
}
PROTOCOL_ORDER = (
    "RandomCV",
    "LOCO",
    "Extrapolation",
    "SparseXsingle",
    "SparseXcluster",
    "SparseYsingle",
    "SparseYcluster",
)
ENVIRONMENT_ORDER = (
    ("random_cv", "fold_0"),
    ("random_cv", "fold_1"),
    ("random_cv", "fold_2"),
    ("random_cv", "fold_3"),
    ("random_cv", "fold_4"),
    ("target_extrapolation", "single"),
    ("loco", "fold_0"),
    ("loco", "fold_1"),
    ("loco", "fold_2"),
    ("loco", "fold_3"),
    ("loco", "fold_4"),
    ("sparse_x_single", "single"),
    ("sparse_x_cluster", "single"),
    ("sparse_y_single", "single"),
    ("sparse_y_cluster", "single"),
)


@dataclass(frozen=True)
class FigureSpec:
    figure_id: str
    manuscript_figure: str
    panels: tuple[str, ...]
    build_panels: Callable[[Path], dict[str, Path]]
    source_paths: tuple[Path, ...]
    note: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _write_csv(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    frame.to_csv(temporary, index=False, encoding="utf-8-sig")
    os.replace(temporary, path)
    return path


def _ordered(frame: pd.DataFrame, column: str, order: Sequence[str]) -> pd.DataFrame:
    output = frame.copy()
    output[column] = pd.Categorical(output[column], categories=order, ordered=True)
    output = output.sort_values(column, kind="stable")
    output[column] = output[column].astype("object")
    return output


def _figure2_panels(_: Path) -> dict[str, Path]:
    source = FRAMEWORK_SOURCE_DIR / "source_data"
    return {
        "a": source / "environment_severity_raw.csv",
        "b": source / "partial_effects_raw.csv",
        "c": source / "variance_decomposition_raw.csv",
    }


def _load_rebuild_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "wax_rebuild_canonical_data",
        CANONICAL_REBUILD_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to import {CANONICAL_REBUILD_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _canonical_archive_matches(rebuilt: pd.DataFrame) -> bool:
    archived = pd.read_csv(CANONICAL_ARCHIVE)
    archived = archived[list(rebuilt.columns)].sort_values(
        ["split_type", "subset", "task", "protocol_label", "method"],
        kind="stable",
    )
    archived = archived.reset_index(drop=True)
    rebuilt = rebuilt.reset_index(drop=True)
    if len(rebuilt) != len(archived):
        return False
    for column in rebuilt.columns:
        if pd.api.types.is_numeric_dtype(rebuilt[column]):
            left = pd.to_numeric(rebuilt[column], errors="coerce").to_numpy(dtype=float)
            right = pd.to_numeric(archived[column], errors="coerce").to_numpy(dtype=float)
            if not np.allclose(left, right, rtol=0.0, atol=1e-12, equal_nan=True):
                return False
        else:
            left = rebuilt[column].fillna("<NA>").astype(str)
            right = archived[column].fillna("<NA>").astype(str)
            if not left.equals(right):
                return False
    return True


def _figure3_panels(staging: Path) -> dict[str, Path]:
    module = _load_rebuild_module()
    canonical, table2, table_s5 = module.build_canonical_data_from_raw(write=False)
    if len(canonical) != 912 or len(table2) != 30 or len(table_s5) != 144:
        raise ValueError("Figure 3 canonical rebuild returned unexpected row counts")
    if not _canonical_archive_matches(canonical):
        raise ValueError("Figure 3 raw rebuild does not match the archived canonical table")

    regimes = (
        (
            "a",
            "Pure OOD",
            canonical[canonical["split_type"].eq("Pure") & canonical["protocol"].ne("RandCV")],
        ),
        (
            "b",
            "Hybrid Set A",
            canonical[
                canonical["split_type"].eq("Hybrid") & canonical["subset"].eq("Set A")
            ],
        ),
        (
            "c",
            "Hybrid Set B",
            canonical[
                canonical["split_type"].eq("Hybrid") & canonical["subset"].eq("Set B")
            ],
        ),
    )
    outputs: dict[str, Path] = {}
    for panel, regime, data in regimes:
        summary = (
            data[data["complete_case"]]
            .groupby(["task", "method"], as_index=False, sort=False)
            .agg(mean_rank=("rank", "mean"), comparison_count=("rank", "size"))
        )
        summary["regime"] = regime
        summary["display_mean_rank"] = summary["mean_rank"].round(1)
        summary["task"] = pd.Categorical(summary["task"], TASK_ORDER, ordered=True)
        summary["method"] = pd.Categorical(summary["method"], RANK_METHOD_ORDER, ordered=True)
        summary = summary.sort_values(["task", "method"], kind="stable")
        summary[["task", "method"]] = summary[["task", "method"]].astype("object")
        summary = summary[
            [
                "regime",
                "task",
                "method",
                "mean_rank",
                "display_mean_rank",
                "comparison_count",
            ]
        ]
        if len(summary) != 48 or set(summary["comparison_count"]) != {6}:
            raise ValueError(f"Figure 3 panel {panel} has unexpected comparison coverage")
        outputs[panel] = _write_csv(summary, staging / f"Figure_3{panel}.csv")
    return outputs


def _figure4_panels(staging: Path) -> dict[str, Path]:
    source = FRAMEWORK_SOURCE_DIR / "source_data"
    matrix = pd.read_csv(
        source / "ti_uts_attribution_matrix.csv",
        header=[0, 1],
        index_col=0,
    )
    matrix.columns = pd.MultiIndex.from_tuples(
        [(str(level0), str(level1)) for level0, level1 in matrix.columns]
    )
    matrix = matrix.reindex(columns=pd.MultiIndex.from_tuples(ENVIRONMENT_ORDER))
    if matrix.shape != (15, 15) or matrix.isna().any().any():
        raise ValueError("Unexpected Ti-UTS attribution matrix shape or missing values")

    extra = matrix[("target_extrapolation", "single")].sort_values(ascending=False)
    panel_a = pd.DataFrame(
        {
            "feature_name": extra.index.astype(str),
            "contribution_fraction": extra.to_numpy(dtype=float),
            "contribution_pct": 100.0 * extra.to_numpy(dtype=float),
            "display_rank": np.arange(1, len(extra) + 1),
        }
    )
    if not np.isclose(panel_a["contribution_fraction"].sum(), 1.0, atol=1e-10):
        raise ValueError("Figure 4 panel a contributions do not sum to one")

    ood_columns = [column for column in matrix.columns if column[0] != "random_cv"]
    feature_order = matrix.loc[:, ood_columns].mean(axis=1).sort_values(ascending=False).index
    ordered_matrix = matrix.loc[feature_order, :]
    panel_c = pd.DataFrame({"feature_name": ordered_matrix.index.astype(str)})
    for strategy, fold in ENVIRONMENT_ORDER:
        panel_c[f"{strategy}__{fold}_pct"] = (
            100.0 * ordered_matrix[(strategy, fold)].to_numpy(dtype=float)
        )

    panel_a_path = _write_csv(panel_a, staging / "Figure_4a.csv")
    panel_c_path = _write_csv(panel_c, staging / "Figure_4c.csv")
    return {
        "a": panel_a_path,
        "b": source / "ti_uts_sample_target_beeswarm.csv",
        "c": panel_c_path,
        "d": source / "ti_uts_error_model_coefficients_raw.csv",
    }


def _figure5_panels(staging: Path) -> dict[str, Path]:
    source = CALIBRATION_ROOT / "data"
    tier = pd.read_csv(source / "method_tier_summary.csv")
    protocol = pd.read_csv(source / "method_protocol_summary.csv")

    panel_a = tier[tier["protocol"].eq("All")].copy()
    panel_a.insert(2, "display_method", panel_a["method"].map(CALIBRATION_DISPLAY_LABELS))
    method_order = {method: index for index, method in enumerate(CALIBRATION_METHOD_ORDER)}
    tier_order = {"High": 0, "Medium": 1, "Low": 2}
    panel_a["_method_order"] = panel_a["method"].map(method_order)
    panel_a["_tier_order"] = panel_a["confidence_tier"].map(tier_order)
    panel_a = panel_a.sort_values(["_method_order", "_tier_order"], kind="stable")
    panel_a = panel_a.drop(columns=["_method_order", "_tier_order"])

    panel_b = protocol[
        [
            "method",
            "protocol",
            "discrimination_mean",
            "discrimination_valid_count",
            "discrimination_total_count",
        ]
    ].copy()
    panel_b.insert(1, "display_method", panel_b["method"].map(CALIBRATION_DISPLAY_LABELS))
    protocol_order = {protocol: index for index, protocol in enumerate(PROTOCOL_ORDER)}
    panel_b["_method_order"] = panel_b["method"].map(method_order)
    panel_b["_protocol_order"] = panel_b["protocol"].map(protocol_order)
    panel_b = panel_b.sort_values(["_method_order", "_protocol_order"], kind="stable")
    panel_b = panel_b.drop(columns=["_method_order", "_protocol_order"])

    panel_c = protocol[
        [
            "method",
            "protocol",
            "tier_spearman_mean",
            "tier_spearman_valid_count",
            "tier_spearman_total_count",
            "tier_spearman_valid_percent",
        ]
    ].copy()
    panel_c.insert(1, "display_method", panel_c["method"].map(CALIBRATION_DISPLAY_LABELS))
    panel_c["_method_order"] = panel_c["method"].map(method_order)
    panel_c["_protocol_order"] = panel_c["protocol"].map(protocol_order)
    panel_c = panel_c.sort_values(["_method_order", "_protocol_order"], kind="stable")
    panel_c = panel_c.drop(columns=["_method_order", "_protocol_order"])

    if len(panel_a) != 18 or len(panel_b) != 42 or len(panel_c) != 42:
        raise ValueError("Unexpected calibration panel row counts")
    return {
        "a": _write_csv(panel_a, staging / "Figure_5a.csv"),
        "b": _write_csv(panel_b, staging / "Figure_5b.csv"),
        "c": _write_csv(panel_c, staging / "Figure_5c.csv"),
    }


def _hierarchical_interval(
    group: pd.DataFrame,
    metric: str,
    *,
    rng: np.random.Generator,
    iterations: int,
) -> tuple[float, float, float, int, int]:
    task_arrays = [
        task_frame.sort_values("repeat_id", kind="stable")[metric].to_numpy(dtype=float)
        for _, task_frame in group.groupby("task_id", sort=True)
    ]
    if not task_arrays:
        raise ValueError("Cannot bootstrap an empty training-size group")
    repeat_counts = {len(values) for values in task_arrays}
    if len(repeat_counts) != 1:
        raise ValueError(f"Training-size group has unequal repeat counts: {repeat_counts}")
    values = np.stack(task_arrays)
    task_count, repeat_count = values.shape
    point = float(values.mean(axis=1).mean())
    task_indices = rng.integers(0, task_count, size=(iterations, task_count))
    repeat_indices = rng.integers(
        0,
        repeat_count,
        size=(iterations, task_count, repeat_count),
    )
    sampled = values[task_indices[:, :, None], repeat_indices]
    bootstrap = sampled.mean(axis=(1, 2))
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return point, float(low), float(high), task_count, repeat_count


def _training_panel_summary(
    data: pd.DataFrame,
    *,
    failure_axis: str,
    metric: str,
    iterations: int,
    seed: int,
    stream_offset: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(np.random.SeedSequence([seed, stream_offset]))
    rows: list[dict[str, object]] = []
    stream_index = 0
    for method in TRAINING_METHOD_ORDER:
        for fraction in (0.2, 0.4, 0.6, 0.8, 1.0):
            group = data[
                data["display_method"].eq(method)
                & data["failure_axis"].eq(failure_axis)
                & np.isclose(data["training_fraction"], fraction)
            ]
            point, low, high, task_count, repeat_count = _hierarchical_interval(
                group,
                metric,
                rng=rng,
                iterations=iterations,
            )
            rows.append(
                {
                    "source_method": method,
                    "display_method": TRAINING_DISPLAY_LABELS[method],
                    "failure_axis": failure_axis,
                    "training_fraction": fraction,
                    "task_count": task_count,
                    "repeat_count_per_task": repeat_count,
                    f"mean_{metric}": point,
                    "ci95_low": low,
                    "ci95_high": high,
                    "bootstrap_iterations": iterations,
                    "bootstrap_seed": seed,
                    "bootstrap_stream": stream_offset,
                    "bootstrap_group_index": stream_index,
                }
            )
            stream_index += 1
    output = pd.DataFrame(rows)
    if len(output) != 30:
        raise ValueError("Training-size panel does not contain 30 plotted points")
    if not (output["ci95_low"] <= output[f"mean_{metric}"]).all():
        raise ValueError("Training-size lower confidence interval exceeds its mean")
    if not (output[f"mean_{metric}"] <= output["ci95_high"]).all():
        raise ValueError("Training-size upper confidence interval is below its mean")
    return output


def _figure6_panels(
    staging: Path,
    *,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> dict[str, Path]:
    base = pd.read_csv(TRAINING_SIZE_ROOT / "csv" / "selected_degradation_ratio_by_repeat.csv")
    gpt = pd.read_csv(
        TRAINING_SIZE_ROOT / "figures" / "data" / "gpt54_degradation_ratio_by_repeat.csv"
    )
    columns = [
        "task_id",
        "display_method",
        "failure_axis",
        "training_fraction",
        "repeat_id",
        "ood_mae",
        "degradation_ratio",
    ]
    combined = pd.concat([base[columns], gpt[columns]], ignore_index=True)
    task_sets = [
        set(combined.loc[combined["display_method"].eq(method), "task_id"])
        for method in TRAINING_METHOD_ORDER
    ]
    common_tasks = sorted(set.intersection(*task_sets))
    if len(common_tasks) != 8:
        raise ValueError(f"Expected eight common training-size tasks, found {len(common_tasks)}")
    combined = combined[combined["task_id"].isin(common_tasks)].copy()

    panel_specs = (
        ("a", "top_tail_distant_loco", "degradation_ratio", 1),
        ("b", "top20_property_extreme", "degradation_ratio", 2),
        ("c", "top_tail_distant_loco", "ood_mae", 3),
        ("d", "top20_property_extreme", "ood_mae", 4),
    )
    outputs: dict[str, Path] = {}
    for panel, axis, metric, stream_offset in panel_specs:
        summary = _training_panel_summary(
            combined,
            failure_axis=axis,
            metric=metric,
            iterations=bootstrap_iterations,
            seed=bootstrap_seed,
            stream_offset=stream_offset,
        )
        outputs[panel] = _write_csv(summary, staging / f"Figure_6{panel}.csv")
    return outputs


def _run_exporter(
    *,
    figure_id: str,
    figure: Path,
    panel_paths: dict[str, Path],
    output_dir: Path,
) -> str:
    command = [
        sys.executable,
        str(EXPORTER),
        "--figure-id",
        figure_id,
        "--figure",
        str(figure),
    ]
    for label, panel_path in panel_paths.items():
        command.extend(["--panel", f"{label}={panel_path}"])
    command.extend(["--output-dir", str(output_dir)])
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _rename_workbook_sheets(workbook_path: Path, figure_id: str, panels: Sequence[str]) -> None:
    workbook = load_workbook(workbook_path)
    expected = [f"{figure_id}{panel}" for panel in panels]
    if workbook.sheetnames != expected:
        raise ValueError(
            f"Unexpected sheet order in {workbook_path}: {workbook.sheetnames}; expected {expected}"
        )
    for old_name, panel in zip(expected, panels):
        workbook[old_name].title = panel
    workbook.properties.title = f"{figure_id} panel-level source data"
    workbook.properties.subject = "Worksheets correspond exactly to the visible panel labels."
    temporary = workbook_path.with_name(f".{workbook_path.name}.tmp.xlsx")
    workbook.save(temporary)
    os.replace(temporary, workbook_path)


def _csv_shape(path: Path) -> tuple[int, int, list[str]]:
    frame = pd.read_csv(path)
    return len(frame), len(frame.columns), [str(column) for column in frame.columns]


def _write_provenance(
    bundle_dir: Path,
    spec: FigureSpec,
    panel_paths: dict[str, Path],
    exporter_stdout: str,
    *,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> None:
    figure_path = MAIN_FIGURE_DIR / f"{spec.figure_id}.png"
    panel_records: dict[str, dict[str, object]] = {}
    for panel in spec.panels:
        output_csv = bundle_dir / f"{spec.figure_id}{panel}.csv"
        rows, columns, header = _csv_shape(output_csv)
        try:
            input_table = panel_paths[panel].resolve().relative_to(ROOT.resolve()).as_posix()
        except ValueError:
            input_table = "generated panel table; see source_files and note"
        panel_records[panel] = {
            "input_table": input_table,
            "input_sha256": _sha256(panel_paths[panel]),
            "output_csv": output_csv.name,
            "output_sha256": _sha256(output_csv),
            "rows": rows,
            "columns": columns,
            "header": header,
        }
    payload: dict[str, object] = {
        "schema_version": "1.0",
        "figure_file": _relative(figure_path),
        "figure_sha256": _sha256(figure_path),
        "bundle_figure_file": f"{spec.figure_id}.png",
        "bundle_figure_sha256": _sha256(bundle_dir / f"{spec.figure_id}.png"),
        "manuscript_figure": spec.manuscript_figure,
        "panel_order": list(spec.panels),
        "workbook": f"{spec.figure_id}_source_data.xlsx",
        "workbook_sha256": _sha256(bundle_dir / f"{spec.figure_id}_source_data.xlsx"),
        "worksheet_names": list(spec.panels),
        "source_files": [
            {"path": _relative(path), "sha256": _sha256(path)} for path in spec.source_paths
        ],
        "panels": panel_records,
        "note": spec.note,
        "exporter_stdout": exporter_stdout,
    }
    if spec.figure_id == "Figure_3":
        payload["figure3_rebuild"] = {
            "raw_roots": ["OOD/results/pure_ood", "OOD/results/hybrid_ood/k5"],
            "canonical_rows": 912,
            "archived_canonical_match": True,
            "rebuild_script": _relative(CANONICAL_REBUILD_SCRIPT),
            "rebuild_script_sha256": _sha256(CANONICAL_REBUILD_SCRIPT),
        }
    if spec.figure_id == "Figure_6":
        payload["hierarchical_bootstrap"] = {
            "iterations": bootstrap_iterations,
            "seed": bootstrap_seed,
            "outer_level": "task",
            "inner_level": "training-subset repeat",
            "common_task_count": 8,
        }
    path = bundle_dir / "provenance.json"
    temporary = path.with_name(".provenance.json.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _validate_bundle(bundle_dir: Path, spec: FigureSpec) -> None:
    workbook_path = bundle_dir / f"{spec.figure_id}_source_data.xlsx"
    workbook = load_workbook(workbook_path, data_only=False, read_only=True)
    if workbook.sheetnames != list(spec.panels):
        raise ValueError(f"Unexpected worksheets in {workbook_path}: {workbook.sheetnames}")
    for panel in spec.panels:
        csv_path = bundle_dir / f"{spec.figure_id}{panel}.csv"
        csv_rows, csv_columns, csv_header = _csv_shape(csv_path)
        sheet = workbook[panel]
        values = sheet.iter_rows(values_only=True)
        workbook_header = [str(value) for value in next(values)]
        workbook_rows = sum(1 for _ in values)
        if workbook_header != csv_header:
            raise ValueError(f"Header mismatch for {spec.figure_id} panel {panel}")
        if workbook_rows != csv_rows or sheet.max_column != csv_columns:
            raise ValueError(f"Shape mismatch for {spec.figure_id} panel {panel}")
    workbook.close()
    if _sha256(bundle_dir / f"{spec.figure_id}.png") != _sha256(
        MAIN_FIGURE_DIR / f"{spec.figure_id}.png"
    ):
        raise ValueError(f"Bundled PNG differs from finalized {spec.figure_id}.png")


def _specifications(
    *,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> tuple[FigureSpec, ...]:
    figure2_sources = (
        FRAMEWORK_SOURCE_DIR / "figure2_shift_error_corrected.png",
        FRAMEWORK_SOURCE_DIR / "source_data" / "environment_severity_raw.csv",
        FRAMEWORK_SOURCE_DIR / "source_data" / "partial_effects_raw.csv",
        FRAMEWORK_SOURCE_DIR / "source_data" / "variance_decomposition_raw.csv",
    )
    figure3_sources = (
        CANONICAL_REBUILD_SCRIPT,
        CANONICAL_ARCHIVE,
    )
    figure4_sources = (
        FRAMEWORK_SOURCE_DIR / "figure4_wax_attribution_corrected.png",
        FRAMEWORK_SOURCE_DIR / "source_data" / "ti_uts_attribution_matrix.csv",
        FRAMEWORK_SOURCE_DIR / "source_data" / "ti_uts_sample_target_beeswarm.csv",
        FRAMEWORK_SOURCE_DIR / "source_data" / "ti_uts_error_model_coefficients_raw.csv",
    )
    figure5_sources = (
        CALIBRATION_ROOT / "overview" / "calibration_main.png",
        CALIBRATION_ROOT / "data" / "method_tier_summary.csv",
        CALIBRATION_ROOT / "data" / "method_protocol_summary.csv",
    )
    figure6_sources = (
        TRAINING_SIZE_ROOT / "csv" / "selected_degradation_ratio_by_repeat.csv",
        TRAINING_SIZE_ROOT / "figures" / "data" / "gpt54_degradation_ratio_by_repeat.csv",
        TRAINING_SIZE_ROOT / "manifest.json",
    )
    return (
        FigureSpec(
            "Figure_2",
            "Figure 2",
            ("a", "b", "c"),
            _figure2_panels,
            figure2_sources,
            "Raw-scale shift severity, partial effects, and variance decomposition.",
        ),
        FigureSpec(
            "Figure_3",
            "Figure 3",
            ("a", "b", "c"),
            _figure3_panels,
            figure3_sources,
            "Rebuilt directly from OOD/results; the 912-row rebuild matches the archive.",
        ),
        FigureSpec(
            "Figure_4",
            "Figure 4",
            ("a", "b", "c", "d"),
            _figure4_panels,
            figure4_sources,
            "Ti-UTS feature shares, sample contributions, environment matrix, and effects.",
        ),
        FigureSpec(
            "Figure_5",
            "Figure 6",
            ("a", "b", "c"),
            _figure5_panels,
            figure5_sources,
            (
                "The directory filename Figure_5.png corresponds to manuscript Figure 6; "
                "the supplied calibration PNG has different rendering bytes but the plotted "
                "panel values are sourced from its verified data tables."
            ),
        ),
        FigureSpec(
            "Figure_6",
            "Figure 7",
            ("a", "b", "c", "d"),
            lambda staging: _figure6_panels(
                staging,
                bootstrap_iterations=bootstrap_iterations,
                bootstrap_seed=bootstrap_seed,
            ),
            figure6_sources,
            "The directory filename Figure_6.png corresponds to manuscript Figure 7.",
        ),
    )


def _ensure_sources_exist(specifications: Iterable[FigureSpec]) -> None:
    missing: list[Path] = [
        path
        for spec in specifications
        for path in (
            MAIN_FIGURE_DIR / f"{spec.figure_id}.png",
            *spec.source_paths,
        )
        if not path.exists()
    ]
    if missing:
        listing = "\n".join(f"- {_relative(path)}" for path in missing)
        raise FileNotFoundError(f"Required figure-source inputs are missing:\n{listing}")


def _write_readme(output_root: Path, specs: Sequence[FigureSpec]) -> None:
    lines = [
        "# Main-figure source data",
        "",
        "Figure 1 is excluded at the author's request. Each workbook contains only visible",
        "panel data, separated into lowercase `a`, `b`, `c`, and (where applicable) `d`",
        "worksheets. CSV files are retained as canonical machine-readable panel tables.",
        "",
        "| Main-directory file | Manuscript numbering | Workbook |",
        "|---|---|---|",
    ]
    for spec in specs:
        lines.append(
            f"| `{spec.figure_id}.png` | {spec.manuscript_figure} | "
            f"`{spec.figure_id}/{spec.figure_id}_source_data.xlsx` |"
        )
    lines.extend(
        [
            "",
            "Note: `Figure_5.png` and `Figure_6.png` correspond to manuscript Figures 6 and 7.",
            "The manuscript Figure 5 design-window image is not present in the current main",
            "figure directory and is therefore not included here.",
            "",
            "Every figure bundle includes `provenance.json` with hashes, row/column counts,",
            "source paths, panel order, and reconstruction details.",
        ]
    )
    (output_root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def export_source_data(
    output_root: Path,
    *,
    bootstrap_iterations: int,
    bootstrap_seed: int,
) -> None:
    if output_root.exists():
        raise FileExistsError(
            f"Destination already exists: {output_root}. Choose a new --output-root."
        )
    if bootstrap_iterations < 1000:
        raise ValueError("bootstrap_iterations must be at least 1000")

    specs = _specifications(
        bootstrap_iterations=bootstrap_iterations,
        bootstrap_seed=bootstrap_seed,
    )
    _ensure_sources_exist(specs)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staged_root = Path(
        tempfile.mkdtemp(prefix=".main-figure-source-data-", dir=output_root.parent)
    )
    try:
        with tempfile.TemporaryDirectory(prefix="wax-panel-inputs-") as temporary_directory:
            staging_inputs = Path(temporary_directory)
            for spec in specs:
                figure_input_dir = staging_inputs / spec.figure_id
                figure_input_dir.mkdir(parents=True, exist_ok=True)
                panel_paths = spec.build_panels(figure_input_dir)
                if tuple(panel_paths) != spec.panels:
                    raise ValueError(
                        f"Panel order mismatch for {spec.figure_id}: {tuple(panel_paths)}"
                    )
                bundle_dir = staged_root / spec.figure_id
                exporter_stdout = _run_exporter(
                    figure_id=spec.figure_id,
                    figure=MAIN_FIGURE_DIR / f"{spec.figure_id}.png",
                    panel_paths=panel_paths,
                    output_dir=bundle_dir,
                )
                _rename_workbook_sheets(
                    bundle_dir / f"{spec.figure_id}_source_data.xlsx",
                    spec.figure_id,
                    spec.panels,
                )
                _validate_bundle(bundle_dir, spec)
                _write_provenance(
                    bundle_dir,
                    spec,
                    panel_paths,
                    exporter_stdout,
                    bootstrap_iterations=bootstrap_iterations,
                    bootstrap_seed=bootstrap_seed,
                )
        _write_readme(staged_root, specs)
        os.replace(staged_root, output_root)
    except Exception:
        shutil.rmtree(staged_root, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="New destination root; it must not already exist.",
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20_260_707)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = (ROOT / output_root).resolve()
    export_source_data(
        output_root,
        bootstrap_iterations=args.bootstrap_iterations,
        bootstrap_seed=args.bootstrap_seed,
    )
    print(f"Exported main-figure source data to {_relative(output_root)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Build overview-only severity task sets and matching YX/YZ long/wide Excel data."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from severity_map.config import HIGH_SEVERITY_REGION, METHOD_ORDER  # noqa: E402
from severity_map.plotting import plot_overview  # noqa: E402
from severity_map.task_sets import (  # noqa: E402
    CORE_METHODS,
    TASK_SET_ORDER,
    build_named_task_sets,
    ordered_method_summary,
    workbook_payload,
)

CATEGORIES: tuple[str, ...] = (
    "raw_wy_wx",
    "yx_severity_map",
    "raw_wy_wz",
    "yz_severity_map",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=PROJECT_ROOT / "output" / "yx_severity_map" / "csv" / "severity_summary.csv",
    )
    parser.add_argument(
        "--al2-summary",
        type=Path,
        default=PROJECT_ROOT / "output" / "_al2_severity_work" / "csv" / "severity_summary.csv",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "output" / "yz_severity_map_task_sets",
    )
    parser.add_argument("--task-sets", nargs="+", choices=TASK_SET_ORDER, default=TASK_SET_ORDER)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--scale",
        choices=("log", "linear"),
        default="log",
        help="coordinate scale for exported figures; linear outputs use a _linear suffix",
    )
    parser.add_argument("--node", type=Path)
    parser.add_argument("--artifact-node-modules", type=Path)
    parser.add_argument("--no-workbooks", action="store_true")
    return parser


def _clean_obsolete_layout(task_set_root: Path) -> None:
    """Remove superseded by-task and nested method-subset directories."""

    nested_methods = task_set_root / "3_methods"
    if nested_methods.is_dir():
        shutil.rmtree(nested_methods)
    for category in CATEGORIES:
        by_task = task_set_root / category / "by_task"
        if by_task.is_dir():
            shutil.rmtree(by_task)
    for inspect_file in task_set_root.glob("*.inspect.ndjson"):
        inspect_file.unlink()


def _plot_profile(
    summary: pd.DataFrame,
    output_root: Path,
    *,
    compact: bool,
    dpi: int,
    scale: str = "log",
) -> None:
    methods = CORE_METHODS if compact else METHOD_ORDER
    work = ordered_method_summary(summary, methods)
    suffix = "_3_methods" if compact else ""
    if scale == "linear":
        suffix += "_linear"
    scope = "Core OOD" if compact else "Pure OOD"
    specs = (
        (
            "raw_wy_wx",
            f"{scope}: raw Wy-Wx across tasks",
            "Wy",
            "Wx",
            r"$W_y$",
            r"$W_x$",
            f"wy_wx_all_tasks{suffix}",
            None,
        ),
        (
            "yx_severity_map",
            f"{scope}: Y-X severity across tasks",
            "Ry",
            "Rx",
            r"$R_y = W_y/W_y^{\mathrm{RandCV}}$",
            r"$R_x = W_x/W_x^{\mathrm{RandCV}}$",
            f"yx_severity_map_all_tasks{suffix}",
            HIGH_SEVERITY_REGION,
        ),
        (
            "raw_wy_wz",
            f"{scope}: raw Wy-Wz across tasks",
            "Wy",
            "Wz",
            r"$W_y$",
            r"$W_z$",
            f"wy_wz_all_tasks{suffix}",
            None,
        ),
        (
            "yz_severity_map",
            f"{scope}: Y-Z severity across tasks",
            "Ry",
            "Rz",
            r"$R_y = W_y/W_y^{\mathrm{RandCV}}$",
            r"$R_z = W_z/W_z^{\mathrm{RandCV}}$",
            f"yz_severity_map_all_tasks{suffix}",
            HIGH_SEVERITY_REGION,
        ),
    )
    for category, title, x_column, y_column, x_label, y_label, stem, highlight in specs:
        plot_overview(
            work,
            output_root / category,
            title=title,
            formats=("png",),
            dpi=dpi,
            highlight_region=highlight,
            stem=stem,
            x_column=x_column,
            y_column=y_column,
            x_label=x_label,
            y_label=y_label,
            log_scale=scale == "log",
        )


def _runtime_path(
    explicit: Path | None,
    env_name: str,
    default: Path,
    cli_option: str,
) -> Path:
    if explicit is not None:
        candidate = explicit
    elif os.environ.get(env_name):
        candidate = Path(os.environ[env_name])
    else:
        candidate = default
    if not candidate.exists():
        raise FileNotFoundError(
            f"required spreadsheet runtime path does not exist: {candidate}; "
            f"pass {cli_option} or set {env_name}"
        )
    return candidate.resolve()


def _write_workbooks(
    summary: pd.DataFrame,
    output_root: Path,
    *,
    node: Path | None,
    node_modules: Path | None,
) -> None:
    runtime_root = Path.home() / ".cache" / "codex-runtimes" / "codex-primary-runtime" / "dependencies"
    default_node = runtime_root / "node" / "bin" / ("node.exe" if os.name == "nt" else "node")
    node_executable = _runtime_path(node, "CODEX_NODE", default_node, "--node")
    modules = _runtime_path(
        node_modules,
        "ARTIFACT_TOOL_NODE_MODULES",
        runtime_root / "node" / "node_modules",
        "--artifact-node-modules",
    )
    exporter = PROJECT_ROOT / "scripts" / "severity_map" / "export_severity_workbooks.mjs"
    with tempfile.TemporaryDirectory(prefix="wax-severity-xlsx-") as temp_dir:
        temp_root = Path(temp_dir)
        payload_path = temp_root / "payload.json"
        payload_path.write_text(
            json.dumps(workbook_payload(summary), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["ARTIFACT_TOOL_NODE_MODULES"] = str(modules)
        subprocess.run(
            [str(node_executable), str(exporter), str(payload_path), str(output_root)],
            check=True,
            cwd=PROJECT_ROOT,
            env=env,
        )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    main_summary = pd.read_csv(args.summary)
    al2_summary = pd.read_csv(args.al2_summary)
    task_sets = build_named_task_sets(main_summary, al2_summary)

    for name in args.task_sets:
        summary = task_sets[name]
        task_set_root = args.output_root / name
        task_set_root.mkdir(parents=True, exist_ok=True)
        _clean_obsolete_layout(task_set_root)
        _plot_profile(summary, task_set_root, compact=False, dpi=args.dpi, scale=args.scale)
        _plot_profile(summary, task_set_root, compact=True, dpi=args.dpi, scale=args.scale)
        if not args.no_workbooks:
            _write_workbooks(
                summary,
                task_set_root,
                node=args.node,
                node_modules=args.artifact_node_modules,
            )
        print(task_set_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

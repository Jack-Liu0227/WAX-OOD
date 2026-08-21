"""Generate a representation-aligned Y-X severity-map overview.

The published 10-task Y-X summary contains OFM rows for the two Matbench VRH
tasks.  This workflow replaces all seven protocol rows for those two tasks with
the independently computed composition-fraction rows, while preserving the
other eight task rows and their existing sample/split provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from severity_map.config import METHOD_ORDER  # noqa: E402
from severity_map.plotting import plot_overview  # noqa: E402
from severity_map.task_sets import CORE_METHODS, ordered_method_summary  # noqa: E402


VRH_TASKS: tuple[str, ...] = ("Matbench log-GVRH", "Matbench log-KVRH")
EXPECTED_TASK_COUNT = 10
REQUIRED_COLUMNS = (
    "task_id",
    "method_short",
    "Wy",
    "Wx",
    "Ry",
    "Rx",
)
FORBIDDEN_FIGURE_SUFFIXES = {".pdf", ".svg", ".tif", ".tiff", ".eps"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_columns(frame: pd.DataFrame, name: str) -> None:
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")


def _validate_profile(frame: pd.DataFrame, name: str, tasks: set[str]) -> None:
    _require_columns(frame, name)
    observed_tasks = set(frame["task_id"].astype(str))
    if observed_tasks != tasks:
        raise ValueError(
            f"{name} task IDs differ from the expected set: "
            f"missing={sorted(tasks - observed_tasks)}, extra={sorted(observed_tasks - tasks)}"
        )
    methods = set(frame["method_short"].astype(str))
    expected_methods = set(METHOD_ORDER)
    if methods != expected_methods:
        raise ValueError(
            f"{name} must contain exactly {list(METHOD_ORDER)}; observed {sorted(methods)}"
        )
    if frame.duplicated(["task_id", "method_short"]).any():
        raise ValueError(f"{name} contains duplicate task/method rows")
    numeric = frame.loc[:, ["Wy", "Wx", "Ry", "Rx"]].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any() or numeric.le(0).any().any():
        raise ValueError(f"{name} contains non-finite or non-positive severity values")


def merge_aligned_severity_summaries(
    baseline: pd.DataFrame,
    composition: pd.DataFrame,
) -> pd.DataFrame:
    """Replace the two VRH task profiles with composition-only severity rows."""

    baseline_work = baseline.copy()
    composition_work = composition.copy()
    baseline_tasks = set(baseline_work["task_id"].astype(str))
    if len(baseline_tasks) != EXPECTED_TASK_COUNT:
        raise ValueError(
            f"baseline summary must contain {EXPECTED_TASK_COUNT} tasks, found {len(baseline_tasks)}"
        )
    if not set(VRH_TASKS).issubset(baseline_tasks):
        raise ValueError("baseline summary does not contain both Matbench VRH tasks")
    _validate_profile(baseline_work, "baseline summary", baseline_tasks)
    _validate_profile(composition_work, "composition summary", set(VRH_TASKS))

    composition_ids = set(composition_work["task_id"].astype(str))
    if "representation_id" not in composition_work.columns:
        raise ValueError("composition summary must record representation_id")
    if set(composition_work["representation_id"].astype(str)) != {"composition_fraction_v1"}:
        raise ValueError("composition summary contains an unexpected representation_id")

    retained = baseline_work[~baseline_work["task_id"].astype(str).isin(composition_ids)].copy()
    merged = pd.concat([retained, composition_work], ignore_index=True, sort=False)
    if merged.duplicated(["task_id", "method_short"]).any():
        raise ValueError("aligned summary contains duplicate task/method rows")
    if set(merged["task_id"].astype(str)) != baseline_tasks:
        raise ValueError("aligned summary changed the baseline task set")
    return ordered_method_summary(merged, METHOD_ORDER)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _file_record(path: Path, root: Path) -> dict[str, object]:
    return {
        "path": path.relative_to(root).as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def generate_aligned_yx_map(
    *,
    baseline_summary_path: Path,
    composition_summary_path: Path,
    output_dir: Path,
    dpi: int = 600,
) -> dict[str, object]:
    """Merge source summaries, render PNG-only overview maps, and write a manifest."""

    if dpi != 600:
        raise ValueError("publication severity-map figures must use exactly 600 dpi")
    baseline_summary_path = baseline_summary_path.resolve()
    composition_summary_path = composition_summary_path.resolve()
    if not baseline_summary_path.exists():
        raise FileNotFoundError(baseline_summary_path)
    if not composition_summary_path.exists():
        raise FileNotFoundError(composition_summary_path)

    aligned = merge_aligned_severity_summaries(
        pd.read_csv(baseline_summary_path),
        pd.read_csv(composition_summary_path),
    )
    output_dir = output_dir.resolve()
    csv_dir = output_dir / "csv"
    overview_dir = output_dir / "overview"
    csv_dir.mkdir(parents=True, exist_ok=True)
    overview_dir.mkdir(parents=True, exist_ok=True)

    summary_path = csv_dir / "severity_summary.csv"
    aligned.to_csv(summary_path, index=False)

    figure_paths: list[Path] = []
    for compact, methods in ((False, METHOD_ORDER), (True, CORE_METHODS)):
        work = ordered_method_summary(aligned, methods)
        suffix = "_3_methods" if compact else ""
        figure_paths.extend(
            plot_overview(
                work,
                output_dir,
                title=(
                    "Representation-aligned 10-task Y-X severity across tasks"
                    if not compact
                    else "Representation-aligned 10-task core Y-X severity"
                ),
                formats=("png",),
                dpi=dpi,
                stem=f"yx_severity_map_all_tasks{suffix}",
                log_scale=True,
            )
        )
        figure_paths.extend(
            plot_overview(
                work,
                output_dir,
                title=(
                    "Representation-aligned 10-task Y-X severity across tasks (linear)"
                    if not compact
                    else "Representation-aligned 10-task core Y-X severity (linear)"
                ),
                formats=("png",),
                dpi=dpi,
                stem=f"yx_severity_map_all_tasks{suffix}_linear",
                log_scale=False,
            )
        )

    for path in output_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in FORBIDDEN_FIGURE_SUFFIXES:
            raise ValueError(f"forbidden figure format found: {path}")

    provenance = pd.DataFrame(
        [
            {
                "source_role": "baseline_8_tasks_plus_original_vrh",
                "path": str(baseline_summary_path),
                "sha256": _sha256(baseline_summary_path),
                "replacement_tasks": ",".join(VRH_TASKS),
                "representation_note": "retained for non-VRH tasks; VRH rows replaced",
            },
            {
                "source_role": "composition_vrh_replacement",
                "path": str(composition_summary_path),
                "sha256": _sha256(composition_summary_path),
                "replacement_tasks": ",".join(VRH_TASKS),
                "representation_note": "composition_fraction_v1 for both VRH tasks",
            },
        ]
    )
    provenance_path = output_dir / "source_provenance.csv"
    provenance.to_csv(provenance_path, index=False)
    run_config_path = output_dir / "run_config.json"
    _write_json(
        run_config_path,
        {
            "schema_version": 1,
            "analysis": "representation_aligned_yx_severity_map_10_tasks",
            "project_root": str(PROJECT_ROOT),
            "baseline_summary": str(baseline_summary_path),
            "composition_summary": str(composition_summary_path),
            "output_dir": str(output_dir),
            "task_count": int(aligned["task_id"].nunique()),
            "method_order": list(METHOD_ORDER),
            "replacement_tasks": list(VRH_TASKS),
            "dpi": dpi,
            "scale_outputs": ["log", "linear"],
            "scientific_contract": (
                "KVRH/GVRH Y-X severity rows use composition_fraction_v1; "
                "other eight task rows retain their original representation"
            ),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
        },
    )

    files = [_file_record(path, output_dir) for path in [summary_path, provenance_path, run_config_path, *figure_paths]]
    manifest_path = output_dir / "manifest.json"
    manifest_payload = {
        "schema_version": 1,
        "analysis": "representation_aligned_yx_severity_map_10_tasks",
        "task_count": int(aligned["task_id"].nunique()),
        "method_count": int(aligned["method_short"].nunique()),
        "figure_count": len(figure_paths),
        "files": files,
        "external_sources": [
            {
                "role": "baseline_summary",
                "path": str(baseline_summary_path),
                "size_bytes": baseline_summary_path.stat().st_size,
                "sha256": _sha256(baseline_summary_path),
            },
            {
                "role": "composition_summary",
                "path": str(composition_summary_path),
                "size_bytes": composition_summary_path.stat().st_size,
                "sha256": _sha256(composition_summary_path),
            },
        ],
    }
    _write_json(manifest_path, manifest_payload)
    return {
        "output_dir": str(output_dir),
        "task_count": int(aligned["task_id"].nunique()),
        "method_count": int(aligned["method_short"].nunique()),
        "figures": [str(path) for path in figure_paths],
        "manifest": str(manifest_path),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline-summary",
        type=Path,
        default=PROJECT_ROOT / "output" / "yx_severity_map" / "csv" / "severity_summary.csv",
    )
    parser.add_argument(
        "--composition-summary",
        type=Path,
        default=(
            PROJECT_ROOT
            / "output"
            / "elastic_modulus_rx_analysis"
            / "composition_fraction"
            / "csv"
            / "severity_summary.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_ROOT
            / "output"
            / "yz_severity_map_task_sets"
            / "10_tasks"
            / "yx_severity_map_composition_aligned"
        ),
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = generate_aligned_yx_map(
        baseline_summary_path=args.baseline_summary,
        composition_summary_path=args.composition_summary,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

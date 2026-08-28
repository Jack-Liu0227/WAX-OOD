"""Replay compact WaX causal-discovery task artifacts without refitting models."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from wax_causal_discovery.config import load_config
from wax_causal_discovery.replay import REPLAY_FILENAME, ReplayValidationError, replay_task


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model-root",
        type=Path,
        help="Replay root (default: <project>/models/wax_causal_discovery)",
    )
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        help="Replay only this task_id; repeat for multiple tasks",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify every materialized CSV against its stored SHA-256 hash",
    )
    return parser


def _resolve_from_project(value: Path | None, project_root: Path, default: Path) -> Path:
    if value is None:
        return default.resolve()
    return value.resolve() if value.is_absolute() else (project_root / value).resolve()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = load_config(args.config)
    configured_tasks = {
        task.task_id: dataset.dataset_id
        for dataset in config.datasets
        for task in dataset.tasks
    }
    requested = set(configured_tasks) if args.tasks is None else set(args.tasks)
    unknown = sorted(requested - set(configured_tasks))
    if unknown:
        parser.error("unknown task_id: " + ", ".join(unknown))
    selected_tasks = [task_id for task_id in configured_tasks if task_id in requested]
    model_root = _resolve_from_project(
        args.model_root,
        config.project_root,
        config.model_root or config.project_root / "models" / "wax_causal_discovery",
    )
    output_root = args.output.resolve()
    try:
        for task_id in selected_tasks:
            replay_task(
                model_root / task_id / REPLAY_FILENAME,
                config=config,
                output_dir=(
                    output_root / configured_tasks[task_id] / "source_data" / task_id
                ),
                check=args.check,
                expected_dataset_id=configured_tasks[task_id],
                expected_task_id=task_id,
            )
    except (OSError, ReplayValidationError) as exc:
        print(f"replay failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "analysis_name": config.analysis_name,
                "checked": bool(args.check),
                "output_dir": str(output_root),
                "tasks": selected_tasks,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

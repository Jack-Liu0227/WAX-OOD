"""Publish advisor-ready bilingual core-results reports from retained task artifacts."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from wax_causal_discovery.artifacts import (
    CORE_TABLE_NAMES,
    MANIFEST_SCHEMA_VERSION,
    write_manifest,
    write_resolved_config,
    write_root_readme,
)
from wax_causal_discovery.config import ANALYSIS_NAME, AnalysisConfig, load_config
from wax_causal_discovery.data import sha256_file
from wax_causal_discovery.plotting import (
    plot_all_tasks,
    plot_benchmark,
    plot_fingerprint,
    plot_regions,
    plot_response_panorama,
)
from wax_causal_discovery.reporting import derive_report_tables, publish_reports
from wax_causal_discovery.replay import (
    REPLAY_FILENAME,
    load_replay_bundle,
    scientific_config_sha256,
)


class PublicationValidationError(ValueError):
    """Raised when retained artifacts cannot prove their publication provenance."""


def _read_manifest(config: AnalysisConfig) -> dict[str, Any]:
    path = config.output_root / "manifest.json"
    if not path.is_file():
        raise PublicationValidationError(f"publication manifest is missing: {path}")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PublicationValidationError(f"publication manifest is invalid: {path}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise PublicationValidationError(
            f"publication manifest must use schema version {MANIFEST_SCHEMA_VERSION}"
        )
    if manifest.get("analysis_name") != ANALYSIS_NAME:
        raise PublicationValidationError("publication manifest analysis identity mismatch")
    return manifest


def _manifest_file_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = manifest.get("files")
    if not isinstance(records, list):
        raise PublicationValidationError("publication manifest has no file inventory")
    index: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise PublicationValidationError("publication manifest contains an invalid file record")
        relative = str(record["path"])
        if relative in index:
            raise PublicationValidationError(f"duplicate manifest file record: {relative}")
        index[relative] = record
    return index


def validate_publish_provenance(config: AnalysisConfig) -> dict[str, Any]:
    """Validate the existing core, task bundles, config, and same-input hashes."""
    manifest = _read_manifest(config)
    index = _manifest_file_index(manifest)
    resolved_path = config.output_root / "resolved_config.yaml"
    if not resolved_path.is_file():
        raise PublicationValidationError(f"resolved configuration is missing: {resolved_path}")
    resolved_record = manifest.get("config")
    if not isinstance(resolved_record, dict) or resolved_record.get("sha256") != sha256_file(
        resolved_path
    ):
        raise PublicationValidationError("resolved configuration hash does not match the manifest")
    resolved_config = load_config(resolved_path)
    if scientific_config_sha256(resolved_config) != scientific_config_sha256(config):
        raise PublicationValidationError(
            "resolved configuration does not match the requested scientific configuration"
        )
    statistics_path = config.output_root / "statistics.json"
    statistics_record = index.get("statistics.json")
    if not statistics_path.is_file() or statistics_record is None:
        raise PublicationValidationError("manifested publication statistics are missing")
    if statistics_record.get("sha256") != sha256_file(statistics_path):
        raise PublicationValidationError("publication statistics hash does not match the manifest")
    try:
        statistics = json.loads(statistics_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise PublicationValidationError("publication statistics are invalid") from exc
    if statistics != manifest.get("statistics"):
        raise PublicationValidationError(
            "publication statistics content does not match the manifest"
        )

    model_root = config.model_root or config.project_root / "models" / ANALYSIS_NAME
    replay_manifest = manifest.get("replay_bundles")
    if not isinstance(replay_manifest, list):
        raise PublicationValidationError("publication manifest has no replay inventory")
    replay_index = {
        (str(record.get("dataset_id")), str(record.get("task_id"))): record
        for record in replay_manifest
        if isinstance(record, dict)
    }
    expected_task_count = sum(len(dataset.tasks) for dataset in config.datasets)
    if len(replay_index) != expected_task_count or len(replay_manifest) != expected_task_count:
        raise PublicationValidationError(
            "publication manifest must contain exactly one replay record per configured task"
        )

    for dataset in config.datasets:
        for task in dataset.tasks:
            replay_path = model_root / task.task_id / REPLAY_FILENAME
            if not replay_path.is_file():
                raise PublicationValidationError(f"task replay bundle is missing: {replay_path}")
            replay_record = replay_index.get((dataset.dataset_id, task.task_id))
            if replay_record is None or replay_record.get("sha256") != sha256_file(replay_path):
                raise PublicationValidationError(
                    f"task replay hash does not match the manifest: {task.task_id}"
                )
            bundle = load_replay_bundle(replay_path, config=config)
            identity = bundle["identity"]
            if (
                identity.get("dataset_id") != dataset.dataset_id
                or identity.get("task_id") != task.task_id
            ):
                raise PublicationValidationError(
                    f"task replay identity mismatch: {dataset.dataset_id}/{task.task_id}"
                )
            task_root = config.output_root / dataset.dataset_id / "source_data" / task.task_id
            for filename in CORE_TABLE_NAMES:
                core_path = task_root / filename
                relative = core_path.relative_to(config.output_root).as_posix()
                file_record = index.get(relative)
                if not core_path.is_file() or file_record is None:
                    raise PublicationValidationError(
                        f"manifested core table is missing: {relative}"
                    )
                actual_hash = sha256_file(core_path)
                if file_record.get("sha256") != actual_hash:
                    raise PublicationValidationError(
                        f"core table hash does not match the manifest: {relative}"
                    )
                stored = bundle["tables"][filename]
                if stored.get("sha256") != actual_hash:
                    raise PublicationValidationError(
                        f"core table differs from the task replay bundle: {relative}"
                    )
    return manifest


def render_core_figures(config: AnalysisConfig) -> tuple[Path, ...]:
    """Rebuild the retained PNGs deterministically from the four core task tables."""
    generated: list[Path] = []
    staged_pairs: list[tuple[Path, Path]] = []
    evidence_frames: list[pd.DataFrame] = []
    config.output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{config.output_root.name}.figures.",
        dir=config.output_root.parent,
    ) as temporary_name:
        staging_root = Path(temporary_name)
        for dataset in config.datasets:
            for task in dataset.tasks:
                task_root = config.output_root / dataset.dataset_id / "source_data" / task.task_id
                tables = derive_report_tables(
                    task_root,
                    task.task_id,
                    minimum_source_stability=config.estimator.minimum_direction_stability,
                    objective=task.objective,
                )
                relative_root = Path(dataset.dataset_id) / "figures" / task.task_id
                stage_figure_root = staging_root / relative_root
                final_figure_root = config.output_root / relative_root
                names = {
                    "fingerprint": f"figure_{task.task_id}_wax_fingerprint.png",
                    "panorama": f"figure_{task.task_id}_response_segment_panorama.png",
                    "regions": f"figure_{task.task_id}_local_design_regions.png",
                    "benchmark": f"figure_{task.task_id}_candidate_benchmark.png",
                }
                staged = {key: stage_figure_root / name for key, name in names.items()}
                final = {key: final_figure_root / name for key, name in names.items()}
                non_presence = tables.response_curve.loc[
                    ~tables.response_curve["feature_name"].astype(str).str.endswith("__presence")
                ]
                feature_order = non_presence["feature_name"].drop_duplicates().astype(str).tolist()
                treatment_types = (
                    tables.response_summary.drop_duplicates("feature_name")
                    .set_index("feature_name")["treatment_type"]
                    .astype(str)
                    .to_dict()
                )
                plot_fingerprint(
                    tables.wax_summary,
                    staged["fingerprint"],
                    task.task_id,
                    config.dpi,
                )
                plot_response_panorama(
                    tables.response_curve,
                    tables.local_design_regions,
                    staged["panorama"],
                    task.task_id,
                    config.dpi,
                    feature_order=feature_order,
                )
                plot_regions(
                    tables.local_design_regions,
                    staged["regions"],
                    task.task_id,
                    config.dpi,
                    feature_order=feature_order,
                    treatment_types=treatment_types,
                )
                plot_benchmark(
                    tables.candidate_benchmark,
                    staged["benchmark"],
                    task.task_id,
                    config.dpi,
                )
                for key in ("benchmark", "panorama", "regions", "fingerprint"):
                    staged_pairs.append((staged[key], final[key]))
                    generated.append(final[key])
                evidence_frames.append(tables.evidence_summary)
        evidence = (
            pd.concat(evidence_frames, ignore_index=True)
            if evidence_frames
            else pd.DataFrame(columns=["evidence_grade"])
        )
        staged_all_tasks = (
            staging_root / "figures" / "all_tasks" / "figure_all_tasks_evidence_summary.png"
        )
        final_all_tasks = (
            config.output_root / "figures" / "all_tasks" / "figure_all_tasks_evidence_summary.png"
        )
        plot_all_tasks(evidence, staged_all_tasks, config.dpi)
        staged_pairs.append((staged_all_tasks, final_all_tasks))
        generated.append(final_all_tasks)
        for staged, final in staged_pairs:
            final.parent.mkdir(parents=True, exist_ok=True)
            os.replace(staged, final)
    return tuple(generated)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--prune-managed",
        action="store_true",
        help="remove stale files matching this publisher's report-only allowlist",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    manifest = validate_publish_provenance(config)
    figure_paths = render_core_figures(config)
    result = publish_reports(config, prune_managed=args.prune_managed)
    statistics = manifest.get("statistics")
    if not isinstance(statistics, dict):
        raise PublicationValidationError("publication statistics are missing or invalid")
    write_resolved_config(config, config.output_root / "resolved_config.yaml")
    write_root_readme(config.output_root)
    model_root = config.model_root or config.project_root / "models" / ANALYSIS_NAME
    replay_paths = tuple(
        model_root / task.task_id / REPLAY_FILENAME
        for dataset in config.datasets
        for task in dataset.tasks
    )
    write_manifest(
        config.output_root,
        config,
        statistics,
        replay_paths=replay_paths,
    )
    print(
        json.dumps(
            {
                "analysis_name": "wax_causal_discovery",
                "tasks": list(result.tasks),
                "figures": [str(path) for path in figure_paths],
                "generated": [str(path) for path in result.generated],
                "pruned": [str(path) for path in result.pruned],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

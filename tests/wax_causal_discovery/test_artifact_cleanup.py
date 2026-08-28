from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from wax_causal_discovery.artifacts import (
    expected_output_paths,
    prune_managed_output,
    write_manifest,
)
from wax_causal_discovery.config import (
    AnalysisConfig,
    DatasetSpec,
    DiscoverySpec,
    EstimatorSpec,
    TaskSpec,
)


def _config(tmp_path: Path) -> AnalysisConfig:
    return AnalysisConfig(
        project_root=tmp_path,
        discovery=DiscoverySpec(wax_output_root=tmp_path / "upstream"),
        estimator=EstimatorSpec(bootstrap_replicates=100),
        datasets=(
            DatasetSpec(
                dataset_id="ceramic",
                path=tmp_path / "ceramic.csv",
                sample_id_column="sample_key",
                tasks=(TaskSpec("ceramic_strength", "strength"),),
            ),
        ),
        output_root=tmp_path / "output" / "wax_causal_discovery",
    )


def test_cleanup_archives_old_long_report_and_prunes_only_managed_extras(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    root = config.output_root
    expected = expected_output_paths(config)
    for path in expected:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"retained")
    (root / "manifest.json").write_text(
        json.dumps({"analysis_name": "wax_causal_discovery"}),
        encoding="utf-8",
    )
    obsolete_csv = root / "ceramic" / "candidate_benchmark.csv"
    obsolete_csv.write_text("status\n", encoding="utf-8")
    obsolete_png = (
        root
        / "ceramic"
        / "figures"
        / "ceramic_strength"
        / "figure_ceramic_strength_causal_dose_response.png"
    )
    obsolete_png.write_bytes(b"png")
    long_report = root / "ceramic" / "ceramic_strength_figure_analysis_zh.md"
    long_report.write_text("legacy", encoding="utf-8")
    unknown = root / "ceramic" / "lab_notes.txt"
    unknown.write_text("preserve", encoding="utf-8")
    unknown_csv = root / "ceramic" / "audit_notes.csv"
    unknown_csv.write_text("note\nkeep\n", encoding="utf-8")
    unknown_png = root / "ceramic" / "custom_microscopy.png"
    unknown_png.write_bytes(b"user image")
    unknown_report = root / "ceramic" / "retired_task_core_results_report_en.md"
    unknown_report.write_text("user-authored report", encoding="utf-8")
    archive = tmp_path / "output" / "_archive_cleanup_20990101" / "wax_v1"

    result = prune_managed_output(config, archive_root=archive)

    assert not obsolete_csv.exists()
    assert not obsolete_png.exists()
    assert not long_report.exists()
    assert (archive / "ceramic" / long_report.name).read_text(encoding="utf-8") == "legacy"
    assert unknown.read_text(encoding="utf-8") == "preserve"
    assert unknown_csv.is_file()
    assert unknown_png.is_file()
    assert unknown_report.is_file()
    assert set(expected).issubset(set(path for path in root.rglob("*") if path.is_file()))
    manifest = json.loads((archive / "cleanup_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    assert manifest["status"] == "completed"
    assert manifest["archived_count"] == 1
    assert manifest["deleted_count"] == 2
    inventory = pd.read_csv(archive / "cleanup_inventory.csv")
    assert set(inventory["action"]) == {"archive", "delete"}
    assert set(result.preserved_unknown) == {
        unknown,
        unknown_csv,
        unknown_png,
        unknown_report,
    }


def test_cleanup_refuses_to_overwrite_an_existing_audit_archive(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.output_root.mkdir(parents=True)
    (config.output_root / "manifest.json").write_text(
        json.dumps({"analysis_name": "wax_causal_discovery"}),
        encoding="utf-8",
    )
    obsolete = config.output_root / "ceramic" / "candidate_benchmark.csv"
    obsolete.parent.mkdir(parents=True)
    obsolete.write_text("status\n", encoding="utf-8")
    archive = tmp_path / "output" / "_archive_cleanup_existing" / "wax_v1"
    archive.mkdir(parents=True)
    (archive / "cleanup_manifest.json").write_text("historical", encoding="utf-8")

    with pytest.raises(FileExistsError, match="immutable archive root"):
        prune_managed_output(config, archive_root=archive)

    assert obsolete.is_file()
    assert (archive / "cleanup_manifest.json").read_text(encoding="utf-8") == "historical"


def test_cleanup_requires_the_expected_analysis_identity(tmp_path: Path) -> None:
    config = _config(tmp_path)
    config.output_root.mkdir(parents=True)
    (config.output_root / "manifest.json").write_text(
        json.dumps({"analysis_name": "another_workflow"}),
        encoding="utf-8",
    )
    archive = tmp_path / "output" / "_archive_cleanup_wrong_identity" / "wax_v1"

    with pytest.raises(ValueError, match="does not identify"):
        prune_managed_output(config, archive_root=archive)

    assert not archive.exists()


def test_manifest_fails_closed_when_a_configured_replay_is_missing(tmp_path: Path) -> None:
    config = _config(tmp_path)
    replay_path = (
        tmp_path
        / "models"
        / "wax_causal_discovery"
        / "ceramic_strength"
        / "replay_v1.joblib"
    )

    with pytest.raises(FileNotFoundError, match="configured replay bundles are missing"):
        write_manifest(
            config.output_root,
            config,
            {"tasks": {"ceramic_strength": {}}},
            replay_paths=(replay_path,),
        )

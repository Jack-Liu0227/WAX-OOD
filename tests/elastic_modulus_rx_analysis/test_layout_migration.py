from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from scripts.elastic_modulus_rx_analysis import migration
from scripts.elastic_modulus_rx_analysis import workflow as rx_workflow
from scripts.elastic_modulus_rx_analysis.config import load_config
from scripts.elastic_modulus_rx_analysis.migration import (
    commit_legacy_archive,
    materialize_relocated_tree,
    publish_composition_split_stage,
    tree_inventory,
    validate_relocated_json_paths,
)
from scripts.elastic_modulus_rx_analysis.workflow import _promote_force_rebuild
from severity_map.artifacts import sha256_file


def _legacy_split_tree(project: Path) -> tuple[Path, Path, Path]:
    source = project / "output" / "legacy" / "splits"
    published = project / "output" / "ood_splits"
    staging = project / "output" / ".composition_stage"
    split = source / "TaskA" / "dataset" / "target" / "composition_fraction_v1" / "target_extrapolation"
    data = split / "split_data"
    data.mkdir(parents=True)
    (data / "train.csv").write_text("ID,x\na,1\n", encoding="utf-8")
    (data / "test.csv").write_text("ID,x\nb,2\n", encoding="utf-8")
    raw = project / "datasets" / "unrelated.csv"
    raw.parent.mkdir(parents=True)
    raw.write_text("x\n1\n", encoding="utf-8")
    (split / "split_manifest.json").write_text(
        json.dumps(
            {
                "output_dir": str(split),
                "data_file": str(raw),
                "split": {
                    "train_file": str(data / "train.csv"),
                    "test_file": str(data / "test.csv"),
                },
            }
        ),
        encoding="utf-8",
    )
    return source, staging, published


def test_materialize_relocated_tree_preserves_payload_and_rewrites_paths(tmp_path: Path) -> None:
    project = tmp_path / "project"
    source, staging, published = _legacy_split_tree(project)
    result = materialize_relocated_tree(
        source,
        staging,
        published_root=published,
        project_root=project,
    )
    assert result.hardlink_count == 2
    assert result.rewritten_json_count == 1
    assert result.inventory["payload_hash_preserved"].all()
    source_train = next(source.rglob("train.csv"))
    staged_train = next(staging.rglob("train.csv"))
    assert sha256_file(source_train) == sha256_file(staged_train)
    manifest = json.loads(next(staging.rglob("split_manifest.json")).read_text(encoding="utf-8"))
    assert manifest["output_dir"].startswith("output/ood_splits/")
    assert manifest["data_file"] == "datasets/unrelated.csv"
    validate_relocated_json_paths(staging, project_root=project, published_root=published)


def test_materialize_relocated_tree_falls_back_to_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    source, staging, published = _legacy_split_tree(project)

    def fail_link(_source: object, _destination: object) -> None:
        raise OSError("hard links unavailable")

    monkeypatch.setattr(os, "link", fail_link)
    result = materialize_relocated_tree(
        source,
        staging,
        published_root=published,
        project_root=project,
    )
    assert result.hardlink_count == 0
    assert result.copy_count == 2


def test_publish_composition_stage_merges_two_task_representations(tmp_path: Path) -> None:
    staging = tmp_path / "stage"
    destination = tmp_path / "ood_splits"
    destination.mkdir()
    expected: list[Path] = []
    for task in ("TaskA", "TaskB"):
        representation = staging / task / "dataset" / "target" / "composition_fraction_v1"
        representation.mkdir(parents=True)
        (representation / "payload.txt").write_text(task, encoding="utf-8")
        expected.append(destination / representation.relative_to(staging))
    cache = staging / "_representation_cache"
    cache.mkdir()
    (cache / "matrix.joblib").write_bytes(b"cache")

    published = publish_composition_split_stage(staging, destination)
    assert set(published) == set(expected)
    assert all((path / "payload.txt").is_file() for path in expected)
    assert (destination / "_representation_cache" / "matrix.joblib").is_file()
    assert not staging.exists()


def test_archive_commit_preserves_legacy_bytes_and_promotes_staging(tmp_path: Path) -> None:
    output = tmp_path / "output"
    legacy_elastic = output / "elastic_modulus_rx_analysis"
    legacy_random = output / "random_cv_rx_analysis"
    staging = output / ".elastic_modulus_rx_analysis_v3_staging"
    for root, payload in ((legacy_elastic, "elastic-old"), (legacy_random, "random-old")):
        root.mkdir(parents=True)
        (root / "payload.bin").write_bytes(payload.encode())
    staging.mkdir()
    (staging / "manifest.json").write_text("{}", encoding="utf-8")
    archive = output / "legacy_elastic_modulus_rx_analysis" / "pre_v3_merge"
    inventory = tree_inventory({"elastic": legacy_elastic, "random": legacy_random})
    old_hashes = dict(zip(inventory["root"], inventory["sha256"], strict=True))

    committed = commit_legacy_archive(
        legacy_elastic_root=legacy_elastic,
        legacy_random_cv_root=legacy_random,
        new_output_staging=staging,
        canonical_output_root=legacy_elastic,
        archive_root=archive,
        inventory=inventory,
    )
    assert committed == archive.resolve()
    assert (legacy_elastic / "manifest.json").is_file()
    assert not legacy_random.exists()
    archived_elastic = archive / "elastic_modulus_rx_analysis" / "payload.bin"
    archived_random = archive / "random_cv_rx_analysis" / "payload.bin"
    assert sha256_file(archived_elastic) == old_hashes["elastic"]
    assert sha256_file(archived_random) == old_hashes["random"]
    assert (archive / "archive_manifest.json").is_file()
    assert (archive / "README.md").is_file()


def test_archive_commit_falls_back_to_content_swap_for_locked_elastic_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "output"
    legacy_elastic = output / "elastic_modulus_rx_analysis"
    legacy_random = output / "random_cv_rx_analysis"
    staging = output / ".elastic_modulus_rx_analysis_v3_staging"
    for root, payload in ((legacy_elastic, "elastic-old"), (legacy_random, "random-old")):
        root.mkdir(parents=True)
        (root / "payload.bin").write_bytes(payload.encode())
    staging.mkdir()
    (staging / "manifest.json").write_text("{}", encoding="utf-8")
    archive = output / "legacy_elastic_modulus_rx_analysis" / "pre_v3_merge"
    inventory = tree_inventory({"elastic": legacy_elastic, "random": legacy_random})
    real_replace = migration.os.replace
    failed = False

    def locked_once(source: object, destination: object) -> None:
        nonlocal failed
        if not failed and Path(source).resolve() == legacy_elastic.resolve():
            failed = True
            raise PermissionError("simulated open directory handle")
        real_replace(source, destination)

    monkeypatch.setattr(migration.os, "replace", locked_once)
    commit_legacy_archive(
        legacy_elastic_root=legacy_elastic,
        legacy_random_cv_root=legacy_random,
        new_output_staging=staging,
        canonical_output_root=legacy_elastic,
        archive_root=archive,
        inventory=inventory,
    )
    assert failed
    assert (legacy_elastic / "manifest.json").is_file()
    assert not legacy_random.exists()
    assert (archive / "elastic_modulus_rx_analysis" / "payload.bin").read_bytes() == b"elastic-old"
    assert (archive / "random_cv_rx_analysis" / "payload.bin").read_bytes() == b"random-old"


def test_run_analysis_force_models_uses_full_bundle_staging(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = replace(
        load_config(
            Path(__file__).resolve().parents[2] / "configs" / "elastic_modulus_rx_analysis.yaml"
        ),
        output_dir=tmp_path / "elastic_modulus_rx_analysis",
    )
    config.output_dir.mkdir()
    (config.output_dir / "version.txt").write_text("old", encoding="utf-8")
    observed: dict[str, object] = {}

    def fake_writer(
        _config: object,
        output_dir: Path,
        *,
        smoke: bool,
        migrate_legacy_layout: bool,
        force_model_runs: bool,
        relocation_inventory: object,
    ) -> Path:
        observed.update(
            output_dir=output_dir,
            smoke=smoke,
            migrate=migrate_legacy_layout,
            force=force_model_runs,
            relocation=relocation_inventory,
        )
        output_dir.mkdir(parents=True)
        (output_dir / "version.txt").write_text("new", encoding="utf-8")
        return output_dir

    monkeypatch.setattr(rx_workflow, "_write_schema_v3_bundle", fake_writer)
    result = rx_workflow.run_analysis(config, force_model_runs=True)
    assert result == config.output_dir.resolve()
    assert (result / "version.txt").read_text(encoding="utf-8") == "new"
    assert observed["output_dir"] == config.output_dir.with_name(
        ".elastic_modulus_rx_analysis_force_staging"
    )
    assert observed["force"] is True


def test_forced_rebuild_promotion_swaps_only_after_complete_staging(tmp_path: Path) -> None:
    canonical = tmp_path / "elastic_modulus_rx_analysis"
    staging = tmp_path / ".elastic_modulus_rx_analysis_force_staging"
    canonical.mkdir()
    staging.mkdir()
    (canonical / "version.txt").write_text("old", encoding="utf-8")
    (staging / "version.txt").write_text("new", encoding="utf-8")
    promoted = _promote_force_rebuild(staging, canonical)
    assert promoted == canonical.resolve()
    assert (canonical / "version.txt").read_text(encoding="utf-8") == "new"
    assert not staging.exists()
    assert not (tmp_path / ".elastic_modulus_rx_analysis_force_backup").exists()


def test_forced_rebuild_promotion_rolls_back_on_swap_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    canonical = tmp_path / "elastic_modulus_rx_analysis"
    staging = tmp_path / ".elastic_modulus_rx_analysis_force_staging"
    canonical.mkdir()
    staging.mkdir()
    (canonical / "version.txt").write_text("old", encoding="utf-8")
    (staging / "version.txt").write_text("new", encoding="utf-8")
    real_replace = os.replace

    def fail_staging_promotion(source: object, destination: object) -> None:
        if Path(source).resolve() == staging.resolve():
            raise PermissionError("simulated promotion lock")
        real_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_staging_promotion)
    with pytest.raises(PermissionError, match="promotion lock"):
        _promote_force_rebuild(staging, canonical)
    assert (canonical / "version.txt").read_text(encoding="utf-8") == "old"
    assert (staging / "version.txt").read_text(encoding="utf-8") == "new"


def test_archive_conflict_refuses_without_moving_legacy(tmp_path: Path) -> None:
    output = tmp_path / "output"
    legacy_elastic = output / "elastic_modulus_rx_analysis"
    legacy_random = output / "random_cv_rx_analysis"
    staging = output / ".staging"
    archive = output / "legacy" / "pre_v3_merge"
    for root in (legacy_elastic, legacy_random, staging, archive):
        root.mkdir(parents=True)
    inventory = pd.DataFrame(columns=["root", "path", "size_bytes", "sha256"])
    with pytest.raises(FileExistsError, match="archive target"):
        commit_legacy_archive(
            legacy_elastic_root=legacy_elastic,
            legacy_random_cv_root=legacy_random,
            new_output_staging=staging,
            canonical_output_root=legacy_elastic,
            archive_root=archive,
            inventory=inventory,
        )
    assert legacy_elastic.exists()
    assert legacy_random.exists()
    assert staging.exists()

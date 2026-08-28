from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
from PIL import Image

from scripts.elastic_modulus_rx_analysis.config import load_config
from scripts.elastic_modulus_rx_analysis.workflow import run_analysis, smoke_config
from severity_map.artifacts import validate_manifest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_schema_v3_smoke_bundle_preserves_all_folds_and_three_directory_contract(
    tmp_path: Path,
) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml")
    config = smoke_config(replace(config, output_dir=tmp_path / "elastic_modulus_rx_analysis"))
    output = run_analysis(config, smoke=True)
    assert output.name == "elastic_modulus_rx_analysis_smoke"
    validate_manifest(output / "manifest.json", schema_version=3)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 3
    assert manifest["result_directories"] == ["ofm", "composition", "comparison"]
    assert manifest["task_count"] == 10
    assert manifest["fold_environment_count_per_profile"] == 240
    assert manifest["core_environment_count_per_profile"] == 200
    assert manifest["matbench_loco_count_per_profile"] == 100
    assert manifest["model_partition_counts"] == {
        "ofm": 12,
        "composition": 12,
        "shared_native": 40,
    }
    assert {path.name for path in output.iterdir() if path.is_dir()} == {
        "ofm",
        "composition",
        "comparison",
    }

    for profile in ("composition", "ofm"):
        profile_dir = output / profile
        validate_manifest(profile_dir / "manifest.json", schema_version=3)
        folds = pd.read_csv(profile_dir / "csv" / "fold_rx_ry.csv")
        assert len(folds) == 240
        assert folds["task_id"].nunique() == 10
        assert len(folds[folds["method_short"].isin(["RandCV", "Extra.", "LOCO"])]) == 200
        assert len(folds[folds["method_short"].eq("RandCV")]) == 50
        assert len(folds[folds["method_short"].eq("LOCO")]) == 140
        loco = pd.read_csv(profile_dir / "csv" / "matbench_loco_folds.csv")
        assert len(loco) == 100
        assert loco["fold"].nunique() == 50
        assert len(pd.read_csv(profile_dir / "model_training" / "model_manifest.csv")) == 12
        for name in (
            "rx_ry_all_protocols_raw.png",
            "rx_ry_core_protocols_raw.png",
            "rx_vs_random_cv_r2.png",
            "rx_vs_random_cv_nrmse.png",
        ):
            with Image.open(profile_dir / "figures" / name) as image:
                assert image.format == "PNG"
                assert all(abs(value - 600) < 1 for value in image.info["dpi"])
        report = (profile_dir / "report.md").read_text(encoding="utf-8")
        assert "rx_vs_random_cv_r2.png" in report
        assert "rx_vs_random_cv_nrmse.png" in report
        assert "does not prove strict independence" in report

    comparison = output / "comparison"
    validate_manifest(comparison / "manifest.json", schema_version=3)
    assert len(
        pd.read_csv(comparison / "shared_native_model_runs" / "model_manifest.csv")
    ) == 40
    paired_stats = pd.read_csv(comparison / "csv" / "paired_oof_statistics.csv")
    assert set(paired_stats["metric"]) == {"mae", "rmse", "nrmse", "r2"}
    loco_comparison = pd.read_csv(
        comparison / "csv" / "loco_distribution_by_representation.csv"
    )
    assert len(loco_comparison) == 200
    assert set(loco_comparison["pairing_status"]) == {
        "unpaired_representation_specific"
    }
    for path in (
        "chemistry/top20_membership.csv",
        "chemistry/element_frequency.csv",
        "chemistry/element_enrichment_vs_database.csv",
        "chemistry/exclusive_element_contrasts.csv",
        "chemistry/chemical_system_frequency.csv",
        "chemistry/diversity_vs_database.csv",
        "chemistry/exclusive_diversity_contrasts.csv",
        "chemistry/mechanism_assessment.json",
        "identity/shared_sample_identity.csv",
        "claim_evidence.csv",
        "report.md",
    ):
        assert (comparison / path).is_file(), path
    assert not [
        path
        for path in output.rglob("*")
        if path.suffix.lower() in {".pdf", ".svg", ".tif", ".tiff", ".eps"}
        or (path.suffix.lower() == ".png" and "log" in path.stem.lower())
    ]

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from reference_helpers import load_reference_manifest

from scripts.data_processing.config import HYBRID_STRATEGIES, PURE_OOD_STRATEGIES
from scripts.data_processing.config import strategies_for_mode as _strategies_for_mode
from scripts.data_processing.generation import build_argument_parser, generate


def test_unknown_target_is_rejected_before_reading_data_or_writing_outputs(tmp_path: Path) -> None:
    import yaml

    config = tmp_path / "datasets.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "datasets": {
                    "Membrane": {
                        "raw_data": "not_required.csv",
                        "targets": ["permeability"],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "generated"
    args = build_argument_parser().parse_args(
        [
            "--config",
            str(config),
            "--dataset",
            "Membrane",
            "--target",
            "not_a_target",
            "--output-root",
            str(output),
        ]
    )
    with pytest.raises(ValueError, match="unknown target entries"):
        generate(args, project_root=tmp_path)
    assert not output.exists()


def test_generation_modes_select_only_the_requested_strategy_family() -> None:
    assert _strategies_for_mode("pure") == list(PURE_OOD_STRATEGIES)
    assert _strategies_for_mode("ood") == list(PURE_OOD_STRATEGIES)
    assert _strategies_for_mode("hybrid") == list(HYBRID_STRATEGIES)
    assert _strategies_for_mode("all") == [*PURE_OOD_STRATEGIES, *HYBRID_STRATEGIES]


def test_generation_defaults_to_pure_ood() -> None:
    args = build_argument_parser().parse_args([])
    assert args.mode is None
    assert args.strategy is None
    assert _strategies_for_mode(args.mode or "pure") == list(PURE_OOD_STRATEGIES)


def test_explicit_strategy_selection_is_separate_from_mode_selection() -> None:
    parser = build_argument_parser()
    args = parser.parse_args(["--strategy", "hybrid_extrapolation_loco"])
    assert args.strategy == ["hybrid_extrapolation_loco"]
    with pytest.raises(SystemExit):
        parser.parse_args(["--mode", "pure", "--strategy", "target_extrapolation"])


@pytest.mark.slow
def test_generation_script_runs_one_reference_compatible_task(
    tmp_path: Path, project_root: Path, reference_root: Path
) -> None:
    import yaml

    catalog = yaml.safe_load((project_root / "configs/datasets.yaml").read_text(encoding="utf-8"))
    catalog["datasets"]["Al"]["raw_data"] = (
        "Model_Results/validation/datasets/legacy831/aluminum.csv"
    )
    local_config = tmp_path / "datasets.yaml"
    local_config.write_text(yaml.safe_dump(catalog), encoding="utf-8")
    output_root = tmp_path / "ood_splits"
    completed = subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "scripts.data_processing.prepare",
            "splits",
            "--config",
            str(local_config),
            "--output-root",
            str(output_root),
            "--alloy",
            "Al",
            "--target",
            "UTS(MPa)",
            "--strategy",
            "target_extrapolation",
        ],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["generated"] == 1
    manifest_path = (
        output_root
        / "Al"
        / "aluminum"
        / "UTS(MPa)"
        / "target_extrapolation"
        / "split_manifest.json"
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _, reference_manifest = load_reference_manifest(
        reference_root, "Al", "aluminum", "UTS(MPa)", "target_extrapolation"
    )
    assert manifest["method_params"] == reference_manifest["method_params"]
    assert manifest["split"]["train_identity"] == reference_manifest["split"]["train_identity"]
    assert manifest["split"]["test_identity"] == reference_manifest["split"]["test_identity"]

"""Regression tests for pure-campaign figures, dynamic policy updates, and one-click updater."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import yaml

from campaign.naming import method_label
from scripts.campaign.figure_data import paired_strategy_effects, resolve_policies
from scripts.campaign.plot_main import FigureEvidence, _active_scenarios
from scripts.campaign.plot_supplementary import SupplementaryEvidence
from scripts.reproduce.update_campaign import _missing_combinations


def test_main_and_supplementary_configs_are_strictly_campaign_only(tmp_path: Path) -> None:
    for cfg_path, cls, expected_root in [
        ("configs/campaign/figures.yaml", FigureEvidence, "output/paper/set_sa_bo/figures"),
        ("configs/campaign/figures_supplementary.yaml", SupplementaryEvidence, "output/paper/set_sa_bo/supplementary"),
    ]:
        cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        assert "simulation_output" not in cfg
        assert "simulation_bundles" not in cfg
        assert cfg["campaign_config"] == "configs/campaign/matrix.yaml"
        assert cfg["figure_root"] == expected_root

        bad = tmp_path / f"bad_{cls.__name__}.yaml"
        bad.write_text(yaml.safe_dump({**cfg, "simulation_output": "output/simulation"}), encoding="utf-8")
        with pytest.raises(ValueError, match="campaign|simulation"):
            cls(bad)


def test_dynamic_policy_resolution_and_missing_cell_detection() -> None:
    df = pd.DataFrame({
        "task_id": ["Ti-UTS", "Ti-UTS", "Ti-UTS"],
        "model_id": ["rf", "rf", "rf"],
        "acquisition_rule": ["ei", "ei", "ei"],
        "case": ["random_split", "random_split", "random_split"],
        "scenario": ["random", "random", "random"],
        "seed": [1, 1, 1],
        "policy": ["ei", "set_sa_bo", "custom_bo"],
        "normalized_discovery_auc": [0.40, 0.52, 0.48],
    })
    assert resolve_policies(df, ["ei", "set_sa_bo", "custom_bo"]) == ["ei", "set_sa_bo", "custom_bo"]
    assert method_label("custom_bo") == "Custom Bo"

    effects = paired_strategy_effects(df, policies=["ei", "set_sa_bo", "custom_bo"])
    assert set(effects["policy"]) == {"set_sa_bo", "custom_bo"}
    assert effects.loc[effects.policy.eq("custom_bo"), "gain"].iloc[0] == pytest.approx(0.08)

    missing = _missing_combinations(
        df,
        task_ids=["Ti-UTS"],
        scenarios=["random"],
        policies=["ei", "custom_bo", "brand_new"],
        models=["rf"],
        seeds=[1],
    )
    assert missing == [("Ti-UTS", "random", "brand_new")]


def test_active_scenarios_preserves_random_before_s1_s2_s3() -> None:
    df = pd.DataFrame({"scenario": ["S3", "random", "S1", "S2"]})
    assert _active_scenarios(df) == ["random", "S1", "S2", "S3"]

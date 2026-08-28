from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV

from wax_causal_discovery.config import load_config
from wax_causal_discovery.data import threshold_paths
from wax_causal_discovery.replay import (
    CORE_TABLE_FILENAMES,
    ReplayValidationError,
    load_replay_bundle,
    replay_task,
    update_task_replay_model_state,
    write_task_replay,
)
from scripts.wax_causal_discovery.replay import main as replay_main


def _synthetic_config(tmp_path: Path):
    raw_path = tmp_path / "datasets" / "ceramic_trials.csv"
    raw_path.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "specimen": ["s-01", "s-02", "s-03"],
            "dopant_pct": [0.1, 0.2, 0.3],
            "fracture_load": [10.0, 12.0, 11.0],
        }
    ).to_csv(raw_path, index=False)
    upstream_root = tmp_path / "upstream" / "source_data" / "ceramic_strength"
    upstream_root.mkdir(parents=True)
    upstream_paths: list[Path] = []
    for suffix in ("top_10", "top_20"):
        for kind in ("feature_contributions", "sample_target_beeswarm"):
            upstream_path = upstream_root / f"{suffix}_{kind}.csv"
            pd.DataFrame({"specimen": ["s-01", "s-02"], "wax": [0.2, 0.4]}).to_csv(
                upstream_path, index=False
            )
            upstream_paths.append(upstream_path)
    config_path = tmp_path / "configs" / "wax_causal_discovery" / "synthetic.yaml"
    config_path.parent.mkdir(parents=True)
    config_path.write_text(
        yaml.safe_dump(
            {
                "analysis_name": "wax_causal_discovery",
                "dpi": 600,
                "discovery": {
                    "wax_output_root": "upstream",
                    "thresholds": [0.10, 0.20],
                },
                "estimator": {"bootstrap_replicates": 100},
                "datasets": [
                    {
                        "dataset_id": "ceramic_lab",
                        "path": "datasets/ceramic_trials.csv",
                        "sample_id_column": "specimen",
                        "tasks": [
                            {
                                "task_id": "ceramic_strength",
                                "target_column": "fracture_load",
                            }
                        ],
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return load_config(config_path), upstream_paths[0]


def _configured_inputs(config) -> tuple[Path, ...]:
    dataset = config.datasets[0]
    paths = [dataset.path]
    for threshold in config.discovery.thresholds:
        paths.extend(threshold_paths(config.discovery, dataset.tasks[0].task_id, threshold))
    return tuple(paths)


def _core_tables() -> dict[str, pd.DataFrame]:
    return {
        "candidate_trace.csv": pd.DataFrame(
            {"feature": ["dopant_pct"], "consensus_rank": [1.0]}
        ),
        "wax_persistence_summary.csv": pd.DataFrame(
            {"feature": ["dopant_pct"], "persistence_score": [0.875]}
        ),
        "causal_effect_summary.csv": pd.DataFrame(
            {"feature": ["dopant_pct"], "effect": [1.25]}
        ),
        "dose_response_summary.csv": pd.DataFrame(
            {"feature": ["dopant_pct"], "status": ["supported"]}
        ),
    }


def test_task_replay_materializes_exact_core_tables_without_estimator_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, _ = _synthetic_config(tmp_path)
    artifact = tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib"

    write_task_replay(
        artifact,
        config=config,
        dataset_id="ceramic_lab",
        task_id="ceramic_strength",
        sample_ids=("s-01", "s-02", "s-03"),
        feature_order=("dopant_pct",),
        control_order=(),
        treatment_order=("dopant_pct",),
        tables=_core_tables(),
        input_paths=_configured_inputs(config),
        model_state={"seed_coefficients": {"42": [0.0, 1.25]}},
        provenance={"git_commit": "synthetic-test"},
    )

    def fail_fit(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("publication replay must not fit an estimator")

    monkeypatch.setattr(HistGradientBoostingRegressor, "fit", fail_fit)
    monkeypatch.setattr(RandomForestRegressor, "fit", fail_fit)
    monkeypatch.setattr(RidgeCV, "fit", fail_fit)
    output_dir = tmp_path / "publication" / "ceramic_strength"
    result = replay_task(artifact, config=config, output_dir=output_dir, check=True)

    assert result.task_id == "ceramic_strength"
    assert result.checked is True
    assert tuple(path.name for path in result.files) == CORE_TABLE_FILENAMES
    assert pd.read_csv(output_dir / "causal_effect_summary.csv").to_dict("records") == [
        {"feature": "dopant_pct", "effect": 1.25}
    ]
    bundle = load_replay_bundle(artifact, config=config)
    assert bundle["schema_version"] == 1
    assert bundle["identity"]["sample_ids"] == ("s-01", "s-02", "s-03")
    assert bundle["provenance"]["git_commit"] == "synthetic-test"


def test_replay_cli_checks_and_materializes_configured_tasks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, _ = _synthetic_config(tmp_path)
    artifact = (
        tmp_path
        / "models"
        / "wax_causal_discovery"
        / "ceramic_strength"
        / "replay_v1.joblib"
    )
    write_task_replay(
        artifact,
        config=config,
        dataset_id="ceramic_lab",
        task_id="ceramic_strength",
        sample_ids=("s-01", "s-02", "s-03"),
        feature_order=("dopant_pct",),
        control_order=(),
        treatment_order=("dopant_pct",),
        tables=_core_tables(),
        input_paths=_configured_inputs(config),
    )
    config_path = tmp_path / "configs" / "wax_causal_discovery" / "synthetic.yaml"
    output_root = tmp_path / "replayed"

    exit_code = replay_main(
        ["--config", str(config_path), "--output", str(output_root), "--check"]
    )

    assert exit_code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary == {
        "analysis_name": "wax_causal_discovery",
        "checked": True,
        "output_dir": str(output_root.resolve()),
        "tasks": ["ceramic_strength"],
    }
    assert (
        output_root
        / "ceramic_lab"
        / "source_data"
        / "ceramic_strength"
        / "candidate_trace.csv"
    ).is_file()


def test_task_replay_refuses_changed_config_and_input(tmp_path: Path) -> None:
    config, upstream_path = _synthetic_config(tmp_path)
    artifact = tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib"
    write_task_replay(
        artifact,
        config=config,
        dataset_id="ceramic_lab",
        task_id="ceramic_strength",
        sample_ids=("s-01", "s-02", "s-03"),
        feature_order=("dopant_pct",),
        control_order=(),
        treatment_order=("dopant_pct",),
        tables=_core_tables(),
        input_paths=_configured_inputs(config),
    )
    changed_estimator = replace(config.estimator, grid_points=config.estimator.grid_points + 1)

    with pytest.raises(ReplayValidationError, match="configuration hash mismatch"):
        replay_task(
            artifact,
            config=replace(config, estimator=changed_estimator),
            output_dir=tmp_path / "changed-config",
        )

    upstream_path.write_text("specimen,wax\ns-01,9.9\n", encoding="utf-8")
    with pytest.raises(ReplayValidationError, match="input hash mismatch.*top_10"):
        replay_task(artifact, config=config, output_dir=tmp_path / "changed-input")


def test_task_replay_refuses_bundle_from_another_task_slot(tmp_path: Path) -> None:
    config, _ = _synthetic_config(tmp_path)
    artifact = tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib"
    write_task_replay(
        artifact,
        config=config,
        dataset_id="ceramic_lab",
        task_id="ceramic_strength",
        sample_ids=("s-01", "s-02", "s-03"),
        feature_order=("dopant_pct",),
        control_order=(),
        treatment_order=("dopant_pct",),
        tables=_core_tables(),
        input_paths=_configured_inputs(config),
    )

    with pytest.raises(ReplayValidationError, match="task identity mismatch"):
        replay_task(
            artifact,
            config=config,
            output_dir=tmp_path / "wrong-slot",
            expected_dataset_id="ceramic_lab",
            expected_task_id="another_task",
        )


def test_task_replay_rejects_full_estimators_in_model_state(tmp_path: Path) -> None:
    config, _ = _synthetic_config(tmp_path)

    with pytest.raises(ReplayValidationError, match="compact numerical state"):
        write_task_replay(
            tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib",
            config=config,
            dataset_id="ceramic_lab",
            task_id="ceramic_strength",
            sample_ids=("s-01", "s-02", "s-03"),
            feature_order=("dopant_pct",),
            control_order=(),
            treatment_order=("dopant_pct",),
            tables=_core_tables(),
            input_paths=_configured_inputs(config),
            model_state={"forbidden_model": HistGradientBoostingRegressor()},
        )


def test_task_replay_requires_the_raw_dataset_input(tmp_path: Path) -> None:
    config, upstream_path = _synthetic_config(tmp_path)

    with pytest.raises(ReplayValidationError, match="raw dataset.*input_paths"):
        write_task_replay(
            tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib",
            config=config,
            dataset_id="ceramic_lab",
            task_id="ceramic_strength",
            sample_ids=("s-01", "s-02", "s-03"),
            feature_order=("dopant_pct",),
            control_order=(),
            treatment_order=("dopant_pct",),
            tables=_core_tables(),
            input_paths=(upstream_path,),
        )


def test_task_replay_requires_exact_configured_task_inputs(tmp_path: Path) -> None:
    config, _ = _synthetic_config(tmp_path)
    configured = _configured_inputs(config)
    unexpected = tmp_path / "upstream" / "extra.csv"
    unexpected.write_text("x\n1\n", encoding="utf-8")
    common = {
        "path": tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib",
        "config": config,
        "dataset_id": "ceramic_lab",
        "task_id": "ceramic_strength",
        "sample_ids": ("s-01", "s-02", "s-03"),
        "feature_order": ("dopant_pct",),
        "control_order": (),
        "treatment_order": ("dopant_pct",),
        "tables": _core_tables(),
    }

    with pytest.raises(ReplayValidationError, match="configured task inputs.*missing"):
        write_task_replay(**common, input_paths=configured[:-1])
    with pytest.raises(ReplayValidationError, match="configured task inputs.*unexpected"):
        write_task_replay(**common, input_paths=(*configured, unexpected))


@pytest.mark.parametrize(
    "forbidden",
    [
        np.asarray([{"hidden": HistGradientBoostingRegressor()}], dtype=object),
        {"unexpected", "set"},
        pd.Series([1.0, 2.0]),
    ],
)
def test_task_replay_rejects_non_numeric_or_opaque_state(
    tmp_path: Path, forbidden: object
) -> None:
    config, _ = _synthetic_config(tmp_path)

    with pytest.raises(ReplayValidationError, match="compact numerical state"):
        write_task_replay(
            tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib",
            config=config,
            dataset_id="ceramic_lab",
            task_id="ceramic_strength",
            sample_ids=("s-01", "s-02", "s-03"),
            feature_order=("dopant_pct",),
            control_order=(),
            treatment_order=("dopant_pct",),
            tables=_core_tables(),
            input_paths=_configured_inputs(config),
            model_state={"forbidden": forbidden},
        )


def test_model_state_update_preserves_exact_replayed_table_bytes(tmp_path: Path) -> None:
    config, _ = _synthetic_config(tmp_path)
    artifact = tmp_path / "models" / "ceramic_strength" / "replay_v1.joblib"
    write_task_replay(
        artifact,
        config=config,
        dataset_id="ceramic_lab",
        task_id="ceramic_strength",
        sample_ids=("s-01", "s-02", "s-03"),
        feature_order=("dopant_pct",),
        control_order=(),
        treatment_order=("dopant_pct",),
        tables=_core_tables(),
        input_paths=_configured_inputs(config),
        model_state={"joint_response": ()},
    )
    before = load_replay_bundle(artifact, config=config)

    update_task_replay_model_state(
        artifact,
        config=config,
        model_state={
            "joint_response": (
                {
                    "task_id": "ceramic_strength",
                    "feature_x": "dopant_pct",
                    "feature_y": "firing_time",
                    "status": "not_selected_by_stable_wax",
                    "n": 0,
                },
            )
        },
        provenance_updates={"migration": "test"},
    )

    after = load_replay_bundle(artifact, config=config)
    assert {
        name: (record["sha256"], record["csv_bytes"])
        for name, record in before["tables"].items()
    } == {
        name: (record["sha256"], record["csv_bytes"])
        for name, record in after["tables"].items()
    }
    assert after["model_state"]["joint_response"][0]["status"] == (
        "not_selected_by_stable_wax"
    )
    assert after["provenance"]["migration"] == "test"

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

import wax_causal_discovery.plotting as plotting
from scripts.wax_causal_discovery.publish import (
    PublicationValidationError,
    main as publish_main,
)
from wax_causal_discovery.artifacts import write_manifest
from wax_causal_discovery.benchmarks import select_benchmark_candidates
from wax_causal_discovery.causal_response import fit_dose_response, fit_joint_response
from wax_causal_discovery.config import (
    AnalysisConfig,
    DatasetSpec,
    DiscoverySpec,
    EstimatorSpec,
    TaskSpec,
    TreatmentRule,
    load_config,
)
from wax_causal_discovery.data import load_dataset, load_feature_roles, task_frame
from wax_causal_discovery.evidence import build_evidence_summary
from wax_causal_discovery.local_regions import build_local_regions
from wax_causal_discovery.performance_levels import persistence_score, stable_top_count
from wax_causal_discovery.plotting import (
    _display_region_value,
    _response_panorama_inputs,
    plot_regions,
    plot_response_panorama,
)
from wax_causal_discovery.treatments import EncodedTreatment, encode_treatment
from wax_causal_discovery.wax_fingerprint import build_fingerprints
from wax_causal_discovery.workflow import (
    _composition_feature_order,
    _skipped_joint_response,
    run_analysis,
)


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def _synthetic_config(tmp_path: Path) -> AnalysisConfig:
    rng = np.random.default_rng(17)
    n = 120
    covariate = rng.normal(size=n)
    treatment = 0.35 * covariate + rng.normal(size=n)
    outcome = 3.0 * treatment + 1.2 * covariate + rng.normal(scale=0.35, size=n)
    frame = pd.DataFrame(
        {
            "record_key": [f"r{index}" for index in range(n)],
            "batch_group": [f"g{index // 6}" for index in range(n)],
            "signal_alpha": treatment,
            "context_beta": covariate,
            "noise_gamma": rng.normal(size=n),
            "response_delta": outcome,
        }
    )
    dataset_path = tmp_path / "unrelated_observations.csv"
    frame.to_csv(dataset_path, index=False)
    wax_root = tmp_path / "upstream_wax"
    task_id = "forecast_delta"
    top_ids = frame.nlargest(18, "signal_alpha")["record_key"].tolist()
    for threshold in (0.05, 0.10, 0.15, 0.20):
        suffix = f"top_{round(threshold * 100):02d}"
        source = wax_root / "source_data" / task_id
        source.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "feature_name": ["signal_alpha", "context_beta", "noise_gamma"],
                "role": ["numeric", "numeric", "numeric"],
                "active": [True, True, True],
                "contribution_pct": [60.0, 25.0, 15.0],
            }
        ).to_csv(source / f"{suffix}_feature_contributions.csv", index=False)
        rows = []
        for feature in ["signal_alpha", "context_beta", "noise_gamma"]:
            raw = frame.set_index("record_key")[feature]
            for offset, sample_id in enumerate(top_ids):
                rows.append(
                    {
                        "sample_id": sample_id,
                        "feature_name": feature,
                        "raw_value": raw[sample_id],
                        "absolute_contribution_pct": float(offset + 1),
                    }
                )
        pd.DataFrame(rows).to_csv(source / f"{suffix}_sample_target_beeswarm.csv", index=False)
    dataset = DatasetSpec(
        dataset_id="unrelated_domain",
        path=dataset_path,
        sample_id_column="record_key",
        source_column="batch_group",
        tasks=(TaskSpec(task_id, "response_delta"),),
        treatment_defaults=(TreatmentRule(role="numeric", type="continuous"),),
    )
    return AnalysisConfig(
        project_root=tmp_path,
        discovery=DiscoverySpec(
            wax_output_root=wax_root,
            rank_limit=1,
            minimum_hps=0.75,
            minimum_direction_consistency=0.75,
            minimum_interval_iou=0.5,
            bootstrap_replicates=100,
        ),
        estimator=EstimatorSpec(
            folds=3,
            seeds=(42, 43),
            spline_knots=4,
            grid_points=30,
            bootstrap_replicates=100,
            minimum_local_support=6,
            minimum_source_support=2,
        ),
        datasets=(dataset,),
        output_root=tmp_path / "output" / "paper_figures" / "wax_causal_discovery",
        random_baseline_repeats=2,
    )


def test_multithreshold_count_and_hps() -> None:
    assert stable_top_count(233, 0.05) == 12
    assert stable_top_count(47, 0.05) == 2
    assert persistence_score([True, True, True, False]) == 0.75


def test_config_rejects_unsafe_or_overlapping_output_namespaces(tmp_path: Path) -> None:
    config = _synthetic_config(tmp_path)
    dataset = config.datasets[0]
    with pytest.raises(ValueError, match="safe path component"):
        replace(config, datasets=(replace(dataset, dataset_id="../escape"),))
    with pytest.raises(ValueError, match="safe path component"):
        replace(config, datasets=(replace(dataset, dataset_id="unsafe:stream"),))
    with pytest.raises(ValueError, match="safe path component"):
        replace(config, datasets=(replace(dataset, dataset_id="CON"),))
    with pytest.raises(ValueError, match="dataset_id values must be unique"):
        replace(
            config,
            datasets=(
                dataset,
                replace(dataset, dataset_id="duplicate"),
                replace(dataset, dataset_id="duplicate"),
            ),
        )
    with pytest.raises(ValueError, match="strict descendant"):
        replace(config, output_root=config.project_root)
    with pytest.raises(ValueError, match="must not overlap"):
        replace(config, model_root=config.output_root / "nested_models")


def test_fingerprint_is_multithreshold_and_direction_is_distributional(tmp_path: Path) -> None:
    config = _synthetic_config(tmp_path)
    dataset = config.datasets[0]
    raw = load_dataset(dataset)
    task = dataset.tasks[0]
    roles = load_feature_roles(config.discovery, task.task_id)
    current = task_frame(raw, task, roles)
    result = build_fingerprints(current, task, roles, config.discovery)
    signal = result.summary.set_index("feature_name").loc["signal_alpha"]
    assert signal["hps"] == 1.0
    assert bool(signal["stable_wax_candidate"])
    assert signal["distribution_direction"] == "high"
    assert set(result.threshold_details["threshold"]) == {0.05, 0.10, 0.15, 0.20}


def test_no_stable_wax_fallback_uses_observed_unrelated_roles(tmp_path: Path) -> None:
    config = _synthetic_config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    raw = load_dataset(dataset)
    roles = load_feature_roles(config.discovery, task.task_id)
    current = task_frame(raw, task, roles)
    wax = build_fingerprints(current, task, roles, config.discovery).summary.copy()
    wax["stable_wax_candidate"] = False

    trace = select_benchmark_candidates(
        current,
        task,
        roles,
        wax,
        config,
        source_available=True,
    )

    assert not trace.empty
    assert set(trace["role"]) == {"numeric"}
    assert set(trace["selection_source"]) == {"ml_importance", "random"}


def test_zero_inflated_and_composition_paths_are_config_driven() -> None:
    frame = pd.DataFrame(
        {
            "dose_x": [0.0, 1.0, 2.0],
            "part_a": [10.0, 20.0, 30.0],
            "part_b": [90.0, 80.0, 70.0],
        }
    )
    zero = encode_treatment(
        frame,
        "dose_x",
        "process",
        TreatmentRule(feature="dose_x", type="zero_inflated", positive_only=True),
        (),
    )
    assert zero.analysis_mask.tolist() == [False, True, True]
    assert zero.presence.tolist() == [0.0, 1.0, 1.0]
    composition = encode_treatment(
        frame,
        "part_a",
        "composition",
        TreatmentRule(
            feature="part_a",
            type="composition_substitution",
            reference_component="part_b",
        ),
        ("part_a", "part_b"),
    )
    reconstructed = composition.raw_grid(composition.encoded.to_numpy())
    assert np.allclose(reconstructed, frame["part_a"], atol=1e-5)


def test_composition_closure_uses_configured_semantics_not_role_names() -> None:
    roles = {
        "phase_alpha": "formulation",
        "phase_beta": "formulation",
        "firing_time": "schedule",
    }
    rules = {
        "phase_alpha": TreatmentRule(
            feature="phase_alpha",
            role="formulation",
            type="composition_substitution",
            replacement_strategy="proportional_remainder",
        ),
        "phase_beta": TreatmentRule(
            feature="phase_beta",
            role="formulation",
            type="composition_substitution",
            replacement_strategy="proportional_remainder",
        ),
        "firing_time": TreatmentRule(
            feature="firing_time",
            role="schedule",
            type="continuous",
        ),
    }

    assert _composition_feature_order(roles, rules) == ("phase_alpha", "phase_beta")


def test_group_crossfit_recovers_nonlinear_direction() -> None:
    rng = np.random.default_rng(8)
    n = 180
    context = rng.normal(size=n)
    treatment_values = 0.4 * context + rng.normal(size=n)
    response = (
        2.0 * treatment_values - treatment_values**2 + context + rng.normal(scale=0.3, size=n)
    )
    frame = pd.DataFrame(
        {
            "input_x": treatment_values,
            "context_z": context,
            "outcome_y": response,
            "__source_id__": [f"source_{index // 6}" for index in range(n)],
        }
    )
    treatment = EncodedTreatment(
        "input_x",
        "numeric",
        "continuous",
        frame["input_x"],
        frame["input_x"],
        pd.Series(True, index=frame.index),
        None,
        "per raw unit",
    )
    result = fit_dose_response(
        frame,
        task_id="outcome_task",
        target_column="outcome_y",
        treatment=treatment,
        control_columns=("context_z",),
        source_available=True,
        estimator=EstimatorSpec(
            folds=3,
            seeds=(42, 43),
            grid_points=35,
            bootstrap_replicates=100,
            minimum_local_support=6,
            minimum_source_support=2,
        ),
        candidate_source="explicit",
    )
    assert "increasing" in set(result.curve["response_status"])
    assert "decreasing" in set(result.curve["response_status"])
    assert set(result.curve["source_validation"]) == {"available"}
    assert result.replay_state is not None
    assert result.replay_state["seed_coefficients"].shape[0] == 2
    assert result.replay_state["fold_ids_by_seed"].shape == (2, n)
    assert result.replay_state["oof_outcome_predictions_by_seed"].shape == (2, n)


def test_joint_response_retains_compact_numeric_replay_state() -> None:
    rng = np.random.default_rng(19)
    n = 70
    first = rng.normal(size=n)
    second = rng.normal(size=n)
    context = rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "first_input": first,
            "second_input": second,
            "context": context,
            "outcome": first + second + first * second + context,
            "__source_id__": "",
        }
    )

    def treatment(name: str) -> EncodedTreatment:
        return EncodedTreatment(
            name,
            "numeric",
            "continuous",
            frame[name],
            frame[name],
            pd.Series(True, index=frame.index),
            None,
            "per raw unit",
        )

    result = fit_joint_response(
        frame,
        task_id="unrelated_joint_task",
        target_column="outcome",
        treatment_x=treatment("first_input"),
        treatment_y=treatment("second_input"),
        control_columns=("context",),
        source_available=False,
        estimator=EstimatorSpec(
            folds=2,
            seeds=(23,),
            grid_points=20,
            bootstrap_replicates=100,
            minimum_local_support=5,
        ),
    )

    assert result.replay_state["seed_coefficients"].shape[0] == 1
    assert result.replay_state["fold_ids_by_seed"].shape == (1, n)


def test_skipped_joint_response_retains_selection_state_for_replay() -> None:
    result = _skipped_joint_response("sensor_task", "input_a", "input_b")

    assert result.summary.loc[0, "status"] == "not_selected_by_stable_wax"
    assert result.replay_state == {
        "task_id": "sensor_task",
        "feature_x": "input_a",
        "feature_y": "input_b",
        "n": 0,
        "status": "not_selected_by_stable_wax",
        "selection_rule": "both_features_must_be_stable_wax_candidates",
        "control_order": (),
    }


def test_wax_causal_intersection_requires_alignment_and_source_support() -> None:
    curve = pd.DataFrame(
        {
            "task_id": ["task_a"] * 4,
            "feature_name": ["input_x"] * 4,
            "grid_value": [1.0, 2.0, 3.0, 4.0],
            "effect_from_baseline": [0.0, 1.0, 2.0, 3.0],
            "response_status": ["increasing"] * 4,
            "support_n": [20] * 4,
            "source_n": [5] * 4,
            "direction_stability": [1.0] * 4,
            "source_direction_stability": [1.0] * 4,
            "source_validation": ["available"] * 4,
        }
    )
    wax = pd.DataFrame(
        [
            {
                "task_id": "task_a",
                "feature_name": "input_x",
                "stable_wax_candidate": True,
                "distribution_direction": "high",
                "candidate_range_low": 2.0,
                "candidate_range_high": 4.0,
            }
        ]
    )
    trace = pd.DataFrame(
        [{"task_id": "task_a", "feature_name": "input_x", "selection_source": "wax"}]
    )
    result = build_local_regions(curve, wax, trace, minimum_source_stability=0.8)
    assert "wax_causal_candidate" in set(result["status"])


def test_response_panorama_keeps_unsupported_curves_without_regions() -> None:
    curves = pd.DataFrame(
        {
            "task_id": ["sensor_task"] * 4,
            "feature_name": ["input_a", "input_a", "input_b", "input_b"],
            "grid_value": [0.0, 1.0, 0.0, 1.0],
            "response_status": ["uncertain", "out_of_support", "unstable", "uncertain"],
        }
    )

    data, features = _response_panorama_inputs(
        curves,
        task_id="sensor_task",
        feature_order=("input_b", "input_a"),
    )

    assert len(data) == 4
    assert features == ["input_b", "input_a"]


def test_local_region_plot_publishes_an_empty_negative_result(tmp_path: Path) -> None:
    output = tmp_path / "figure_sensor_task_local_design_regions.png"

    plot_regions(pd.DataFrame(), output, "sensor_task", dpi=600)

    assert output.is_file()
    with Image.open(output) as figure:
        assert round(figure.info["dpi"][0]) == 600
        assert round(figure.info["dpi"][1]) == 600


def test_response_panorama_accepts_an_empty_region_table(tmp_path: Path) -> None:
    curves = pd.DataFrame(
        {
            "task_id": ["sensor_task", "sensor_task"],
            "feature_name": ["input_a", "input_a"],
            "grid_value": [0.0, 1.0],
            "effect_from_baseline": [0.0, 0.1],
            "effect_ci_low": [-0.1, -0.1],
            "effect_ci_high": [0.1, 0.3],
            "response_status": ["uncertain", "uncertain"],
        }
    )
    output = tmp_path / "figure_sensor_task_response_segment_panorama.png"

    plot_response_panorama(curves, pd.DataFrame(), output, "sensor_task", dpi=72)

    assert output.is_file()


def test_region_display_clamps_only_tiny_negative_composition_values() -> None:
    assert _display_region_value(-5e-8, "composition_substitution") == 0.0
    assert _display_region_value(-5e-8, "continuous") == pytest.approx(-5e-8)
    assert _display_region_value(4e-7, "composition_substitution") == pytest.approx(4e-7)
    assert _display_region_value(-2e-6, "composition_substitution") == pytest.approx(-2e-6)


def test_local_region_plot_colors_only_the_wax_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    regions = pd.DataFrame(
        {
            "task_id": ["sensor_task"] * 4,
            "feature_name": ["input_a"] * 4,
            "response_direction": ["increasing"] * 4,
            "response_range_low": [1.0, 20.0, 40.0, 60.0],
            "response_range_high": [10.0, 30.0, 50.0, 70.0],
            "wax_overlap_low": [8.0, 28.0, 48.0, 68.0],
            "wax_overlap_high": [10.0, 30.0, 50.0, 70.0],
            "status": [
                "wax_causal_candidate",
                "direction_conflict",
                "source_validation_unavailable",
                "weak_source_support",
            ],
        }
    )
    captured: dict[str, object] = {}

    def capture(figure: object, _path: Path, _dpi: int) -> None:
        captured["figure"] = figure

    monkeypatch.setattr(plotting, "_save", capture)
    plot_regions(
        regions,
        tmp_path / "unused.png",
        "sensor_task",
        dpi=72,
        feature_order=("input_a",),
    )

    figure = captured["figure"]
    axis = figure.axes[0]  # type: ignore[union-attr]
    np.testing.assert_allclose(axis.lines[0].get_xdata(), [1.0, 10.0])
    np.testing.assert_allclose(axis.lines[1].get_xdata(), [8.0, 10.0])
    legend_labels = {text.get_text() for text in figure.legends[0].get_texts()}  # type: ignore[union-attr]
    assert legend_labels == {
        "WaX-aligned local candidate",
        "supported modeled-response span",
        "direction conflict",
        "source validation unavailable",
        "weak source support",
    }
    plotting.plt.close(figure)


def test_direction_conflict_cannot_receive_positive_evidence_grade() -> None:
    wax = pd.DataFrame(
        [
            {
                "task_id": "task_a",
                "feature_name": "input_x",
                "hps": 1.0,
                "stable_wax_candidate": True,
                "status": "stable_wax_candidate",
            }
        ]
    )
    response = pd.DataFrame(
        [
            {
                "task_id": "task_a",
                "feature_name": "input_x",
                "status": "supported",
                "source_validation": "available",
            }
        ]
    )
    regions = pd.DataFrame(
        [{"task_id": "task_a", "feature_name": "input_x", "status": "direction_conflict"}]
    )
    evidence = build_evidence_summary(wax, response, regions)
    assert evidence.loc[0, "evidence_grade"] == "unsupported_or_conflicting"


def test_minimize_objective_reverses_wax_response_alignment() -> None:
    curve = pd.DataFrame(
        {
            "task_id": ["loss_task", "loss_task"],
            "feature_name": ["input_x", "input_x"],
            "grid_value": [0.0, 1.0],
            "effect_from_baseline": [0.0, -1.0],
            "response_status": ["decreasing", "decreasing"],
            "source_validation": ["available", "available"],
            "source_direction_stability": [1.0, 1.0],
            "support_n": [20, 20],
            "source_n": [4, 4],
            "direction_stability": [1.0, 1.0],
        }
    )
    wax = pd.DataFrame(
        [
            {
                "task_id": "loss_task",
                "feature_name": "input_x",
                "stable_wax_candidate": True,
                "distribution_direction": "high",
                "candidate_range_low": 0.0,
                "candidate_range_high": 1.0,
            }
        ]
    )
    trace = pd.DataFrame(
        [
            {
                "task_id": "loss_task",
                "feature_name": "input_x",
                "selection_source": "wax",
            }
        ]
    )

    maximize = build_local_regions(
        curve,
        wax,
        trace,
        minimum_source_stability=0.8,
        objective="maximize",
    )
    minimize = build_local_regions(
        curve,
        wax,
        trace,
        minimum_source_stability=0.8,
        objective="minimize",
    )

    assert maximize.loc[0, "status"] == "direction_conflict"
    assert minimize.loc[0, "status"] == "wax_causal_candidate"


def test_generic_end_to_end_png_manifest_and_extensions(tmp_path: Path) -> None:
    config = _synthetic_config(tmp_path)
    bundle = run_analysis(config)
    assert bundle.statistics["analysis_name"] == "wax_causal_discovery"
    assert set(bundle.extension_status["status"]) == {"not_available"}
    manifest = json.loads((bundle.output_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["analysis_name"] == "wax_causal_discovery"
    assert manifest["schema_version"] == 2
    assert manifest["reproduction_scope"] == "same-input result replay"
    assert manifest["environment"]["packages"]["reportlab"] != "not-installed"
    assert manifest["environment"]["packages"]["Pillow"] != "not-installed"
    assert [(item["dataset_id"], item["task_id"]) for item in manifest["replay_bundles"]] == [
        ("unrelated_domain", "forecast_delta")
    ]
    assert manifest["input_datasets"][0]["path"] == "unrelated_observations.csv"
    assert manifest["upstream_wax_inputs"]
    for item in manifest["files"]:
        path = bundle.output_dir / item["path"]
        assert path.is_file()
        assert _sha(path) == item["sha256"]
    forbidden = {".svg", ".tif", ".tiff", ".eps"}
    assert not [path for path in bundle.output_dir.rglob("*") if path.suffix.lower() in forbidden]
    task_root = bundle.output_dir / "unrelated_domain"
    source_data = task_root / "source_data" / "forecast_delta"
    assert {path.name for path in source_data.glob("*.csv")} == {
        "candidate_trace.csv",
        "wax_persistence_summary.csv",
        "causal_effect_summary.csv",
        "dose_response_summary.csv",
    }
    figure_root = task_root / "figures" / "forecast_delta"
    assert {path.name for path in figure_root.glob("*.png")} == {
        "figure_forecast_delta_candidate_benchmark.png",
        "figure_forecast_delta_response_segment_panorama.png",
        "figure_forecast_delta_local_design_regions.png",
        "figure_forecast_delta_wax_fingerprint.png",
    }
    assert not list(task_root.glob("*.csv"))
    assert not list(task_root.glob("*.json"))
    assert not list(task_root.glob("*.yaml"))
    assert (
        config.project_root
        / "models"
        / "wax_causal_discovery"
        / "forecast_delta"
        / "replay_v1.joblib"
    ).is_file()
    resolved = yaml.safe_load(
        (bundle.output_dir / "resolved_config.yaml").read_text(encoding="utf-8")
    )
    assert not Path(resolved["output_root"]).is_absolute()
    assert not Path(resolved["datasets"][0]["path"]).is_absolute()
    reloaded = load_config(bundle.output_dir / "resolved_config.yaml")
    assert reloaded.project_root == config.project_root.resolve()
    assert reloaded.output_root == config.output_root.resolve()
    assert reloaded.datasets[0].path == config.datasets[0].path.resolve()
    pngs = list(bundle.output_dir.rglob("*.png"))
    assert pngs
    for path in pngs:
        assert path.stat().st_size > 1000
        with Image.open(path) as image:
            dpi = image.info.get("dpi", (0, 0))
            assert round(dpi[0]) == 600
            assert round(dpi[1]) == 600
    resolved_config_path = bundle.output_dir / "resolved_config.yaml"
    local_regions_figure = figure_root / "figure_forecast_delta_local_design_regions.png"
    local_regions_figure.unlink()
    assert publish_main(["--config", str(resolved_config_path)]) == 0
    assert local_regions_figure.is_file()
    core_path = source_data / "candidate_trace.csv"
    core_path.write_bytes(core_path.read_bytes() + b"\n")
    with pytest.raises(PublicationValidationError, match="core table hash"):
        publish_main(["--config", str(resolved_config_path)])
    replay_path = (
        (config.model_root or config.project_root / "models" / "wax_causal_discovery")
        / "forecast_delta"
        / "replay_v1.joblib"
    )
    with pytest.raises(ValueError, match="differs from its replay bundle"):
        write_manifest(
            bundle.output_dir,
            config,
            bundle.statistics,
            replay_paths=(replay_path,),
        )


def test_end_to_end_all_insufficient_treatments_publish_negative_report(
    tmp_path: Path,
) -> None:
    config = _synthetic_config(tmp_path)
    dataset = config.datasets[0]
    frame = pd.read_csv(dataset.path)
    frame["signal_alpha"] = np.nan
    top_index = frame.nlargest(3, "response_delta").index
    reference_index = frame.nsmallest(2, "response_delta").index
    frame.loc[top_index, "signal_alpha"] = 10.0
    frame.loc[reference_index, "signal_alpha"] = 0.0
    frame.to_csv(dataset.path, index=False)
    for threshold in config.discovery.thresholds:
        suffix = f"top_{round(threshold * 100):02d}"
        source = config.discovery.wax_output_root / "source_data" / "forecast_delta"
        pd.DataFrame(
            {
                "feature_name": ["signal_alpha"],
                "role": ["numeric"],
                "active": [True],
                "contribution_pct": [100.0],
            }
        ).to_csv(source / f"{suffix}_feature_contributions.csv", index=False)
        pd.DataFrame(
            {
                "sample_id": frame.nlargest(18, "response_delta")["record_key"],
                "feature_name": "signal_alpha",
                "raw_value": 2.0,
                "absolute_contribution_pct": 1.0,
            }
        ).to_csv(source / f"{suffix}_sample_target_beeswarm.csv", index=False)
    config = replace(config, discovery=replace(config.discovery, rank_limit=1))

    bundle = run_analysis(config)

    assert bundle.dose_response_summary.empty
    assert "feature_name" in bundle.dose_response_summary
    report = (
        bundle.output_dir / "unrelated_domain" / "forecast_delta_core_results_report_en.md"
    ).read_text(encoding="utf-8")
    assert "No supported intervention region" in report


def test_all_tasks_config_and_core_are_dataset_agnostic() -> None:
    config = load_config("configs/wax_causal_discovery/all_tasks.yaml")
    assert len([task for dataset in config.datasets for task in dataset.tasks]) == 8
    root = Path("src/wax_causal_discovery")
    source = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
    forbidden = ["ti_uts", "steel_uts", "Aging Temperature(℃)", "datasets/Ti_alloys"]
    assert not [token for token in forbidden if token in source]

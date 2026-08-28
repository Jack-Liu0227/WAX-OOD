from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from scripts.wax_causal_discovery.publish import (
    PublicationValidationError,
    main as publish_main,
)
from wax_causal_discovery import reporting
from wax_causal_discovery.config import (
    AnalysisConfig,
    DatasetSpec,
    DiscoverySpec,
    EstimatorSpec,
    TaskSpec,
    TreatmentRule,
)
from wax_causal_discovery.reporting import (
    build_report_payload,
    publish_reports,
    render_report_markdown,
)


def _config(
    tmp_path: Path,
    *,
    task_count: int = 1,
    treatment_type: str = "continuous",
    replacement_strategy: str = "reference_component",
    reference_component: str | None = None,
    objective: str = "maximize",
) -> AnalysisConfig:
    tasks = tuple(
        TaskSpec(
            task_id=f"ceramic_fracture_{index}",
            target_column="fracture_load_kN",
            label=f"Ceramic fracture {index}",
            objective=objective,
        )
        for index in range(task_count)
    )
    dataset = DatasetSpec(
        dataset_id="ceramic_trial",
        path=tmp_path / "ceramic.csv",
        sample_id_column="coupon_id",
        tasks=tasks,
        treatment_defaults=(
            TreatmentRule(
                role="formulation",
                type=treatment_type,
                replacement_strategy=replacement_strategy,
                reference_component=reference_component,
            ),
        ),
    )
    return AnalysisConfig(
        project_root=tmp_path,
        discovery=DiscoverySpec(wax_output_root=tmp_path / "wax"),
        estimator=EstimatorSpec(bootstrap_replicates=100),
        datasets=(dataset,),
        output_root=tmp_path / "reports",
        model_root=tmp_path / "models" / "wax_causal_discovery",
    )


def _write_task_inputs(
    config: AnalysisConfig,
    task: TaskSpec,
    *,
    strong_features: int,
    source_validation: str = "available",
    treatment_type: str = "continuous",
    candidate_low: float = 0.5,
    candidate_high: float = 1.0,
    baseline_value: float = 0.0,
    response_direction: str = "increasing",
) -> None:
    task_dir = config.output_root / "ceramic_trial" / "source_data" / task.task_id
    figure_dir = config.output_root / "ceramic_trial" / "figures" / task.task_id
    task_dir.mkdir(parents=True)
    figure_dir.mkdir(parents=True)
    config.output_root.mkdir(parents=True, exist_ok=True)
    (config.output_root / "resolved_config.yaml").write_text("schema: test\n", encoding="utf-8")
    (config.output_root / "manifest.json").write_text("{}\n", encoding="utf-8")
    for source_name in ("workflow.py", "plotting.py", "reporting.py"):
        source_path = config.project_root / "src" / "wax_causal_discovery" / source_name
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text("# synthetic source anchor\n", encoding="utf-8")
    model_root = config.model_root or config.project_root / "models" / "wax_causal_discovery"
    replay_path = model_root / task.task_id / "replay_v1.joblib"
    replay_path.parent.mkdir(parents=True, exist_ok=True)
    replay_path.write_bytes(b"synthetic replay")

    feature_count = max(strong_features, 1)
    features = [f"dopant_{index}_pct" for index in range(feature_count)]
    trace_rows: list[dict[str, object]] = []
    wax_rows: list[dict[str, object]] = []
    response_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for index, feature in enumerate(features):
        is_strong = index < strong_features
        trace_rows.append(
            {
                "task_id": task.task_id,
                "feature_name": feature,
                "role": "formulation",
                "selection_source": "wax",
                "selection_repeat": 0,
                "selection_score": 1.0,
            }
        )
        wax_rows.append(
            {
                "task_id": task.task_id,
                "feature_name": feature,
                "hps": 1.0 if is_strong else 0.25,
                "threshold_appearances": 4 if is_strong else 1,
                "threshold_count": 4,
                "stable_wax_candidate": is_strong,
                "status": "stable_wax_candidate" if is_strong else "weak_persistence",
                "distribution_direction": "high",
                "direction_consistency": 1.0 if is_strong else 0.25,
                "consensus_iou": 0.8 if is_strong else 0.1,
                "candidate_range_low": candidate_low,
                "candidate_range_high": candidate_high,
                "median_wax_contribution_pct": 12.5 if is_strong else 1.0,
            }
        )
        response_rows.append(
            {
                "task_id": task.task_id,
                "target_column": task.target_column,
                "feature_name": feature,
                "role": "formulation",
                "candidate_source": "wax",
                "treatment_type": treatment_type,
                "n": 40,
                "unique": 20,
                "support_low": candidate_low,
                "support_high": candidate_high,
                "identified_grid_points": 3 if is_strong else 0,
                "median_direction_stability": 1.0 if is_strong else 0.0,
                "median_source_stability": 1.0 if is_strong else 0.0,
                "source_validation": source_validation,
                "status": "supported" if is_strong else "not_identified",
                "adjustment_columns": "binder_pct",
            }
        )
        midpoint = (candidate_low + candidate_high) / 2
        for grid in (candidate_low, midpoint, candidate_high):
            curve_rows.append(
                {
                    "task_id": task.task_id,
                    "feature_name": feature,
                    "grid_value": grid,
                    "baseline_value": baseline_value,
                    "effect_from_baseline": grid * 2.0,
                    "effect_ci_low": grid * 2.0 - 0.2,
                    "effect_ci_high": grid * 2.0 + 0.2,
                    "response_status": response_direction if is_strong else "uncertain",
                    "source_validation": source_validation,
                    "direction_stability": 1.0 if is_strong else 0.0,
                    "source_direction_stability": 1.0 if is_strong else 0.0,
                    "support_n": 20,
                    "source_n": 4,
                }
            )

    pd.DataFrame(trace_rows).to_csv(task_dir / "candidate_trace.csv", index=False)
    pd.DataFrame(wax_rows).to_csv(task_dir / "wax_persistence_summary.csv", index=False)
    pd.DataFrame(response_rows).to_csv(task_dir / "causal_effect_summary.csv", index=False)
    pd.DataFrame(curve_rows).to_csv(task_dir / "dose_response_summary.csv", index=False)
    from PIL import Image

    for color_index, suffix in enumerate(
        (
        "candidate_benchmark",
        "response_segment_panorama",
        "local_design_regions",
        "wax_fingerprint",
        )
    ):
        color = (40 + 45 * color_index, 80 + 30 * color_index, 120 + 20 * color_index)
        Image.new("RGB", (2, 2), color=color).save(
            figure_dir / f"figure_{task.task_id}_{suffix}.png"
        )


def test_payload_is_derived_from_four_csvs_and_uses_negative_branch(tmp_path: Path) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=0)

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")
    chinese = render_report_markdown(payload, language="zh")

    assert payload.decision_status == "no_supported_intervention_region"
    assert payload.decision_rows == ()
    assert tuple(path.name for path in payload.figure_paths) == (
        f"figure_{task.task_id}_candidate_benchmark.png",
        f"figure_{task.task_id}_response_segment_panorama.png",
        f"figure_{task.task_id}_local_design_regions.png",
        f"figure_{task.task_id}_wax_fingerprint.png",
    )
    assert payload.response_model_n_min == 40
    assert payload.response_model_n_max == 40
    assert payload.source_gate_applied is True
    assert "No supported intervention region" in english
    assert "model-specific fitted summaries report n=40" in english
    assert "minimum-source gate was applied" in english
    assert "40 analysis records" not in english
    assert "未识别到受支持的干预区间" in chinese
    assert "Control imputation and nuisance models are fitted only" in english
    assert "full task treatment support before cross-fitting" in english
    assert "控制变量插补和干扰模型只在每个训练折内拟合" in chinese
    assert "基于完整任务的处理支持范围拟合一次" in chinese
    assert "最小来源门槛已应用" in chinese
    assert english.count("![") == 4
    assert chinese.count("![") == 4
    assert 1800 <= len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", english)) <= 2600
    assert 4000 <= len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", chinese)) <= 6000
    for anchor in (
        "candidate_trace.csv",
        "wax_persistence_summary.csv",
        "causal_effect_summary.csv",
        "dose_response_summary.csv",
        "resolved_config.yaml",
        "manifest.json",
        "workflow.py",
        "plotting.py",
        "reporting.py",
        "replay_v1.joblib",
    ):
        assert anchor in english
        assert anchor in chinese
    assert "$$" not in english
    assert "\\[" not in english
    assert "\\begin{" not in english


def test_unavailable_source_validation_never_becomes_strong_or_applies_gate(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(
        config,
        task,
        strong_features=1,
        source_validation="unavailable",
    )

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")
    chinese = render_report_markdown(payload, language="zh")

    assert payload.decision_status == "no_supported_intervention_region"
    assert payload.strong_regions == 0
    assert payload.source_gate_applied is False
    assert payload.moderate_reason_counts == (("source_validation_unavailable", 1),)
    assert "WaX-overlap regions lacking source validation" in english
    assert "1 lack source validation" in english
    assert "缺少来源验证的 WaX 重叠区间" in chinese
    assert "1 个缺少来源验证" in chinese
    assert "minimum-source gate was not applied" in english
    assert "cannot enter the strong observational tier" in english
    assert "最小来源门槛未应用" in chinese
    assert "不能进入强观察性候选层" in chinese


def test_nonempty_response_only_index_is_a_negative_alignment_result(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=1)
    wax_path = (
        config.output_root
        / dataset.dataset_id
        / "source_data"
        / task.task_id
        / "wax_persistence_summary.csv"
    )
    wax = pd.read_csv(wax_path)
    wax["candidate_range_low"] = 2.0
    wax["candidate_range_high"] = 3.0
    wax.to_csv(wax_path, index=False)

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")
    chinese = render_report_markdown(payload, language="zh")

    assert payload.decision_rows == ()
    assert payload.local_segment_count == 1
    assert payload.local_status_counts == (("causal_response_only", 1),)
    assert payload.moderate_reason_counts == (("supported_without_wax_overlap", 1),)
    assert "populated index is a negative WaX-alignment result" in english
    assert "empty index" not in english
    assert "1 retain source-validated supported responses but have no WaX overlap" in english
    assert "非空索引是 WaX 对齐的负结果" in chinese
    assert "空索引本身" not in chinese
    assert "1 个已有来源验证和受支持响应、但没有 WaX 重叠" in chinese


def test_decision_effect_change_uses_wax_overlap_endpoints(tmp_path: Path) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=1)
    wax_path = (
        config.output_root
        / dataset.dataset_id
        / "source_data"
        / task.task_id
        / "wax_persistence_summary.csv"
    )
    wax = pd.read_csv(wax_path)
    wax["candidate_range_low"] = 0.75
    wax.to_csv(wax_path, index=False)

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")

    row = payload.decision_rows[0]
    assert row.proposed_value_low == pytest.approx(0.75)
    assert row.proposed_value_high == pytest.approx(1.0)
    assert row.effect_change == pytest.approx(0.5)
    assert "increasing; change 0.5;" in english
    assert "linear interpolation on the retained curve grid" in english


def test_english_panorama_text_and_pdf_page_contract_are_not_stale(tmp_path: Path) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=0)

    english = render_report_markdown(
        build_report_payload(config, dataset, task), language="en"
    )

    assert english.count("bootstrap bands") == 1
    assert "bands come" not in english
    assert "at most ten pages" in (reporting.render_report_pdf.__doc__ or "")
    assert "advisor-ready" in (reporting.build_task_reports.__doc__ or "")
    assert "five-page" not in (reporting.render_report_pdf.__doc__ or "")


def test_minimize_objective_propagates_to_region_alignment(tmp_path: Path) -> None:
    config = _config(tmp_path, objective="minimize")
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(
        config,
        task,
        strong_features=1,
        response_direction="decreasing",
    )

    payload = build_report_payload(config, dataset, task)

    assert payload.objective == "minimize"
    assert payload.decision_status == "prioritized_intervention_regions"
    assert payload.strong_regions == 1
    assert payload.decision_rows[0].response_direction == "decreasing"


def test_composition_validation_uses_replacement_rule_and_safe_display_values(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        treatment_type="composition_substitution",
        reference_component="matrix_b_pct",
    )
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(
        config,
        task,
        strong_features=1,
        treatment_type="composition_substitution",
        candidate_low=-4.8e-8,
        candidate_high=1.0,
        baseline_value=9.0,
    )

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")
    chinese = render_report_markdown(payload, language="zh")

    assert payload.validation_plan.value_low == 0.0
    assert payload.validation_plan.model_baseline_value == 9.0
    assert payload.validation_treatment is not None
    assert payload.validation_treatment.treatment_type == "composition_substitution"
    assert payload.validation_treatment.replacement_strategy == "reference_component"
    assert payload.validation_treatment.reference_component == "matrix_b_pct"
    raw_curve = pd.read_csv(
        config.output_root
        / dataset.dataset_id
        / "source_data"
        / task.task_id
        / "dose_response_summary.csv"
    )
    assert raw_curve["grid_value"].min() < 0
    assert "-4.8e-08" not in english
    assert "replace the configured reference component `matrix_b_pct`" in english
    assert "model reference only, not a proposed experimental level" in english
    assert "在物理可行范围内固定当前调整变量" not in chinese
    assert "而不是固定其余全部成分" in chinese
    assert "替代配置的参考组分 `matrix_b_pct`" in chinese


def test_proportional_composition_rule_is_preserved_in_validation_text(
    tmp_path: Path,
) -> None:
    config = _config(
        tmp_path,
        treatment_type="composition_substitution",
        replacement_strategy="proportional_remainder",
    )
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(
        config,
        task,
        strong_features=1,
        treatment_type="composition_substitution",
    )

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")
    chinese = render_report_markdown(payload, language="zh")

    assert payload.validation_treatment is not None
    assert payload.validation_treatment.replacement_strategy == "proportional_remainder"
    assert "reducing the active remainder components proportionally" in english
    assert "按比例减少其余活跃成分" in chinese


def test_empty_candidate_and_response_tables_publish_a_negative_result(tmp_path: Path) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=0)
    task_dir = config.output_root / dataset.dataset_id / "source_data" / task.task_id
    for name in ("candidate_trace.csv", "causal_effect_summary.csv", "dose_response_summary.csv"):
        table = pd.read_csv(task_dir / name)
        table.iloc[0:0].to_csv(task_dir / name, index=False)

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")
    chinese = render_report_markdown(payload, language="zh")

    assert payload.decision_status == "no_supported_intervention_region"
    assert payload.response_model_n_min is None
    assert payload.response_model_n_max is None
    assert payload.validation_plan.feature_name is None
    assert "No response model was estimable" in english
    assert "没有可估计的响应模型" in chinese
    assert 1800 <= len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", english)) <= 2600
    assert 4000 <= len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", chinese)) <= 6000


def test_positive_payload_caps_decision_rows_at_five(tmp_path: Path) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=6)

    payload = build_report_payload(config, dataset, task)
    english = render_report_markdown(payload, language="en")
    chinese = render_report_markdown(payload, language="zh")

    assert payload.decision_status == "prioritized_intervention_regions"
    assert len(payload.decision_rows) == 5
    assert all(row.status == "wax_causal_candidate" for row in payload.decision_rows)
    assert 1800 <= len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", english)) <= 2600
    assert 4000 <= len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", chinese)) <= 6000


def test_publish_generates_three_reports_and_preserves_unknown_report_names(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=1)
    dataset_root = config.output_root / dataset.dataset_id
    stale = dataset_root / "retired_task_core_results_report_en.md"
    unrelated = dataset_root / "research_notes.md"
    stale.write_text("stale", encoding="utf-8")
    unrelated.write_text("keep", encoding="utf-8")

    result = publish_reports(config, prune_managed=True)

    expected = {
        dataset_root / f"{task.task_id}_core_results_report_en.md",
        dataset_root / f"{task.task_id}_core_results_report_en.pdf",
        dataset_root / f"{task.task_id}_core_results_report_zh.md",
    }
    assert set(result.generated) == expected
    assert stale.read_text(encoding="utf-8") == "stale"
    assert unrelated.read_text(encoding="utf-8") == "keep"
    pdf_bytes = (dataset_root / f"{task.task_id}_core_results_report_en.pdf").read_bytes()
    page_count = len(re.findall(rb"/Type\s*/Page(?!s)", pdf_bytes))
    assert 1 <= page_count <= 10

    validator = Path(".codex/skills/scientific-figure-explainer/scripts/validate_report.py")
    figure_dir = dataset_root / "figures" / task.task_id
    expected_images = [
        figure_dir / f"figure_{task.task_id}_candidate_benchmark.png",
        figure_dir / f"figure_{task.task_id}_response_segment_panorama.png",
        figure_dir / f"figure_{task.task_id}_local_design_regions.png",
        figure_dir / f"figure_{task.task_id}_wax_fingerprint.png",
    ]
    common = [item for path in expected_images for item in ("--expect-image", str(path))]
    for language in ("en", "zh"):
        report = dataset_root / f"{task.task_id}_core_results_report_{language}.md"
        command = [
            sys.executable,
            str(validator),
            str(report),
            "--mode",
            "core",
            "--language",
            language,
            *common,
        ]
        if language == "en":
            command.extend(
                ["--pdf", str(dataset_root / f"{task.task_id}_core_results_report_en.pdf")]
            )
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        assert completed.returncode == 0, completed.stdout + completed.stderr


def test_report_staging_removes_temporary_files_after_render_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=1)

    def fail_pdf(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("synthetic PDF failure")

    monkeypatch.setattr(reporting, "render_report_pdf", fail_pdf)
    with pytest.raises(RuntimeError, match="synthetic PDF failure"):
        reporting.build_task_reports(config, dataset, task)

    dataset_root = config.output_root / dataset.dataset_id
    assert list(dataset_root.rglob("*.tmp")) == []


def test_commit_restores_existing_report_when_second_replace_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "task_core_results_report_en.md"
    staged = tmp_path / ".task_core_results_report_en.md.new.tmp"
    target.write_bytes(b"old report bytes")
    staged.write_bytes(b"new report bytes")
    real_replace = reporting.os.replace
    call_count = 0

    def fail_new_report_replace(source: object, destination: object) -> None:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise PermissionError("synthetic Windows replace failure")
        real_replace(source, destination)

    monkeypatch.setattr(reporting.os, "replace", fail_new_report_replace)
    with pytest.raises(PermissionError, match="synthetic Windows replace failure"):
        reporting._commit([(staged, target)])

    assert target.read_bytes() == b"old report bytes"
    assert list(tmp_path.glob("*.tmp")) == []


def test_publish_cli_fails_closed_without_valid_provenance(tmp_path: Path) -> None:
    config = _config(tmp_path)
    dataset = config.datasets[0]
    task = dataset.tasks[0]
    _write_task_inputs(config, task, strong_features=0)
    config_path = tmp_path / "publish_config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "analysis_name: wax_causal_discovery",
                f"output_root: {config.output_root.as_posix()}",
                "dpi: 600",
                "estimator:",
                "  bootstrap_replicates: 100",
                "datasets:",
                "  - dataset_id: ceramic_trial",
                f"    path: {(tmp_path / 'ceramic.csv').as_posix()}",
                "    sample_id_column: coupon_id",
                "    tasks:",
                f"      - task_id: {task.task_id}",
                f"        target_column: {task.target_column}",
                "        label: Ceramic fracture",
            ]
        ),
        encoding="utf-8",
    )

    with pytest.raises(PublicationValidationError, match="manifest must use schema version 2"):
        publish_main(["--config", str(config_path)])

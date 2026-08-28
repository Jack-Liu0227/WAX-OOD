from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
from PIL import Image
from pypdf import PdfReader

from src.wax_causal_discovery.literature_evidence import (
    FingerprintTrend,
    MechanismHypothesis,
    PrimaryExperimentalStudy,
    SearchProvenance,
    TaskLiteratureEvidence,
)
from src.wax_causal_discovery.novel_reporting import (
    CandidateFeature,
    CoupledProcessGroup,
    ExperimentMetadata,
    NovelReportMetadata,
    ReportObjective,
    ReproductionLink,
    SupportingFigure,
    build_novel_candidate_report,
)


def _study(study_id: str = "ceramic_sintering_2024") -> PrimaryExperimentalStudy:
    return PrimaryExperimentalStudy(
        study_id=study_id,
        title="Controlled pore former and firing experiment in a model ceramic",
        authors=("A. Researcher", "B. Scientist"),
        year=2024,
        journal="Journal of Synthetic Examples",
        doi="10.1234/synthetic.2024.17",
        url="https://doi.org/10.1234/synthetic.2024.17",
        study_type="primary_experimental",
        material_system="Synthetic alpha-beta ceramic",
        experimental_evidence=(
            "Matched batches linked firing temperature with densification and flexural response."
        ),
        applicability_boundary="Only the stated powder ratio and firing atmosphere were tested.",
        verified_on="2026-08-23",
        verification_basis=("DOI metadata", "full experimental methods"),
    )


def _literature(
    task_id: str = "ceramic_density", study_id: str = "ceramic_sintering_2024"
) -> TaskLiteratureEvidence:
    return TaskLiteratureEvidence(
        task_id=task_id,
        trend_verdict="mixed",
        fingerprint_trends=(
            FingerprintTrend(
                feature_name="firing_temperature",
                direction="high",
                range_low=1250.0,
                range_high=1350.0,
                unit="degC",
            ),
        ),
        mechanism_hypotheses=(
            MechanismHypothesis(
                hypothesis=(
                    "Higher firing temperature may close connected pores until abnormal grain "
                    "growth becomes dominant."
                ),
                mediators=("open porosity", "grain-size distribution"),
                falsifiers=(
                    "Matched batches show unchanged porosity and grain size across the firing grid.",
                ),
            ),
        ),
        applicability_boundary="The atmosphere and dwell time must remain fixed.",
        study_ids=(study_id,),
        search_provenance=SearchProvenance(
            searched_on="2026-08-23",
            providers=("Crossref", "publisher page"),
            queries=("model ceramic firing density primary experiment",),
            inclusion_rule="Primary experiments measuring both processing and microstructure.",
        ),
    )


def _features() -> tuple[CandidateFeature, ...]:
    return (
        CandidateFeature("powder_alpha", "composition", "wt%", 0.0, 100.0),
        CandidateFeature("powder_beta", "composition", "wt%", 0.0, 100.0),
        CandidateFeature("pore_former", "composition", "wt%", 0.0, 15.0),
        CandidateFeature("firing_temperature", "process", "degC", 1100.0, 1400.0),
        CandidateFeature("dwell_time", "process", "h", 0.5, 6.0),
    )


def _density_objective() -> ReportObjective:
    return ReportObjective(
        task_id="ceramic_density",
        label="density",
        target_column="bulk_density",
        unit="g cm-3",
        direction="maximize",
        prediction_column="predicted_ceramic_density",
        interval_low_column="prediction_low_ceramic_density",
        interval_high_column="prediction_high_ceramic_density",
    )


def _candidates(*, pareto: bool = False) -> pd.DataFrame:
    roles = (
        ("strength-end", "knee", "ductility-end")
        if pareto
        else ("robust", "mechanism", "frontier")
    )
    frame = pd.DataFrame(
        {
            "candidate_id": ["CER-01", "CER-02", "CER-03"],
            "selection_role": roles,
            "powder_alpha": [58.0, 56.0, 54.0],
            "powder_beta": [39.0, 40.5, 42.0],
            "pore_former": [3.0, 3.5, 4.0],
            "firing_temperature": [1315.0, 1295.0, 1275.0],
            "dwell_time": [2.0, 2.5, 3.0],
            "predicted_ceramic_density": [3.42, 3.36, 3.29],
            "prediction_low_ceramic_density": [3.31, 3.24, 3.15],
            "prediction_high_ceramic_density": [3.53, 3.48, 3.43],
            "novelty_distance": [0.31, 0.44, 0.62],
            "near_duplicate_threshold": [0.05, 0.05, 0.05],
            "retained_novelty_q99": [0.50, 0.50, 0.50],
            "nearest_observed_sample_id": ["CER-A", "CER-B", "CER-C"],
            "nearest_observed_task_id": ["ceramic_density"] * 3,
            "nearest_completed_row_imputed": [False, False, True],
            "dataset_novelty_status": [
                "no_exact_or_configured_near_duplicate",
                "no_exact_or_configured_near_duplicate",
                "no_exact_or_configured_near_duplicate",
            ],
            "risk_note": [
                "Narrow model interval but firing control remains critical.",
                "Moderate model and processing uncertainty.",
                "Largest extrapolation and porosity risk.",
            ],
        }
    )
    if pareto:
        frame["predicted_ceramic_toughness"] = [4.1, 4.8, 5.2]
        frame["prediction_low_ceramic_toughness"] = [3.7, 4.4, 4.7]
        frame["prediction_high_ceramic_toughness"] = [4.5, 5.2, 5.7]
        frame["literature_novelty_status"] = "bounded_search_no_exact_or_near_match"
        frame["novelty_search_note"] = (
            "No exact or near match found in the stated sources on 2026-08-23 under the "
            "complete-vector rule."
        )
    return frame


def _experiment() -> ExperimentMetadata:
    return ExperimentMetadata(
        anchor_id="CER-ANCHOR",
        independent_units=3,
        technical_replicates=2,
        measurements=("density", "flexural response", "porosity", "grain size"),
        frozen_variables=("powder lot", "forming pressure", "firing atmosphere"),
        advancement_gate=(
            "Advance only if the independent-unit lower confidence bound exceeds the anchor by "
            "the pre-registered practical margin and no fracture-mode gate fails."
        ),
        phase_prescreen=False,
    )


def _supporting_png(path: Path) -> None:
    figure, axis = plt.subplots(figsize=(1.0, 1.0))
    axis.plot([0, 1], [0, 1])
    figure.savefig(path, format="png", dpi=100)
    plt.close(figure)


def _validation_metadata(
    *, coupled_process_groups: tuple[CoupledProcessGroup, ...] = ()
) -> NovelReportMetadata:
    return NovelReportMetadata(
        dataset_id="synthetic_ceramic",
        report_id="ceramic_density",
        title_en="Synthetic ceramic density",
        title_zh="合成陶瓷密度",
        kind="single_property",
        features=_features(),
        objectives=(_density_objective(),),
        model_scope="Synthetic constraint-validation scope.",
        sample_scope="Synthetic source rows.",
        evidence_grade="model-guided candidate",
        limitations=("Synthetic-only evidence.",),
        composition_total=100.0,
        coupled_process_groups=coupled_process_groups,
    )


def test_build_single_property_report_set_is_compact_traceable_and_600_dpi(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "reports" / "synthetic_ceramic"
    supporting_path = tmp_path / "retained" / "ceramic_fingerprint.png"
    supporting_path.parent.mkdir(parents=True)
    _supporting_png(supporting_path)
    config_path = tmp_path / "resolved_synthetic_config.yaml"
    config_path.write_text("schema_version: 1\n", encoding="utf-8")
    metadata = NovelReportMetadata(
        dataset_id="synthetic_ceramic",
        report_id="ceramic_density",
        title_en="Synthetic ceramic density",
        title_zh="合成陶瓷密度",
        kind="single_property",
        features=_features(),
        objectives=(_density_objective(),),
        model_scope="Three train-only surrogate families over five fixed seeds.",
        sample_scope="Complete, finite source rows; grouped folds where source IDs permit.",
        evidence_grade="model-guided candidate",
        limitations=(
            "The surrogate interval is calibrated on retained observations, not prospective heats.",
            "The bounded literature search cannot establish universal novelty.",
        ),
        composition_total=100.0,
        report_suffix="candidate_summary",
    )

    paths = build_novel_candidate_report(
        output_dir,
        metadata,
        _candidates(),
        (_literature(),),
        (_study(),),
        _experiment(),
        supporting_figures=(
            SupportingFigure("Retained fingerprint", "保留的指纹图", supporting_path),
        ),
        reproduction_links=(ReproductionLink("Resolved synthetic config", config_path),),
    )

    assert all(path.is_file() and path.stat().st_size > 0 for path in paths.generated)
    assert paths.english_markdown.name == "ceramic_density_candidate_summary_en.md"
    assert paths.figure_png.suffix == ".png"
    assert list(output_dir.glob("*.png")) == [paths.figure_png]
    assert not list(output_dir.glob("*.svg"))
    assert not list(output_dir.glob("*.tif"))
    assert not list(output_dir.glob("*.eps"))
    with Image.open(paths.figure_png) as image:
        horizontal, vertical = image.info["dpi"]
        assert horizontal == pytest.approx(600, abs=1)
        assert vertical == pytest.approx(600, abs=1)

    english = paths.english_markdown.read_text(encoding="utf-8")
    chinese = paths.chinese_markdown.read_text(encoding="utf-8")
    assert english.count(f"]({paths.figure_png.name})") == 1
    assert "candidate material" in english
    assert "best validated material" in english
    assert "not_audited" in english
    assert "CER-01" in english
    assert "powder_alpha | 58" in english
    assert "firing_temperature | 1315" in english
    assert "Mechanism hypothesis" in english
    assert "ABOVE q99 by 1.24x (exploratory only)" in english
    assert "高于 q99 的 1.24 倍（仅供探索）" in chinese
    assert "Mediators" in english
    assert "Falsifiers" in english
    assert "CER-ANCHOR" in english
    assert "候选材料" in chinese
    assert "最佳已验证材料" in chinese
    assert "中介量" in chinese
    assert "证伪条件" in chinese

    pdf = PdfReader(str(paths.english_pdf))
    assert len(pdf.pages) <= 5
    extracted = "\n".join(page.extract_text() or "" for page in pdf.pages)
    assert "candidate materials" in extracted
    assert "best validated material" in extracted
    assert "Complete composition vector" in extracted
    assert "CER-ANCHOR" in extracted


def test_build_pareto_report_uses_same_complete_vectors_for_both_objectives(
    tmp_path: Path,
) -> None:
    toughness = ReportObjective(
        task_id="ceramic_toughness",
        label="fracture toughness",
        target_column="fracture_toughness",
        unit="MPa m0.5",
        direction="maximize",
        prediction_column="predicted_ceramic_toughness",
        interval_low_column="prediction_low_ceramic_toughness",
        interval_high_column="prediction_high_ceramic_toughness",
    )
    metadata = NovelReportMetadata(
        dataset_id="synthetic_ceramic",
        report_id="ceramic_density_toughness",
        title_en="Synthetic ceramic density-toughness Pareto design",
        title_zh="合成陶瓷密度-韧性 Pareto 设计",
        kind="pareto",
        features=_features(),
        objectives=(_density_objective(), toughness),
        model_scope="Paired objectives predicted for each identical complete vector.",
        sample_scope="Rows with both targets measured on the same material units.",
        evidence_grade="robust paired-objective candidate",
        limitations=("Robust non-dominance is model-local and awaits paired experiments.",),
        composition_total=100.0,
    )
    toughness_study = _study("ceramic_toughness_2024")
    toughness_literature = _literature("ceramic_toughness", toughness_study.study_id)

    paths = build_novel_candidate_report(
        tmp_path / "pareto",
        metadata,
        _candidates(pareto=True),
        (_literature(), toughness_literature),
        (_study(), toughness_study),
        _experiment(),
    )

    english = paths.english_markdown.read_text(encoding="utf-8")
    assert "strength end" in english
    assert "standardized knee" in english
    assert "ductility end" in english
    assert "density: 3.42" in english
    assert "fracture toughness: 4.1" in english
    assert "same independent units" in english
    assert paths.figure_png.name == (
        "figure_ceramic_density_toughness_candidates.png"
    )
    assert len(PdfReader(str(paths.english_pdf)).pages) <= 5


def test_report_rejects_incomplete_vectors_and_unsafe_supporting_formats(
    tmp_path: Path,
) -> None:
    metadata = NovelReportMetadata(
        dataset_id="synthetic_ceramic",
        report_id="ceramic_density",
        title_en="Synthetic ceramic density",
        title_zh="合成陶瓷密度",
        kind="single_property",
        features=_features(),
        objectives=(_density_objective(),),
        model_scope="Synthetic test scope.",
        sample_scope="Synthetic source rows.",
        evidence_grade="model-guided candidate",
        limitations=("Synthetic-only evidence.",),
        composition_total=100.0,
    )
    incomplete = _candidates().drop(columns="dwell_time")
    with pytest.raises(ValueError, match="dwell_time"):
        build_novel_candidate_report(
            tmp_path / "incomplete",
            metadata,
            incomplete,
            (_literature(),),
            (_study(),),
            _experiment(),
        )

    svg = tmp_path / "unsupported.svg"
    svg.write_text("<svg/>", encoding="utf-8")
    with pytest.raises(ValueError, match="must be PNG"):
        build_novel_candidate_report(
            tmp_path / "unsupported",
            metadata,
            _candidates(),
            (_literature(),),
            (_study(),),
            _experiment(),
            supporting_figures=(SupportingFigure("bad", "错误", svg),),
        )


@pytest.mark.parametrize(
    ("column", "invalid_value", "expected_message"),
    (
        ("powder_alpha", -0.1, "powder_alpha.*outside"),
        ("firing_temperature", 1400.1, "firing_temperature.*outside"),
    ),
)
def test_report_rejects_negative_composition_and_feature_values_outside_bounds(
    tmp_path: Path,
    column: str,
    invalid_value: float,
    expected_message: str,
) -> None:
    candidates = _candidates()
    candidates.loc[0, column] = invalid_value

    with pytest.raises(ValueError, match=expected_message):
        build_novel_candidate_report(
            tmp_path / column,
            _validation_metadata(),
            candidates,
            (_literature(),),
            (_study(),),
            _experiment(),
        )


def test_report_rejects_marginally_valid_but_unobserved_coupled_process_tuple(
    tmp_path: Path,
) -> None:
    coupled_group = CoupledProcessGroup(
        name="firing_schedule",
        feature_names=("firing_temperature", "dwell_time"),
        observed_coupled_tuples=((1315.0, 2.0), (1295.0, 2.5), (1275.0, 3.0)),
    )
    candidates = _candidates()
    candidates.loc[0, "dwell_time"] = 2.5

    with pytest.raises(ValueError, match="coupled process tuple is not observed.*firing_schedule"):
        build_novel_candidate_report(
            tmp_path / "decoupled",
            _validation_metadata(coupled_process_groups=(coupled_group,)),
            candidates,
            (_literature(),),
            (_study(),),
            _experiment(),
        )


def test_metadata_rejects_non_process_members_and_overlapping_coupled_groups() -> None:
    composition_group = CoupledProcessGroup(
        name="invalid_composition_coupling",
        feature_names=("powder_alpha", "dwell_time"),
        observed_coupled_tuples=((58.0, 2.0),),
    )
    with pytest.raises(ValueError, match="non-process features"):
        _validation_metadata(coupled_process_groups=(composition_group,))

    first = CoupledProcessGroup(
        name="first_schedule",
        feature_names=("firing_temperature", "dwell_time"),
        observed_coupled_tuples=((1315.0, 2.0),),
    )
    second = CoupledProcessGroup(
        name="second_schedule",
        feature_names=("dwell_time", "firing_temperature"),
        observed_coupled_tuples=((2.0, 1315.0),),
    )
    with pytest.raises(ValueError, match="must not overlap"):
        _validation_metadata(coupled_process_groups=(first, second))

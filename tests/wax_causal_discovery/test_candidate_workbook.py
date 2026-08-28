from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from openpyxl import load_workbook

from scripts.wax_causal_discovery.export_candidate_workbook import main as export_main
from wax_causal_discovery.candidate_workbook import (
    CandidateWorkbookDataset,
    CandidateWorkbookTask,
    build_candidate_workbook,
)


SOURCE_COLUMNS = [
    "schema_version",
    "design_scope",
    "dataset_id",
    "report_id",
    "task_ids",
    "candidate_id",
    "proposal_id",
    "selection_role",
    "lifecycle_status",
    "predictions_json",
    "composition_json",
    "process_json",
]


def _write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def _polymer_fixture(tmp_path: Path) -> tuple[Path, CandidateWorkbookDataset, dict[str, str]]:
    source_path = tmp_path / "polymer.csv"
    _write_csv(
        source_path,
        [{"Sample": "p0", "A(wt%)": "50", "B(wt%)": "50", "Strength": "4"}],
        ["Sample", "A(wt%)", "B(wt%)", "Strength"],
    )
    dataset = CandidateWorkbookDataset(
        dataset_id="polymer",
        source_path=source_path,
        sheet_name="Polymer",
        sample_id_column="Sample",
        tasks=(CandidateWorkbookTask("polymer_strength", "Strength", "maximize"),),
    )
    row = {
        "schema_version": "2",
        "design_scope": "single_property",
        "dataset_id": "polymer",
        "report_id": "polymer_strength",
        "task_ids": json.dumps(["polymer_strength"]),
        "candidate_id": "polymer-01",
        "proposal_id": "proposal-01",
        "selection_role": "robust",
        "lifecycle_status": "candidate_material",
        "predictions_json": json.dumps(
            [
                {
                    "task_id": "polymer_strength",
                    "target_column": "Strength",
                    "objective": "maximize",
                    "prediction": 5.0,
                    "interval_low": 4.0,
                    "interval_high": 6.0,
                    "uncertainty": 1.0,
                }
            ]
        ),
        "composition_json": json.dumps({"A(wt%)": 40.0, "B(wt%)": 60.0}),
        "process_json": "{}",
    }
    return source_path, dataset, row


def test_build_candidate_workbook_preserves_source_schema_for_unrelated_dataset(
    tmp_path: Path,
) -> None:
    original_path = tmp_path / "ceramic.csv"
    original_columns = [
        "Specimen",
        "Citation",
        "Clay(at%)",
        "Silica(at%)",
        "Firing Temperature(C)",
        "Hardness(GPa)",
        "Porosity(%)",
    ]
    _write_csv(
        original_path,
        [
            {
                "Specimen": "observed-1",
                "Citation": "example",
                "Clay(at%)": "55",
                "Silica(at%)": "45",
                "Firing Temperature(C)": "1200",
                "Hardness(GPa)": "6",
                "Porosity(%)": "8",
            }
        ],
        original_columns,
    )
    candidate_path = tmp_path / "synthetic_candidates.csv"
    _write_csv(
        candidate_path,
        [
            {
                "schema_version": "2",
                "design_scope": "single_property",
                "dataset_id": "ceramic_demo",
                "report_id": "hardness_demo",
                "task_ids": json.dumps(["ceramic_hardness"]),
                "candidate_id": "ceramic-candidate-01",
                "proposal_id": "proposal-7",
                "selection_role": "robust",
                "lifecycle_status": "candidate_material",
                "predictions_json": json.dumps(
                    [
                        {
                            "task_id": "ceramic_hardness",
                            "target_column": "Hardness(GPa)",
                            "objective": "maximize",
                            "prediction": 7.25,
                            "interval_low": 6.8,
                            "interval_high": 7.7,
                            "uncertainty": 0.45,
                        }
                    ]
                ),
                "composition_json": json.dumps(
                    {"Clay(at%)": 60.0, "Silica(at%)": 40.0}
                ),
                "process_json": json.dumps({"Firing Temperature(C)": 1280.0}),
            }
        ],
        SOURCE_COLUMNS,
    )
    output_path = tmp_path / "candidates.xlsx"
    dataset = CandidateWorkbookDataset(
        dataset_id="ceramic_demo",
        source_path=original_path,
        sheet_name="Ceramic Demo",
        sample_id_column="Specimen",
        tasks=(
            CandidateWorkbookTask(
                task_id="ceramic_hardness",
                target_column="Hardness(GPa)",
                objective="maximize",
            ),
            CandidateWorkbookTask(
                task_id="ceramic_porosity",
                target_column="Porosity(%)",
                objective="minimize",
            ),
        ),
    )

    result = build_candidate_workbook(
        candidate_paths=(candidate_path,),
        datasets=(dataset,),
        output_path=output_path,
    )

    assert result == output_path
    workbook = load_workbook(output_path, data_only=False)
    assert workbook.sheetnames == ["Ceramic Demo"]
    sheet = workbook["Ceramic Demo"]
    headers = [cell.value for cell in sheet[1]]
    assert headers[: len(original_columns)] == original_columns
    row = dict(zip(headers, (cell.value for cell in sheet[2]), strict=True))
    assert row["Specimen"] == "ceramic-candidate-01"
    assert row["Citation"] is None
    assert row["Clay(at%)"] == 60.0
    assert row["Silica(at%)"] == 40.0
    assert row["Firing Temperature(C)"] == 1280.0
    assert row["Hardness(GPa)"] == 7.25
    assert row["Porosity(%)"] is None
    assert row["Material_Name"] == "ceramic-candidate-01"
    assert row["Validation_Status"] == "predicted_unvalidated"
    assert row["Composition_Sum(%)"] == 100.0
    assert row["Source_Candidate_File"] == "synthetic_candidates.csv"
    assert row["Hardness(GPa)_Prediction_Low"] == 6.8
    assert row["Hardness(GPa)_Prediction_High"] == 7.7
    assert row["Hardness(GPa)_Prediction_Uncertainty"] == 0.45
    assert row["Porosity(%)_Prediction_Low"] is None
    assert sheet.freeze_panes == "A2"
    assert sheet.auto_filter.ref == sheet.dimensions


def test_default_cli_exports_all_real_candidates_with_expected_sheet_contract(
    tmp_path: Path,
) -> None:
    output_path = tmp_path / "wax_candidate_results.xlsx"

    exit_code = export_main(["--output", str(output_path)])

    assert exit_code == 0
    workbook = load_workbook(output_path, data_only=False)
    assert workbook.sheetnames == [
        "HEA",
        "Steel",
        "Matbench Steel",
        "Titanium",
        "Aluminum",
    ]
    assert {sheet.title: sheet.max_row - 1 for sheet in workbook.worksheets} == {
        "HEA": 9,
        "Steel": 9,
        "Matbench Steel": 3,
        "Titanium": 9,
        "Aluminum": 3,
    }

    expected_sources = {
        "HEA": Path("datasets/HEA_data/hea.csv"),
        "Steel": Path("datasets/Steel/steel.csv"),
        "Matbench Steel": Path("datasets/matbench_convert/matbench_steels_ood.csv"),
        "Titanium": Path("datasets/Ti_alloys/titanium.csv"),
        "Aluminum": Path("datasets/Al_Alloys/aluminum.csv"),
    }
    candidate_ids: list[str] = []
    for sheet_name, source_path in expected_sources.items():
        with source_path.open("r", encoding="utf-8-sig", newline="") as handle:
            original_header = next(csv.reader(handle))
        sheet = workbook[sheet_name]
        headers = [cell.value for cell in sheet[1]]
        assert headers[: len(original_header)] == original_header
        id_index = original_header.index("ID") + 1
        candidate_ids.extend(
            str(sheet.cell(row=row, column=id_index).value)
            for row in range(2, sheet.max_row + 1)
        )
        sum_index = headers.index("Composition_Sum(%)") + 1
        for row in range(2, sheet.max_row + 1):
            assert abs(float(sheet.cell(row=row, column=sum_index).value) - 100.0) <= 0.01
    assert len(candidate_ids) == 33
    assert len(candidate_ids) == len(set(candidate_ids))

    matbench = workbook["Matbench Steel"]
    headers = [cell.value for cell in matbench[1]]
    values = dict(zip(headers, (cell.value for cell in matbench[2]), strict=True))
    assert values["ID"] == "matbench_steel_ys-robust-01"
    assert values["composition"].startswith("Al0.00780161295641")
    assert values["N(at%)"] == 0.0
    assert values["W(at%)"] == 0.0
    assert values["yield strength"] == 2499.392948402229
    assert values["yield strength_Prediction_Low"] == 2268.694070254276
    assert values["Validation_Status"] == "predicted_unvalidated"


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("bad_sum", "composition sum"),
        ("unknown_feature", "absent from the source schema"),
        ("target_mismatch", "prediction target mismatch"),
        ("invalid_interval", "low <= prediction <= high"),
        ("nonfinite", "must be finite"),
        ("invalid_json", "invalid JSON"),
    ],
)
def test_invalid_candidate_fails_without_creating_partial_workbook(
    tmp_path: Path,
    mutation: str,
    message: str,
) -> None:
    _, dataset, row = _polymer_fixture(tmp_path)
    if mutation == "bad_sum":
        row["composition_json"] = json.dumps({"A(wt%)": 30.0, "B(wt%)": 60.0})
    elif mutation == "unknown_feature":
        row["process_json"] = json.dumps({"Unlisted temperature": 100.0})
    elif mutation == "invalid_json":
        row["composition_json"] = "{bad"
    else:
        prediction = json.loads(row["predictions_json"])[0]
        if mutation == "target_mismatch":
            prediction["target_column"] = "Wrong target"
        elif mutation == "invalid_interval":
            prediction["interval_low"] = 5.5
        elif mutation == "nonfinite":
            prediction["prediction"] = "NaN"
        row["predictions_json"] = json.dumps([prediction])
    candidates_path = tmp_path / "invalid_candidates.csv"
    _write_csv(candidates_path, [row], SOURCE_COLUMNS)
    output_path = tmp_path / "must_not_exist.xlsx"

    with pytest.raises(ValueError, match=message):
        build_candidate_workbook(
            candidate_paths=(candidates_path,),
            datasets=(dataset,),
            output_path=output_path,
        )

    assert not output_path.exists()
    assert not list(tmp_path.glob("*.tmp.xlsx"))


def test_duplicate_candidate_id_across_sources_is_rejected(tmp_path: Path) -> None:
    _, dataset, row = _polymer_fixture(tmp_path)
    first_path = tmp_path / "first.csv"
    second_path = tmp_path / "second.csv"
    _write_csv(first_path, [row], SOURCE_COLUMNS)
    _write_csv(second_path, [row], SOURCE_COLUMNS)

    with pytest.raises(ValueError, match="duplicate candidate_id"):
        build_candidate_workbook(
            candidate_paths=(first_path, second_path),
            datasets=(dataset,),
            output_path=tmp_path / "duplicate.xlsx",
        )

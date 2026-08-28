"""Validated, dataset-agnostic export of material candidates to an Excel workbook."""

from __future__ import annotations

import csv
import json
import math
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

_COMPOSITION_COLUMN = re.compile(r"^(?P<element>.+)\((?:at|wt)%\)$")
_INVALID_SHEET_CHARACTERS = re.compile(r"[\\/*?:\[\]]")
_REQUIRED_CANDIDATE_COLUMNS = frozenset(
    {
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
    }
)
_SHARING_COLUMNS = (
    "Material_Name",
    "Proposal_ID",
    "Design_Scope",
    "Task_IDs",
    "Selection_Role",
    "Lifecycle_Status",
    "Validation_Status",
    "Composition_Sum(%)",
    "Source_Candidate_File",
)


@dataclass(frozen=True)
class CandidateWorkbookTask:
    """A target exposed in one candidate-workbook sheet."""

    task_id: str
    target_column: str
    objective: str


@dataclass(frozen=True)
class CandidateWorkbookDataset:
    """Dataset schema and display metadata supplied by the calling workflow."""

    dataset_id: str
    source_path: Path
    sheet_name: str
    sample_id_column: str
    tasks: tuple[CandidateWorkbookTask, ...]
    composition_string_column: str | None = None


@dataclass(frozen=True)
class _Candidate:
    source_path: Path
    source_row: int
    values: Mapping[str, str]
    task_ids: tuple[str, ...]
    predictions: tuple[Mapping[str, Any], ...]
    composition: Mapping[str, float]
    process: Mapping[str, float]


def _read_header(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"source dataset does not exist: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"source dataset has no header: {path}") from exc
    if not header or any(not column for column in header):
        raise ValueError(f"source dataset contains an empty header: {path}")
    if len(header) != len(set(header)):
        raise ValueError(f"source dataset headers must be unique: {path}")
    return header


def _parse_json(
    raw: str,
    *,
    path: Path,
    row_number: int,
    field: str,
    expected_type: type,
) -> Any:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}:{row_number} has invalid JSON in {field}: {exc}") from exc
    if not isinstance(value, expected_type):
        raise ValueError(
            f"{path}:{row_number} field {field} must decode to {expected_type.__name__}"
        )
    return value


def _finite_number(value: Any, *, context: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be a finite number, not a boolean")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must be a finite number: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{context} must be finite: {value!r}")
    return number


def _numeric_mapping(
    raw: Mapping[str, Any], *, path: Path, row_number: int, field: str
) -> dict[str, float]:
    result: dict[str, float] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"{path}:{row_number} field {field} contains an invalid key")
        result[key] = _finite_number(
            value,
            context=f"{path}:{row_number} {field}[{key!r}]",
        )
    return result


def _load_candidates(paths: Sequence[Path]) -> list[_Candidate]:
    candidates: list[_Candidate] = []
    seen_candidate_ids: dict[str, tuple[Path, int]] = {}
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"candidate source does not exist: {path}")
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = reader.fieldnames or []
            missing = sorted(_REQUIRED_CANDIDATE_COLUMNS.difference(columns))
            if missing:
                raise ValueError(f"candidate source {path} is missing columns: {', '.join(missing)}")
            for row_number, values in enumerate(reader, start=2):
                candidate_id = values["candidate_id"].strip()
                if not candidate_id:
                    raise ValueError(f"{path}:{row_number} has an empty candidate_id")
                if candidate_id in seen_candidate_ids:
                    prior_path, prior_row = seen_candidate_ids[candidate_id]
                    raise ValueError(
                        f"duplicate candidate_id {candidate_id!r} at {path}:{row_number}; "
                        f"first seen at {prior_path}:{prior_row}"
                    )
                seen_candidate_ids[candidate_id] = (path, row_number)
                task_ids_raw = _parse_json(
                    values["task_ids"],
                    path=path,
                    row_number=row_number,
                    field="task_ids",
                    expected_type=list,
                )
                if not task_ids_raw or any(not isinstance(item, str) or not item for item in task_ids_raw):
                    raise ValueError(f"{path}:{row_number} task_ids must contain non-empty strings")
                predictions_raw = _parse_json(
                    values["predictions_json"],
                    path=path,
                    row_number=row_number,
                    field="predictions_json",
                    expected_type=list,
                )
                if not predictions_raw or any(not isinstance(item, dict) for item in predictions_raw):
                    raise ValueError(f"{path}:{row_number} predictions_json must contain objects")
                composition_raw = _parse_json(
                    values["composition_json"],
                    path=path,
                    row_number=row_number,
                    field="composition_json",
                    expected_type=dict,
                )
                process_raw = _parse_json(
                    values["process_json"],
                    path=path,
                    row_number=row_number,
                    field="process_json",
                    expected_type=dict,
                )
                candidates.append(
                    _Candidate(
                        source_path=path,
                        source_row=row_number,
                        values=values,
                        task_ids=tuple(task_ids_raw),
                        predictions=tuple(predictions_raw),
                        composition=_numeric_mapping(
                            composition_raw,
                            path=path,
                            row_number=row_number,
                            field="composition_json",
                        ),
                        process=_numeric_mapping(
                            process_raw,
                            path=path,
                            row_number=row_number,
                            field="process_json",
                        ),
                    )
                )
    if not candidates:
        raise ValueError("candidate sources contain no rows")
    return candidates


def _validate_dataset_specs(
    datasets: Sequence[CandidateWorkbookDataset],
) -> dict[str, list[str]]:
    if not datasets:
        raise ValueError("at least one dataset specification is required")
    dataset_ids = [dataset.dataset_id for dataset in datasets]
    if len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("candidate workbook dataset_id values must be unique")
    sheet_names = [dataset.sheet_name for dataset in datasets]
    if len(sheet_names) != len(set(sheet_names)):
        raise ValueError("candidate workbook sheet names must be unique")
    for sheet_name in sheet_names:
        if not sheet_name or len(sheet_name) > 31 or _INVALID_SHEET_CHARACTERS.search(sheet_name):
            raise ValueError(f"invalid Excel sheet name: {sheet_name!r}")

    headers: dict[str, list[str]] = {}
    all_task_ids: set[str] = set()
    for dataset in datasets:
        header = _read_header(dataset.source_path)
        if dataset.sample_id_column not in header:
            raise ValueError(
                f"sample ID column {dataset.sample_id_column!r} is absent from {dataset.source_path}"
            )
        if not dataset.tasks:
            raise ValueError(f"dataset {dataset.dataset_id!r} has no workbook tasks")
        for task in dataset.tasks:
            if task.task_id in all_task_ids:
                raise ValueError(f"task_id values must be unique: {task.task_id!r}")
            all_task_ids.add(task.task_id)
            if task.target_column not in header:
                raise ValueError(
                    f"target column {task.target_column!r} is absent from {dataset.source_path}"
                )
            if task.objective not in {"maximize", "minimize"}:
                raise ValueError(f"invalid task objective for {task.task_id!r}: {task.objective!r}")
        if dataset.composition_string_column and dataset.composition_string_column not in header:
            raise ValueError(
                f"composition string column {dataset.composition_string_column!r} "
                f"is absent from {dataset.source_path}"
            )
        headers[dataset.dataset_id] = header
    return headers


def _prediction_columns(tasks: Iterable[CandidateWorkbookTask]) -> list[str]:
    return [
        f"{task.target_column}_{suffix}"
        for task in tasks
        for suffix in ("Prediction_Low", "Prediction_High", "Prediction_Uncertainty")
    ]


def _formula_from_composition(
    composition_columns: Sequence[str], composition: Mapping[str, float]
) -> str:
    tokens: list[str] = []
    for column in composition_columns:
        value = composition.get(column, 0.0)
        if value == 0:
            continue
        match = _COMPOSITION_COLUMN.fullmatch(column)
        if match is None:  # pragma: no cover - protected by caller
            continue
        tokens.append(f"{match.group('element')}{value / 100.0:.12g}")
    return "".join(tokens)


def _candidate_row(
    candidate: _Candidate,
    dataset: CandidateWorkbookDataset,
    original_header: Sequence[str],
    *,
    composition_tolerance: float,
) -> list[Any]:
    context = f"{candidate.source_path}:{candidate.source_row}"
    original_columns = set(original_header)
    unknown_features = sorted(
        (set(candidate.composition) | set(candidate.process)).difference(original_columns)
    )
    if unknown_features:
        raise ValueError(
            f"{context} candidate {candidate.values['candidate_id']!r} contains feature keys "
            f"absent from the source schema: {', '.join(unknown_features)}"
        )

    composition_columns = [
        column for column in original_header if _COMPOSITION_COLUMN.fullmatch(column)
    ]
    noncomposition_keys = sorted(set(candidate.composition).difference(composition_columns))
    if noncomposition_keys:
        raise ValueError(
            f"{context} composition_json contains non-composition columns: "
            + ", ".join(noncomposition_keys)
        )
    composition_sum = math.fsum(candidate.composition.values())
    deviation = abs(composition_sum - 100.0)
    if deviation > composition_tolerance:
        raise ValueError(
            f"{context} candidate {candidate.values['candidate_id']!r} composition sum is "
            f"{composition_sum:.12g}% (deviation {deviation:.12g} percentage points; "
            f"tolerance {composition_tolerance})"
        )

    task_by_id = {task.task_id: task for task in dataset.tasks}
    unknown_task_ids = sorted(set(candidate.task_ids).difference(task_by_id))
    if unknown_task_ids:
        raise ValueError(f"{context} contains unknown task_ids: {', '.join(unknown_task_ids)}")
    if len(candidate.task_ids) != len(set(candidate.task_ids)):
        raise ValueError(f"{context} task_ids contains duplicates")

    predictions: dict[str, Mapping[str, Any]] = {}
    required_prediction_fields = {
        "task_id",
        "target_column",
        "objective",
        "prediction",
        "interval_low",
        "interval_high",
        "uncertainty",
    }
    for prediction in candidate.predictions:
        missing = sorted(required_prediction_fields.difference(prediction))
        if missing:
            raise ValueError(f"{context} prediction is missing fields: {', '.join(missing)}")
        task_id = prediction["task_id"]
        if not isinstance(task_id, str) or task_id not in task_by_id:
            raise ValueError(f"{context} prediction contains unknown task_id: {task_id!r}")
        if task_id in predictions:
            raise ValueError(f"{context} has duplicate predictions for task_id {task_id!r}")
        task = task_by_id[task_id]
        if prediction["target_column"] != task.target_column:
            raise ValueError(
                f"{context} prediction target mismatch for {task_id!r}: "
                f"{prediction['target_column']!r} != {task.target_column!r}"
            )
        if prediction["objective"] != task.objective:
            raise ValueError(
                f"{context} prediction objective mismatch for {task_id!r}: "
                f"{prediction['objective']!r} != {task.objective!r}"
            )
        point = _finite_number(prediction["prediction"], context=f"{context} prediction")
        low = _finite_number(prediction["interval_low"], context=f"{context} interval_low")
        high = _finite_number(prediction["interval_high"], context=f"{context} interval_high")
        uncertainty = _finite_number(
            prediction["uncertainty"], context=f"{context} uncertainty"
        )
        if not low <= point <= high:
            raise ValueError(
                f"{context} interval must satisfy low <= prediction <= high for {task_id!r}"
            )
        if uncertainty < 0:
            raise ValueError(f"{context} uncertainty must be nonnegative for {task_id!r}")
        predictions[task_id] = {
            **prediction,
            "prediction": point,
            "interval_low": low,
            "interval_high": high,
            "uncertainty": uncertainty,
        }
    if set(predictions) != set(candidate.task_ids):
        raise ValueError(
            f"{context} task_ids and predictions_json task IDs must match exactly"
        )

    row_by_column: dict[str, Any] = {column: None for column in original_header}
    row_by_column[dataset.sample_id_column] = candidate.values["candidate_id"]
    for column in composition_columns:
        row_by_column[column] = candidate.composition.get(column, 0.0)
    row_by_column.update(candidate.process)
    for task_id, prediction in predictions.items():
        row_by_column[task_by_id[task_id].target_column] = prediction["prediction"]
    if dataset.composition_string_column:
        row_by_column[dataset.composition_string_column] = _formula_from_composition(
            composition_columns, candidate.composition
        )

    sharing: dict[str, Any] = {
        "Material_Name": candidate.values["candidate_id"],
        "Proposal_ID": candidate.values["proposal_id"],
        "Design_Scope": candidate.values["design_scope"],
        "Task_IDs": ";".join(candidate.task_ids),
        "Selection_Role": candidate.values["selection_role"],
        "Lifecycle_Status": candidate.values["lifecycle_status"],
        "Validation_Status": "predicted_unvalidated",
        "Composition_Sum(%)": composition_sum,
        "Source_Candidate_File": candidate.source_path.name,
    }
    for task in dataset.tasks:
        prediction = predictions.get(task.task_id)
        sharing[f"{task.target_column}_Prediction_Low"] = (
            None if prediction is None else prediction["interval_low"]
        )
        sharing[f"{task.target_column}_Prediction_High"] = (
            None if prediction is None else prediction["interval_high"]
        )
        sharing[f"{task.target_column}_Prediction_Uncertainty"] = (
            None if prediction is None else prediction["uncertainty"]
        )
    return [row_by_column[column] for column in original_header] + [
        sharing[column]
        for column in (*_SHARING_COLUMNS, *_prediction_columns(dataset.tasks))
    ]


def _style_sheet(sheet: Any, original_header_length: int) -> None:
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    sheet.sheet_view.showGridLines = False
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.fitToWidth = 1
    sheet.page_setup.fitToHeight = 0
    sheet.sheet_properties.pageSetUpPr.fitToPage = True
    header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    original_fill = PatternFill(fill_type="solid", fgColor="D9EAF7")
    for cell in sheet[1]:
        cell.font = Font(name="Arial", bold=True, color="FFFFFF")
        cell.fill = header_fill if cell.column <= original_header_length else original_fill
        if cell.column > original_header_length:
            cell.font = Font(name="Arial", bold=True, color="1F1F1F")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    sheet.row_dimensions[1].height = 36
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            cell.font = Font(name="Arial")
            if isinstance(cell.value, float):
                cell.number_format = "0.##########"
    headers = [cell.value for cell in sheet[1]]
    for index, header in enumerate(headers, start=1):
        values = [str(header)] + [
            str(sheet.cell(row=row, column=index).value or "")
            for row in range(2, sheet.max_row + 1)
        ]
        width = min(max(max(len(value) for value in values) + 2, 10), 32)
        sheet.column_dimensions[get_column_letter(index)].width = width
        if header == "Composition_Sum(%)":
            for cell in sheet.iter_cols(
                min_col=index, max_col=index, min_row=2, max_row=sheet.max_row
            ):
                for item in cell:
                    item.number_format = "0.0000"


def _validate_saved_workbook(path: Path, expected_sheets: Sequence[str]) -> None:
    workbook = load_workbook(path, read_only=True, data_only=False)
    try:
        if workbook.sheetnames != list(expected_sheets):
            raise ValueError(
                f"saved workbook sheet order mismatch: {workbook.sheetnames!r}"
            )
        for sheet in workbook.worksheets:
            if sheet.max_row < 2 or sheet.max_column < 1:
                raise ValueError(f"saved workbook sheet {sheet.title!r} contains no candidates")
    finally:
        workbook.close()


def build_candidate_workbook(
    *,
    candidate_paths: Sequence[str | Path],
    datasets: Sequence[CandidateWorkbookDataset],
    output_path: str | Path,
    composition_tolerance: float = 0.01,
) -> Path:
    """Build one validated workbook while preserving each dataset's original header prefix."""

    if composition_tolerance < 0 or not math.isfinite(composition_tolerance):
        raise ValueError("composition_tolerance must be finite and nonnegative")
    resolved_candidate_paths = tuple(Path(path).resolve() for path in candidate_paths)
    final_path = Path(output_path)
    headers = _validate_dataset_specs(datasets)
    candidates = _load_candidates(resolved_candidate_paths)
    dataset_by_id = {dataset.dataset_id: dataset for dataset in datasets}
    grouped: dict[str, list[_Candidate]] = {dataset.dataset_id: [] for dataset in datasets}
    for candidate in candidates:
        dataset_id = candidate.values["dataset_id"]
        if dataset_id not in dataset_by_id:
            raise ValueError(
                f"{candidate.source_path}:{candidate.source_row} contains unknown dataset_id "
                f"{dataset_id!r}"
            )
        grouped[dataset_id].append(candidate)
    empty_datasets = [dataset_id for dataset_id, rows in grouped.items() if not rows]
    if empty_datasets:
        raise ValueError(
            "candidate sources contain no rows for configured datasets: "
            + ", ".join(empty_datasets)
        )

    workbook = Workbook()
    workbook.remove(workbook.active)
    for dataset in datasets:
        original_header = headers[dataset.dataset_id]
        appended_header = [*_SHARING_COLUMNS, *_prediction_columns(dataset.tasks)]
        combined_header = [*original_header, *appended_header]
        if len(combined_header) != len(set(combined_header)):
            raise ValueError(
                f"dataset {dataset.dataset_id!r} has duplicate original/appended workbook columns"
            )
        sheet = workbook.create_sheet(dataset.sheet_name)
        sheet.append(combined_header)
        for candidate in grouped[dataset.dataset_id]:
            sheet.append(
                _candidate_row(
                    candidate,
                    dataset,
                    original_header,
                    composition_tolerance=composition_tolerance,
                )
            )
        _style_sheet(sheet, len(original_header))

    final_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = final_path.with_name(
        f".{final_path.stem}.{uuid.uuid4().hex}.tmp.xlsx"
    )
    try:
        workbook.save(temporary_path)
        workbook.close()
        _validate_saved_workbook(temporary_path, [dataset.sheet_name for dataset in datasets])
        os.replace(temporary_path, final_path)
    finally:
        workbook.close()
        temporary_path.unlink(missing_ok=True)
    return final_path

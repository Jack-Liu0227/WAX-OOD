from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterable

import numpy as np
import pandas as pd

from .splits import SplitJob


TRADITIONAL_MODELS = {"catboost", "lightgbm", "mlp", "sklearn_rf", "xgboost"}
BERT_MODELS = {"scibert", "matscibert", "steelbert"}
TABPFN_MODELS = {"tabpfn25p_numeric", "tabpfn25p_text"}
SUPPORTED_MODELS = tuple(
    sorted(
        TRADITIONAL_MODELS
        | BERT_MODELS
        | TABPFN_MODELS
        | {"llmprop", "fewshot_gpt54"}
    )
)


def _canonical_rank(model: str, path: str) -> int | None:
    normalized = path.replace("\\", "/")
    name = PurePosixPath(normalized).name
    lowered = normalized.lower()
    if "/optuna_trials/" in lowered or "/trial_" in lowered:
        return None
    if model in TRADITIONAL_MODELS or model == "llmprop":
        return 0 if name == "test_predictions.csv" else None
    if model in BERT_MODELS:
        if name == "best_model_all_predictions.csv":
            return 0
        if name == "closest_to_mean_predictions_all_predictions.csv":
            return 1
        return None
    if model in TABPFN_MODELS:
        return 0 if name == "all_predictions.csv" and "/predictions/" in lowered else None
    if model == "fewshot_gpt54":
        return 0 if name == "predictions.csv" and "/gpt-5.4/" in lowered else None
    return None


@dataclass(frozen=True, slots=True)
class PredictionCandidate:
    mode: str
    model: str
    scenario: str
    path: Path
    relative_path: str
    rank: int


class PredictionCatalog:
    def __init__(self, candidates: Iterable[PredictionCandidate]) -> None:
        self.candidates = tuple(candidates)

    @classmethod
    def from_index(
        cls,
        index_path: str | Path,
        *,
        ood_root: str | Path,
        models: Iterable[str] | None = None,
    ) -> "PredictionCatalog":
        selected = set(models) if models else set(SUPPORTED_MODELS)
        unknown = sorted(selected.difference(SUPPORTED_MODELS))
        if unknown:
            raise ValueError(f"unsupported models: {unknown}")
        root = Path(ood_root)
        candidates: list[PredictionCandidate] = []
        with Path(index_path).open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                model = str(row["model"])
                if model not in selected:
                    continue
                relative = str(row["path"])
                rank = _canonical_rank(model, relative)
                if rank is None:
                    continue
                path = (root / Path(relative)).resolve()
                if not path.is_file():
                    continue
                candidates.append(
                    PredictionCandidate(
                        mode=str(row["mode"]),
                        model=model,
                        scenario=str(row["scenario"]),
                        path=path,
                        relative_path=relative,
                        rank=rank,
                    )
                )
        return cls(candidates)

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(sorted({candidate.model for candidate in self.candidates}))

    def candidates_for(self, job: SplitJob, model: str) -> list[PredictionCandidate]:
        matching = [
            candidate
            for candidate in self.candidates
            if candidate.mode == job.mode
            and candidate.model == model
            and candidate.scenario == job.scenario
            and _path_matches_job(candidate.relative_path, job)
        ]
        if not matching:
            return []
        best_rank = min(candidate.rank for candidate in matching)
        return [candidate for candidate in matching if candidate.rank == best_rank]


def _normalize_component(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _target_short(target: str) -> str:
    normalized = _normalize_component(target)
    return {
        "utsmpa": "uts",
        "ysmpa": "ys",
        "el": "el",
        "yieldstrength": "ys",
    }.get(normalized, normalized)


def _alloy_short(alloy: str) -> str:
    normalized = _normalize_component(alloy)
    return "matbench_steel" if normalized == "matbenchsteels" else normalized


def _fewshot_experiment_slug(job: SplitJob) -> str:
    scenario = job.scenario.removesuffix("_k5")
    if job.mode == "hybrid_ood":
        strategy = f"hybrid_extrapolation_{scenario}"
    else:
        strategy = scenario
    return f"{_alloy_short(job.alloy)}_{_target_short(job.target)}_{strategy}".lower()


def _path_matches_job(path: str, job: SplitJob) -> bool:
    normalized_path = path.replace("\\", "/")
    raw_parts = PurePosixPath(normalized_path).parts
    parts = [_normalize_component(part) for part in raw_parts]
    fold_matches = [
        int(match.group(1))
        for part in raw_parts
        if (match := re.fullmatch(r"fold[_-]?(\d+)", part, flags=re.IGNORECASE))
    ]
    if job.fold_index is None:
        if fold_matches:
            return False
    elif not fold_matches or fold_matches[0] != job.fold_index:
        return False

    if "fewshot_gpt54" in normalized_path:
        return _fewshot_experiment_slug(job) in (part.lower() for part in raw_parts)

    dataset = _normalize_component(job.dataset)
    target = _normalize_component(job.target)
    if dataset not in parts or target not in parts:
        return False
    alloy_aliases = {_normalize_component(job.alloy)}
    if job.alloy == "HEA":
        alloy_aliases.add("heahalf")
    return any(alias in parts for alias in alloy_aliases)


def normalize_sample_id(value: object) -> str:
    if pd.isna(value):
        raise ValueError("sample ID contains a missing value")
    text = str(value).strip()
    try:
        numeric = float(text)
    except ValueError:
        return text
    if np.isfinite(numeric) and numeric.is_integer():
        return str(int(numeric))
    return text


def _column_by_pattern(columns: Iterable[str], patterns: tuple[str, ...]) -> str | None:
    for column in columns:
        normalized = str(column).strip().lower()
        if any(re.search(pattern, normalized) for pattern in patterns):
            return str(column)
    return None


def normalize_prediction_frame(
    frame: pd.DataFrame,
    target: str,
    *,
    sample_ids_by_test_index: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    columns = [str(column) for column in frame.columns]
    id_column = next((column for column in columns if column.strip().lower() == "id"), None)
    if id_column is None:
        id_column = _column_by_pattern(columns, (r"^sample[_ ]?id$",))
    true_column = _column_by_pattern(
        columns,
        (r"_actual$", r"^true_", r"_true$", r"^actual_"),
    )
    predicted_column = _column_by_pattern(
        columns,
        (r"_predicted$", r"^pred_", r"_prediction$", r"^prediction$"),
    )
    test_index_column = next(
        (column for column in columns if column.strip().lower() == "__test_index__"),
        None,
    )
    if (
        (id_column is None and (test_index_column is None or sample_ids_by_test_index is None))
        or true_column is None
        or predicted_column is None
    ):
        raise ValueError(
            "prediction file must contain sample ID, actual/true, and predicted columns; "
            f"got {columns}"
        )

    set_column = next(
        (column for column in columns if column.strip().lower() in {"set", "dataset"}),
        None,
    )
    selected = frame
    if set_column is not None:
        labels = frame[set_column].astype(str).str.strip().str.lower()
        test_mask = labels.str.contains("test") & ~labels.str.contains("train")
        if test_mask.any():
            selected = frame.loc[test_mask]

    if id_column is not None:
        sample_ids = selected[id_column].map(normalize_sample_id)
    else:
        test_indices = pd.to_numeric(selected[test_index_column], errors="coerce")
        if test_indices.isna().any() or not np.equal(test_indices, np.floor(test_indices)).all():
            raise ValueError("prediction file contains invalid __test_index__ values")
        integer_indices = test_indices.astype(int)
        if integer_indices.duplicated().any() or not integer_indices.between(
            0, len(sample_ids_by_test_index) - 1
        ).all():
            raise ValueError("prediction file contains duplicate or out-of-range __test_index__ values")
        sample_ids = integer_indices.map(lambda index: sample_ids_by_test_index[index])

    output = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "y_true": pd.to_numeric(selected[true_column], errors="coerce"),
            "y_pred": pd.to_numeric(selected[predicted_column], errors="coerce"),
        }
    )
    if output[["y_true", "y_pred"]].isna().any().any():
        raise ValueError("prediction file contains non-numeric actual or predicted values")
    if output["sample_id"].duplicated().any():
        duplicates = output.loc[output["sample_id"].duplicated(), "sample_id"].tolist()
        raise ValueError(f"prediction file contains duplicate sample IDs: {duplicates[:5]}")
    return output.reset_index(drop=True)


def _split_ids_and_targets(job: SplitJob, test_frame: pd.DataFrame) -> pd.DataFrame:
    if "ID" not in test_frame.columns:
        raise ValueError(f"split test file has no ID column: {job.test_path}")
    output = pd.DataFrame(
        {
            "sample_id": test_frame["ID"].map(normalize_sample_id),
            "split_y_true": pd.to_numeric(test_frame[job.target], errors="coerce"),
        }
    )
    if output["sample_id"].duplicated().any():
        raise ValueError(f"split test file contains duplicate IDs: {job.test_path}")
    return output


def load_aligned_predictions(
    job: SplitJob,
    model: str,
    catalog: PredictionCatalog,
    test_frame: pd.DataFrame,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-6,
) -> tuple[pd.DataFrame, PredictionCandidate]:
    """Find the unique final prediction artifact that exactly matches a split job."""

    expected = _split_ids_and_targets(job, test_frame)
    expected_ids = set(expected["sample_id"])
    valid: list[tuple[pd.DataFrame, PredictionCandidate]] = []
    errors: list[str] = []
    for candidate in catalog.candidates_for(job, model):
        try:
            normalized = normalize_prediction_frame(
                pd.read_csv(candidate.path),
                job.target,
                sample_ids_by_test_index=tuple(expected["sample_id"]),
            )
            if set(normalized["sample_id"]) != expected_ids:
                raise ValueError(
                    f"ID set differs: expected {len(expected_ids)}, got {len(normalized)}"
                )
            aligned = expected.merge(normalized, on="sample_id", validate="one_to_one")
            if not np.allclose(
                aligned["split_y_true"], aligned["y_true"], rtol=rtol, atol=atol
            ):
                maximum = float(
                    np.max(np.abs(aligned["split_y_true"] - aligned["y_true"]))
                )
                raise ValueError(f"actual targets differ; max abs difference={maximum:g}")
            valid.append((aligned.drop(columns="split_y_true"), candidate))
        except (OSError, ValueError, pd.errors.ParserError) as exc:
            errors.append(f"{candidate.relative_path}: {exc}")

    if not valid:
        detail = "; ".join(errors[:3]) if errors else "no canonical candidate paths"
        raise FileNotFoundError(f"no aligned predictions for {model} and {job.key}: {detail}")
    if len(valid) > 1:
        paths = [candidate.relative_path for _, candidate in valid]
        raise ValueError(f"multiple aligned prediction files for {model} and {job.key}: {paths}")
    return valid[0]

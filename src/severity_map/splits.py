"""Pure-OOD split discovery for the severity map."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from .config import EXCLUDED_TASKS, method_for, task_id_for


@dataclass(frozen=True, slots=True)
class SeveritySplit:
    """One pure-OOD train/test pair with everything needed to compute Wx and Wy."""

    manifest_path: Path
    alloy: str
    dataset: str
    target: str
    strategy: str
    method_short: str
    task_id: str
    fold: str
    train_path: Path
    test_path: Path
    feature_columns: tuple[str, ...]
    representation_id: str = "native"
    representation_kind: str = "native"
    embedding_model: str | None = None
    trace_features_path: Path | None = None
    trace_projection_path: Path | None = None
    data_path: Path | None = None

    @property
    def task_key(self) -> str:
        return f"{self.alloy}__{self.dataset}__{self.target}"

    @property
    def key(self) -> str:
        return f"{self.task_key}__{self.strategy}__{self.fold}"


def _dataset_name(data_file: str) -> str:
    name = Path(data_file).stem
    for suffix in (
        "_Processed_cleaned",
        "_with_ID",
        "_withID",
        "_cleaned",
        "_processed",
        "_Processed",
    ):
        name = name.replace(suffix, "")
    return name


def _resolve_path(raw: str, *, project_root: Path, manifest_path: Path, fallback_dir: Path) -> Path:
    stored = Path(raw)
    candidates = (
        [stored]
        if stored.is_absolute()
        else [project_root / stored, manifest_path.parent / stored, fallback_dir / stored.name]
    )
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"cannot resolve split artifact {raw!r} from {manifest_path}")


def _resolve_optional_path(
    raw: str | None,
    *,
    project_root: Path,
    manifest_path: Path,
    fallback_dir: Path,
) -> Path | None:
    if not raw:
        return None
    stored = Path(raw)
    candidates = (
        [stored]
        if stored.is_absolute()
        else [project_root / stored, manifest_path.parent / stored, fallback_dir / stored.name]
    )
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved.is_file():
            return resolved
    return None


def _resolve_optional_dir(
    raw: str | None,
    *,
    project_root: Path,
    manifest_path: Path,
    fallback_dir: Path,
) -> Path | None:
    if not raw:
        return None
    stored = Path(raw)
    candidates = (
        [stored]
        if stored.is_absolute()
        else [project_root / stored, manifest_path.parent / stored, fallback_dir / stored.name]
    )
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved.is_dir():
            return resolved
    return None


def _feature_columns(
    entry: dict[str, Any],
    *,
    manifest_path: Path,
    project_root: Path,
    fallback_dir: Path,
) -> tuple[str, ...]:
    summary = entry.get("split_summary", {})
    columns = tuple(str(value) for value in summary.get("x_space_feature_columns", []))
    if columns:
        return columns
    summary_path = _resolve_path(
        str(entry["summary_file"]),
        project_root=project_root,
        manifest_path=manifest_path,
        fallback_dir=fallback_dir,
    )
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    columns = tuple(str(value) for value in payload.get("x_space_feature_columns", []))
    if not columns:
        raise ValueError(f"split manifest has no X-space feature columns: {manifest_path}")
    return columns


def discover_splits(
    splits_root: str | Path,
    *,
    project_root: str | Path,
    tasks: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
) -> list[SeveritySplit]:
    """Collect every pure-OOD fold under ``splits_root`` as a severity split.

    Hybrid strategies are skipped: the severity map is defined against the pure
    RandCV baseline.
    """

    root = Path(splits_root)
    project = Path(project_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"split root does not exist: {root}")
    selected_tasks = {str(value) for value in tasks} if tasks else None
    selected_methods = {str(value) for value in methods} if methods else None

    required = {"alloy_type", "data_file", "target_column", "split_strategy", "is_multi_fold"}
    splits: list[SeveritySplit] = []
    for manifest_path in sorted(root.rglob("split_manifest.json")):
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not required.issubset(payload):
            continue
        strategy = str(payload["split_strategy"])
        if strategy.startswith("hybrid_extrapolation_"):
            continue
        try:
            method_short = method_for(strategy)
            task_id = (
                str(payload["task_id"])
                if payload.get("task_id")
                else task_id_for(str(payload["alloy_type"]), str(payload["target_column"]))
            )
        except ValueError:
            continue
        if task_id in EXCLUDED_TASKS:
            continue
        if selected_tasks is not None and task_id not in selected_tasks:
            continue
        if selected_methods is not None and method_short not in selected_methods:
            continue

        resolved_manifest = manifest_path.resolve()
        if bool(payload["is_multi_fold"]):
            entries = [(f"fold_{int(entry['fold_index'])}", entry) for entry in payload.get("folds", [])]
        else:
            entries = [("single", payload["split"])]
        for fold, entry in entries:
            fallback = resolved_manifest.parent / "split_data"
            if fold != "single":
                fallback = resolved_manifest.parent / "folds" / fold / "split_data"
            trace_dir = _resolve_optional_dir(
                str(entry.get("trace_dir", "")),
                project_root=project,
                manifest_path=resolved_manifest,
                fallback_dir=fallback,
            )
            trace_features = None if trace_dir is None else trace_dir / "x_space_features.parquet"
            if trace_features is not None and not trace_features.is_file():
                trace_features = None
            trace_projection = None if trace_dir is None else trace_dir / "projection_2d.csv"
            if trace_projection is not None and not trace_projection.is_file():
                trace_projection = None
            data_path = _resolve_optional_path(
                str(payload.get("data_file", "")),
                project_root=project,
                manifest_path=resolved_manifest,
                fallback_dir=fallback,
            )
            splits.append(
                SeveritySplit(
                    manifest_path=resolved_manifest,
                    alloy=str(payload["alloy_type"]),
                    dataset=_dataset_name(str(payload["data_file"])),
                    target=str(payload["target_column"]),
                    strategy=strategy,
                    method_short=method_short,
                    task_id=task_id,
                    fold=fold,
                    train_path=_resolve_path(
                        str(entry["train_file"]),
                        project_root=project,
                        manifest_path=resolved_manifest,
                        fallback_dir=fallback,
                    ),
                    test_path=_resolve_path(
                        str(entry["test_file"]),
                        project_root=project,
                        manifest_path=resolved_manifest,
                        fallback_dir=fallback,
                    ),
                    feature_columns=_feature_columns(
                        entry,
                        manifest_path=resolved_manifest,
                        project_root=project,
                        fallback_dir=fallback,
                    ),
                    representation_id=str(payload.get("representation_id", "native")),
                    representation_kind=str(payload.get("representation_kind", "native")),
                    embedding_model=(
                        None
                        if payload.get("embedding_model") in (None, "")
                        else str(payload.get("embedding_model"))
                    ),
                    trace_features_path=trace_features,
                    trace_projection_path=trace_projection,
                    data_path=data_path,
                )
            )

    if not splits:
        raise ValueError("no pure-OOD splits matched the requested filters")
    return sorted(splits, key=lambda split: split.key)


def load_frames(split: SeveritySplit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read train/test CSVs, joining external representation features when needed."""

    train = pd.read_csv(split.train_path)
    test = pd.read_csv(split.test_path)
    missing_features = [
        column
        for column in split.feature_columns
        if column not in train.columns or column not in test.columns
    ]
    if missing_features:
        if split.trace_features_path is None or not split.trace_features_path.is_file():
            raise KeyError(f"{split.key} is missing required external features: {missing_features}")
        features = pd.read_parquet(split.trace_features_path)
        missing_artifact = [column for column in split.feature_columns if column not in features.columns]
        if missing_artifact:
            raise KeyError(
                f"{split.key} feature artifact is missing columns: {missing_artifact}"
            )
        keys = [key for key in ("ID", "__source_index__", "__row_id__") if key in features.columns]
        key = next(
            (
                candidate
                for candidate in keys
                if candidate in train.columns and candidate in test.columns
            ),
            None,
        )
        if key is None:
            raise KeyError(
                f"{split.key} cannot align external features; shared ID/source-index key is absent"
            )
        lookup = features.loc[:, [key, *split.feature_columns]].copy()
        if lookup[key].duplicated().any():
            raise ValueError(f"{split.key} external feature artifact has duplicate {key} values")
        train = train.merge(lookup, on=key, how="left", validate="one_to_one")
        test = test.merge(lookup, on=key, how="left", validate="one_to_one")
    missing = sorted(
        {
            column
            for column in (*split.feature_columns, split.target)
            if column not in train.columns or column not in test.columns
        }
    )
    if missing:
        raise KeyError(f"{split.key} is missing required columns: {missing}")
    return train, test

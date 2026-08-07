from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def _safe_part(value: object) -> str:
    text = str(value).strip()
    for character in '<>:"/\\|?*':
        text = text.replace(character, "_")
    return text.strip(". ") or "unnamed"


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


def _resolve_path(
    raw_path: str,
    *,
    project_root: Path,
    manifest_path: Path,
    fallback_dir: Path,
) -> Path:
    stored = Path(raw_path)
    candidates = (
        [stored]
        if stored.is_absolute()
        else [
            project_root / stored,
            manifest_path.parent / stored,
            fallback_dir / stored.name,
        ]
    )
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"cannot resolve split artifact {raw_path!r} from {manifest_path}")


def prediction_scenario(mode: str, strategy: str) -> str:
    if mode == "hybrid_ood":
        return strategy.removeprefix("hybrid_extrapolation_")
    if strategy in {"target_extrapolation", "random_cv_baseline"}:
        return strategy
    return f"{strategy}_k5"


@dataclass(frozen=True, slots=True)
class SplitJob:
    manifest_path: Path
    mode: str
    alloy: str
    dataset: str
    target: str
    strategy: str
    scenario: str
    fold_index: int | None
    train_path: Path
    test_path: Path
    feature_columns: tuple[str, ...]
    feature_roles: dict[str, str]
    train_identity: dict[str, Any]
    test_identity: dict[str, Any]
    test_subsets: dict[str, str]

    @property
    def key(self) -> str:
        fold = "single" if self.fold_index is None else f"fold_{self.fold_index}"
        return "/".join(
            _safe_part(value)
            for value in (self.mode, self.alloy, self.dataset, self.target, self.strategy, fold)
        )

    @property
    def strategy_aliases(self) -> set[str]:
        aliases = {self.strategy, self.scenario, self.scenario.removesuffix("_k5")}
        if self.mode == "hybrid_ood":
            aliases.add(self.strategy.removeprefix("hybrid_extrapolation_"))
        return aliases


def _subset_map(entry: dict[str, Any]) -> dict[str, str]:
    output: dict[str, str] = {}
    for subset_name, identity in entry.get("test_set_identities", {}).items():
        for sample_id in identity.get("ids", []):
            key = str(sample_id)
            previous = output.get(key)
            if previous is not None and previous != str(subset_name):
                raise ValueError(f"sample ID {key} appears in multiple hybrid test subsets")
            output[key] = str(subset_name)
    return output


def _entry_to_job(
    payload: dict[str, Any],
    entry: dict[str, Any],
    *,
    manifest_path: Path,
    project_root: Path,
    fold_index: int | None,
) -> SplitJob:
    strategy = str(payload["split_strategy"])
    mode = "hybrid_ood" if strategy.startswith("hybrid_extrapolation_") else "pure_ood"
    fallback = manifest_path.parent / "split_data"
    if fold_index is not None:
        fallback = manifest_path.parent / "folds" / f"fold_{fold_index}" / "split_data"
    summary = entry.get("split_summary", {})
    features = tuple(str(value) for value in summary.get("x_space_feature_columns", []))
    if not features:
        summary_path = _resolve_path(
            str(entry["summary_file"]),
            project_root=project_root,
            manifest_path=manifest_path,
            fallback_dir=fallback,
        )
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        features = tuple(str(value) for value in summary.get("x_space_feature_columns", []))
    if not features:
        raise ValueError(f"split manifest has no X-space feature columns: {manifest_path}")
    roles = {
        str(key): str(value) for key, value in summary.get("x_space_feature_roles", {}).items()
    }
    unknown = [feature for feature in features if feature not in roles]
    if unknown:
        raise ValueError(f"split manifest has no feature roles for {unknown}: {manifest_path}")

    return SplitJob(
        manifest_path=manifest_path,
        mode=mode,
        alloy=str(payload["alloy_type"]),
        dataset=_dataset_name(str(payload["data_file"])),
        target=str(payload["target_column"]),
        strategy=strategy,
        scenario=prediction_scenario(mode, strategy),
        fold_index=fold_index,
        train_path=_resolve_path(
            str(entry["train_file"]),
            project_root=project_root,
            manifest_path=manifest_path,
            fallback_dir=fallback,
        ),
        test_path=_resolve_path(
            str(entry.get("combined_test_file", entry["test_file"])),
            project_root=project_root,
            manifest_path=manifest_path,
            fallback_dir=fallback,
        ),
        feature_columns=features,
        feature_roles=roles,
        train_identity=dict(entry.get("train_identity", {})),
        test_identity=dict(entry.get("test_identity", {})),
        test_subsets=_subset_map(entry),
    )


def _selected(value: str, requested: set[str] | None) -> bool:
    return requested is None or value in requested


def discover_split_jobs(
    splits_root: str | Path,
    *,
    project_root: str | Path,
    modes: Iterable[str] | None = None,
    alloys: Iterable[str] | None = None,
    targets: Iterable[str] | None = None,
    strategies: Iterable[str] | None = None,
    folds: Iterable[int] | None = None,
) -> list[SplitJob]:
    """Discover top-level split manifests and expand their folds into jobs."""

    root = Path(splits_root)
    project = Path(project_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"split root does not exist: {root}")
    selected_modes = set(modes) if modes else None
    selected_alloys = set(alloys) if alloys else None
    selected_alloy_tokens = (
        {str(value).casefold() for value in selected_alloys} if selected_alloys else None
    )
    selected_targets = set(targets) if targets else None
    selected_strategies = set(strategies) if strategies else None
    selected_folds = {int(value) for value in folds} if folds else None

    jobs: list[SplitJob] = []
    required = {"alloy_type", "data_file", "target_column", "split_strategy", "is_multi_fold"}
    for manifest_path in sorted(root.rglob("split_manifest.json")):
        if selected_alloy_tokens is not None:
            relative_parts = manifest_path.relative_to(root).parts
            if relative_parts and relative_parts[0].casefold() not in selected_alloy_tokens:
                continue
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not required.issubset(payload):
            continue
        strategy = str(payload["split_strategy"])
        mode = "hybrid_ood" if strategy.startswith("hybrid_extrapolation_") else "pure_ood"
        if not (
            _selected(mode, selected_modes)
            and _selected(str(payload["alloy_type"]), selected_alloys)
            and _selected(str(payload["target_column"]), selected_targets)
        ):
            continue

        entries: list[tuple[int | None, dict[str, Any]]]
        if bool(payload["is_multi_fold"]):
            entries = [(int(entry["fold_index"]), entry) for entry in payload.get("folds", [])]
        else:
            entries = [(None, payload["split"])]
        for fold_index, entry in entries:
            if selected_folds is not None and fold_index not in selected_folds:
                continue
            job = _entry_to_job(
                payload,
                entry,
                manifest_path=manifest_path.resolve(),
                project_root=project,
                fold_index=fold_index,
            )
            if selected_strategies is not None and job.strategy_aliases.isdisjoint(
                selected_strategies
            ):
                continue
            jobs.append(job)

    if not jobs:
        raise ValueError("no split jobs matched the requested filters")
    return sorted(jobs, key=lambda job: job.key)


def load_split_frames(job: SplitJob) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(job.train_path)
    test = pd.read_csv(job.test_path)
    missing = [
        column
        for column in (*job.feature_columns, job.target)
        if column not in train.columns or column not in test.columns
    ]
    if missing:
        raise KeyError(f"split files are missing required columns: {sorted(set(missing))}")
    return train, test

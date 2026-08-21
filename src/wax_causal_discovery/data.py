"""Dataset loading, feature-role resolution, and scientific validation."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DatasetSpec, DiscoverySpec, TaskSpec, TreatmentRule


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_sample_id(value: object) -> str:
    if pd.isna(value):
        raise ValueError("sample identity contains a missing value")
    text = str(value).strip()
    try:
        numeric = float(text)
    except (TypeError, ValueError):
        return text
    return str(int(numeric)) if np.isfinite(numeric) and numeric.is_integer() else text


def load_dataset(spec: DatasetSpec) -> pd.DataFrame:
    if not spec.path.is_file():
        raise FileNotFoundError(spec.path)
    frame = pd.read_csv(spec.path)
    required = {spec.sample_id_column, *(task.target_column for task in spec.tasks)}
    if spec.source_column:
        required.add(spec.source_column)
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise KeyError(f"dataset {spec.dataset_id} is missing columns: {missing}")
    frame = frame.copy()
    frame["__sample_id__"] = frame[spec.sample_id_column].map(normalize_sample_id)
    if frame["__sample_id__"].duplicated().any():
        raise ValueError(f"dataset {spec.dataset_id} has duplicate normalized sample IDs")
    if spec.source_column:
        if frame[spec.source_column].isna().any():
            raise ValueError(f"source column {spec.source_column} contains missing values")
        frame["__source_id__"] = frame[spec.source_column].astype(str).str.strip()
    else:
        frame["__source_id__"] = ""
    return frame


def threshold_paths(discovery: DiscoverySpec, task_id: str, threshold: float) -> tuple[Path, Path]:
    suffix = f"top_{round(threshold * 100):02d}"
    root = discovery.wax_output_root / "source_data" / task_id
    return root / f"{suffix}_feature_contributions.csv", root / f"{suffix}_sample_target_beeswarm.csv"


def load_feature_roles(discovery: DiscoverySpec, task_id: str) -> dict[str, str]:
    roles: dict[str, str] = {}
    for threshold in discovery.thresholds:
        contribution_path, _ = threshold_paths(discovery, task_id, threshold)
        if not contribution_path.is_file():
            raise FileNotFoundError(contribution_path)
        table = pd.read_csv(contribution_path)
        required = {"feature_name", "role"}
        if not required.issubset(table.columns):
            raise KeyError(f"{contribution_path} is missing {sorted(required - set(table.columns))}")
        for row in table.loc[:, ["feature_name", "role"]].drop_duplicates().itertuples(index=False):
            feature, role = str(row.feature_name), str(row.role)
            if feature in roles and roles[feature] != role:
                raise ValueError(f"feature role changed across thresholds: {feature}")
            roles[feature] = role
    return roles


def task_frame(frame: pd.DataFrame, task: TaskSpec, roles: dict[str, str]) -> pd.DataFrame:
    features = [feature for feature in roles if feature in frame.columns]
    if not features:
        raise ValueError(f"task {task.task_id} has no WaX features in the raw dataset")
    current = frame.loc[:, ["__sample_id__", "__source_id__", task.target_column, *features]].copy()
    current[task.target_column] = pd.to_numeric(current[task.target_column], errors="coerce")
    for feature in features:
        current[feature] = pd.to_numeric(current[feature], errors="coerce")
    current = current.dropna(subset=[task.target_column]).reset_index(drop=True)
    if len(current) < 20:
        raise ValueError(f"task {task.task_id} has fewer than 20 outcome samples")
    return current


def resolve_treatment_rule(spec: DatasetSpec, feature: str, role: str) -> TreatmentRule:
    for rule in spec.treatment_overrides:
        if rule.feature == feature:
            return rule
    matching = [rule for rule in spec.treatment_defaults if rule.role == role]
    if len(matching) != 1:
        raise ValueError(
            f"dataset {spec.dataset_id} needs exactly one treatment rule for {feature!r} role {role!r}"
        )
    rule = matching[0]
    return TreatmentRule(
        feature=feature,
        role=role,
        type=rule.type,
        threshold=rule.threshold,
        positive_only=rule.positive_only,
        shared_presence_group=rule.shared_presence_group,
        reference_component=rule.reference_component,
        replacement_strategy=rule.replacement_strategy,
        adjustment_columns=rule.adjustment_columns,
        adjustment_strategy=rule.adjustment_strategy,
    )

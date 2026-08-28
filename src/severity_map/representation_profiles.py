"""Dataset-agnostic fold normalization and representation-profile composition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

FOLD_KEY_COLUMNS: tuple[str, ...] = ("task_id", "method_short", "fold")
_REQUIRED_DISTANCE_COLUMNS: tuple[str, ...] = (
    *FOLD_KEY_COLUMNS,
    "space",
    "split_w",
    "test_n",
)
_METHOD_ORDER: tuple[str, ...] = (
    "RandCV",
    "Extra.",
    "LOCO",
    "SX-sgl",
    "SX-cls",
    "SY-sgl",
    "SY-cls",
)


@dataclass(frozen=True, slots=True)
class RepresentationProfileSpec:
    """Select one representation for every task in a named analysis profile."""

    profile_id: str
    task_representations: Mapping[str, str]
    task_order: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.profile_id.strip():
            raise ValueError("profile_id must not be blank")
        if not self.task_representations:
            raise ValueError("task_representations must not be empty")
        if any(
            not str(task).strip() or not str(value).strip()
            for task, value in self.task_representations.items()
        ):
            raise ValueError("task and representation IDs must not be blank")
        if self.task_order and set(self.task_order) != set(self.task_representations):
            raise ValueError("task_order must contain every configured task exactly once")


def _require_columns(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} is missing columns: {missing}")


def _metadata_columns(frame: pd.DataFrame) -> list[str]:
    candidates = (
        "task_key",
        "alloy",
        "dataset",
        "target",
        "strategy",
        "representation_kind",
        "embedding_model",
    )
    return [column for column in candidates if column in frame.columns]


def build_fold_severity_table(
    split_distances: pd.DataFrame,
    *,
    baseline_method: str = "RandCV",
) -> pd.DataFrame:
    """Return one raw-scale ``Rx``/``Ry`` row per split environment.

    X and Y rows are paired exactly by task, method, fold, and representation.
    The denominator is the ``test_n``-weighted RandCV mean within the same task
    and representation. No protocol folds are aggregated in the returned table.
    """

    _require_columns(split_distances, _REQUIRED_DISTANCE_COLUMNS, "split distances")
    frame = split_distances.copy()
    if "representation_id" not in frame:
        frame["representation_id"] = "native"
    if "representation_kind" not in frame:
        frame["representation_kind"] = frame["representation_id"]
    if "embedding_model" not in frame:
        frame["embedding_model"] = "none"
    frame["embedding_model"] = frame["embedding_model"].fillna("none").replace("", "none")
    if "status" in frame:
        failed = frame[~frame["status"].astype(str).eq("ok")]
        if not failed.empty:
            keys = (
                failed.loc[:, list(FOLD_KEY_COLUMNS)]
                .astype(str)
                .agg("/".join, axis=1)
                .tolist()
            )
            raise ValueError(f"split distances contain failed rows: {keys[:5]}")
    for column in ("split_w", "test_n"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "train_n" in frame:
        frame["train_n"] = pd.to_numeric(frame["train_n"], errors="coerce")
    numeric_columns = ["split_w", "test_n", *( ["train_n"] if "train_n" in frame else [])]
    numeric = frame.loc[:, numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("split distances contain non-finite distances or sample counts")
    if (frame["split_w"] < 0).any() or (frame["test_n"] <= 0).any():
        raise ValueError("split distances must be non-negative and test_n must be positive")
    if "train_n" in frame and (frame["train_n"] <= 0).any():
        raise ValueError("train_n must be positive")
    spaces = set(frame["space"].astype(str))
    if not spaces.issubset({"X-space", "Y-space"}) or not spaces:
        raise ValueError("fold profiles support only X-space and Y-space rows")

    keys = [*FOLD_KEY_COLUMNS, "representation_id"]
    metadata = _metadata_columns(frame)
    if frame.duplicated([*keys, "space"]).any():
        raise ValueError("split distances contain duplicate fold-space rows")
    counts = frame.groupby(keys, dropna=False).size()
    if counts.empty or not counts.eq(2).all():
        raise ValueError("every fold must contain exactly one X-space and one Y-space row")
    for column in metadata:
        inconsistent = frame.groupby(keys, dropna=False)[column].nunique(dropna=False).gt(1)
        if inconsistent.any():
            raise ValueError(f"fold metadata differs between X/Y rows: {column}")

    value_columns = ["split_w", "test_n", *( ["train_n"] if "train_n" in frame else [])]
    wide = frame.pivot(index=keys, columns="space", values=value_columns)
    wide.columns = [
        f"{metric}_{'x' if space == 'X-space' else 'y'}" for metric, space in wide.columns
    ]
    wide = wide.reset_index().rename(columns={"split_w_x": "Wx", "split_w_y": "Wy"})
    if not np.array_equal(wide["test_n_x"].to_numpy(), wide["test_n_y"].to_numpy()):
        raise ValueError("paired X/Y fold rows must have identical test_n")
    wide = wide.rename(columns={"test_n_x": "test_n"}).drop(columns="test_n_y")
    if "train_n_x" in wide:
        if not np.array_equal(wide["train_n_x"].to_numpy(), wide["train_n_y"].to_numpy()):
            raise ValueError("paired X/Y fold rows must have identical train_n")
        wide = wide.rename(columns={"train_n_x": "train_n"}).drop(columns="train_n_y")

    metadata_frame = frame.loc[:, [*keys, *metadata]].drop_duplicates(keys)
    wide = wide.merge(metadata_frame, on=keys, validate="one_to_one")
    baseline = wide[wide["method_short"].astype(str).eq(baseline_method)]
    expected = wide.loc[:, ["task_id", "representation_id"]].drop_duplicates()
    observed = baseline.loc[:, ["task_id", "representation_id"]].drop_duplicates()
    if set(map(tuple, observed.to_numpy())) != set(map(tuple, expected.to_numpy())):
        raise ValueError(f"every task/representation requires a {baseline_method} baseline")

    references: list[dict[str, object]] = []
    for (task_id, representation_id), group in baseline.groupby(
        ["task_id", "representation_id"], sort=False, dropna=False
    ):
        weights = group["test_n"].to_numpy(dtype=float)
        references.append(
            {
                "task_id": task_id,
                "representation_id": representation_id,
                "Wx_random": float(np.average(group["Wx"], weights=weights)),
                "Wy_random": float(np.average(group["Wy"], weights=weights)),
                "randcv_fold_count": int(group["fold"].nunique()),
            }
        )
    result = wide.merge(
        pd.DataFrame.from_records(references),
        on=["task_id", "representation_id"],
        validate="many_to_one",
    )
    if (result[["Wx_random", "Wy_random"]] <= 0).any().any():
        raise ValueError("RandCV reference distances must be positive")
    result["Rx"] = result["Wx"] / result["Wx_random"]
    result["Ry"] = result["Wy"] / result["Wy_random"]
    front = [
        "task_id",
        "method_short",
        "fold",
        "representation_id",
        *metadata,
        *( ["train_n"] if "train_n" in result else []),
        "test_n",
        "Wx",
        "Wy",
        "Wx_random",
        "Wy_random",
        "Rx",
        "Ry",
        "randcv_fold_count",
    ]
    return result.loc[:, list(dict.fromkeys(front))].reset_index(drop=True)


# Backward-compatible internal alias used by early schema-v2 tests.
normalize_fold_distances = build_fold_severity_table


def compose_representation_profile(
    split_distances: pd.DataFrame,
    spec: RepresentationProfileSpec,
    *,
    baseline_method: str = "RandCV",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select configured task representations and return fold and weighted tables."""

    folds = build_fold_severity_table(split_distances, baseline_method=baseline_method)
    selected: list[pd.DataFrame] = []
    for task_id, representation_id in spec.task_representations.items():
        rows = folds[
            folds["task_id"].astype(str).eq(str(task_id))
            & folds["representation_id"].astype(str).eq(str(representation_id))
        ]
        if rows.empty:
            raise ValueError(f"profile {spec.profile_id} has no rows for {task_id}/{representation_id}")
        selected.append(rows)
    profile = pd.concat(selected, ignore_index=True)
    if profile["task_id"].nunique() != len(spec.task_representations):
        raise ValueError(f"profile {spec.profile_id} does not cover every configured task")
    profile.insert(0, "profile_id", spec.profile_id)

    summary_rows: list[dict[str, object]] = []
    group_columns = ["task_id", "method_short", "representation_id"]
    for keys, group in profile.groupby(group_columns, sort=False, dropna=False):
        weights = group["test_n"].to_numpy(dtype=float)
        wx = float(np.average(group["Wx"], weights=weights))
        wy = float(np.average(group["Wy"], weights=weights))
        row: dict[str, object] = {
            "profile_id": spec.profile_id,
            "task_id": keys[0],
            "method_short": keys[1],
            "representation_id": keys[2],
            "fold_count": int(group["fold"].nunique()),
            "test_n": int(group["test_n"].sum()),
            "Wx": wx,
            "Wy": wy,
            "Wx_random": float(group["Wx_random"].iloc[0]),
            "Wy_random": float(group["Wy_random"].iloc[0]),
        }
        row["Rx"] = float(row["Wx"]) / float(row["Wx_random"])
        row["Ry"] = float(row["Wy"]) / float(row["Wy_random"])
        for column in _metadata_columns(group):
            row[column] = group[column].iloc[0]
        summary_rows.append(row)
    summary = pd.DataFrame.from_records(summary_rows)

    order = spec.task_order or tuple(spec.task_representations)
    task_rank = {task: index for index, task in enumerate(order)}
    method_rank = {method: index for index, method in enumerate(_METHOD_ORDER)}
    profile["_task_rank"] = profile["task_id"].map(task_rank)
    profile["_method_rank"] = profile["method_short"].map(method_rank).fillna(len(method_rank))
    summary["_task_rank"] = summary["task_id"].map(task_rank)
    summary["_method_rank"] = summary["method_short"].map(method_rank).fillna(len(method_rank))
    profile = profile.sort_values(
        ["_task_rank", "_method_rank", "fold"], kind="stable"
    ).drop(columns=["_task_rank", "_method_rank"])
    summary = summary.sort_values(
        ["_task_rank", "_method_rank"], kind="stable"
    ).drop(columns=["_task_rank", "_method_rank"])
    return profile.reset_index(drop=True), summary.reset_index(drop=True)


def validate_profile_pair(left: pd.DataFrame, right: pd.DataFrame) -> None:
    """Require profiles to describe the exact same task/method/fold environments."""

    _require_columns(left, FOLD_KEY_COLUMNS, "left profile")
    _require_columns(right, FOLD_KEY_COLUMNS, "right profile")
    left_keys = left.loc[:, list(FOLD_KEY_COLUMNS)].astype(str).sort_values(list(FOLD_KEY_COLUMNS))
    right_keys = right.loc[:, list(FOLD_KEY_COLUMNS)].astype(str).sort_values(list(FOLD_KEY_COLUMNS))
    if not left_keys.reset_index(drop=True).equals(right_keys.reset_index(drop=True)):
        raise ValueError("representation profiles do not contain identical task/method/fold keys")

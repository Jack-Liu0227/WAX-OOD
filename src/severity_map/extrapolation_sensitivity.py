"""WaX attribution sensitivity across target-extrapolation tail fractions."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from PIL import Image, ImageStat
from scipy.stats import gaussian_kde

from data_processing.strength_ood_common import resolve_test_cap
from wax import AttributionConfig, OTConfig, PreprocessConfig, WaxPipeline

TASK_ORDER: tuple[str, ...] = (
    "al_uts",
    "hea_el",
    "hea_uts",
    "matbench_steel_ys",
    "steel_el",
    "steel_uts",
    "ti_el",
    "ti_uts",
)
TASK_LABELS: dict[str, str] = {
    "al_uts": "Al-UTS",
    "hea_el": "HEA-El",
    "hea_uts": "HEA-UTS",
    "matbench_steel_ys": "Matbench Steel-YS",
    "steel_el": "Steel-El",
    "steel_uts": "Steel-UTS",
    "ti_el": "Ti-El",
    "ti_uts": "Ti-UTS",
}
DEFAULT_THRESHOLDS: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20)
DEFAULT_ANALYSIS_ID = (
    "wax_v2_p1_q2_cc_train_standard_median_vfa0_vfr1e-08_exact_i1000000"
)

WX_COLOR = "#7C6CCF"
TARGET_COLOR = "#E28E2C"
INK = "#20272B"
MID_GRAY = "#767676"
LIGHT_GRAY = "#D8D8D8"
HISTOGRAM_GRAY = "#A9ADB0"


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    task_label: str
    alloy_type: str
    target: str
    random_state: int
    raw_path: Path
    manifest_path: Path
    feature_names: tuple[str, ...]
    feature_roles: dict[str, str]
    existing_test_ids: frozenset[str]
    source_sha256: str


@dataclass
class ThresholdResult:
    task_id: str
    task_label: str
    target: str
    threshold: float
    train_count: int
    test_count: int
    wax_distance: float
    feature_contributions: pd.DataFrame
    sample_contributions: pd.DataFrame
    split_membership: pd.DataFrame
    displayed_features: pd.DataFrame | None = None
    beeswarm: pd.DataFrame | None = None
    target_distribution: pd.DataFrame | None = None
    target_median: float | None = None
    target_peak: float | None = None
    kde_integral: float | None = None
    kde_status: str = "not_computed"
    excluded_features: tuple[dict[str, object], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class TaskPlotScales:
    bar_x_max: float
    beeswarm_clip: float
    color_min: float
    color_max: float
    distribution_x_min: float
    distribution_x_max: float
    distribution_y_max: float
    histogram_edges: tuple[float, ...]


@dataclass
class SensitivityBundle:
    thresholds: tuple[float, ...]
    results: dict[tuple[str, float], ThresholdResult]
    scales: dict[str, TaskPlotScales]
    summary: pd.DataFrame
    audit_20pct: dict[str, object]
    settings: dict[str, object]


def configure_style() -> None:
    """Apply the manuscript plotting style used by the formal WaX figures."""

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.2,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.4,
            "ytick.labelsize": 5.2,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def parse_thresholds(value: str | Sequence[float]) -> tuple[float, ...]:
    """Parse unique, ascending extrapolation tail fractions."""

    if isinstance(value, str):
        pieces = [piece.strip() for piece in value.split(",") if piece.strip()]
        thresholds = tuple(float(piece) for piece in pieces)
    else:
        thresholds = tuple(float(item) for item in value)
    if not thresholds:
        raise ValueError("thresholds must contain at least one fraction")
    if len(set(thresholds)) != len(thresholds):
        raise ValueError("thresholds must not contain duplicates")
    if any(not 0.0 < threshold < 1.0 for threshold in thresholds):
        raise ValueError("every threshold must be between 0 and 1")
    if tuple(sorted(thresholds)) != thresholds:
        raise ValueError("thresholds must be provided in ascending order")
    return thresholds


def threshold_key(threshold: float) -> str:
    percentage = round(100.0 * threshold)
    if not np.isclose(threshold, percentage / 100.0, rtol=0.0, atol=1e-10):
        raise ValueError("threshold filenames require whole percentages")
    return f"top_{percentage:02d}"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_path(raw_path: str, project_root: Path, base: Path) -> Path:
    stored = Path(raw_path)
    candidates = [stored] if stored.is_absolute() else [project_root / stored, base / stored]
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(f"cannot resolve {raw_path!r}")


def _normalize_sample_id(value: object) -> str:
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


def load_task_specs(db_path: Path, project_root: Path) -> dict[str, TaskSpec]:
    """Load the eight formal target-extrapolation task definitions."""

    query = """
        SELECT task_id, manifest_path
        FROM splits
        WHERE ood_mode = 'pure_ood'
          AND base_strategy = 'target_extrapolation'
          AND fold_label = 'single'
        ORDER BY task_id
    """
    with duckdb.connect(str(db_path), read_only=True) as connection:
        rows = connection.execute(query).fetchdf()
    if len(rows) != len(TASK_ORDER) or set(rows["task_id"]) != set(TASK_ORDER):
        raise ValueError(
            f"expected target-extrapolation manifests for {TASK_ORDER}, found "
            f"{sorted(rows['task_id'].astype(str).tolist())}"
        )

    specs: dict[str, TaskSpec] = {}
    for task_id in TASK_ORDER:
        raw_manifest = str(rows.loc[rows["task_id"].eq(task_id), "manifest_path"].iloc[0])
        manifest_path = _resolve_path(raw_manifest, project_root, project_root)
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        entry = payload["split"]
        summary = entry["split_summary"]
        raw_path = _resolve_path(str(payload["data_file"]), project_root, manifest_path.parent)
        feature_names = tuple(str(value) for value in summary["x_space_feature_columns"])
        feature_roles = {
            str(key): str(value)
            for key, value in summary["x_space_feature_roles"].items()
        }
        missing_roles = [feature for feature in feature_names if feature not in feature_roles]
        if missing_roles:
            raise ValueError(f"{task_id} is missing feature roles for {missing_roles}")
        specs[task_id] = TaskSpec(
            task_id=task_id,
            task_label=TASK_LABELS[task_id],
            alloy_type=str(payload["alloy_type"]),
            target=str(payload["target_column"]),
            random_state=int(payload.get("random_state", 42)),
            raw_path=raw_path,
            manifest_path=manifest_path,
            feature_names=feature_names,
            feature_roles=feature_roles,
            existing_test_ids=frozenset(
                _normalize_sample_id(value) for value in entry["test_identity"]["ids"]
            ),
            source_sha256=_sha256(raw_path),
        )
    return specs


def _load_task_frame(spec: TaskSpec) -> pd.DataFrame:
    frame = pd.read_csv(spec.raw_path)
    if "ID" not in frame.columns:
        frame = frame.copy()
        frame.insert(
            0,
            "ID",
            [f"{spec.alloy_type}-{index}" for index in range(len(frame))],
        )
    required = {"ID", spec.target, *spec.feature_names}
    missing = required.difference(frame.columns)
    if missing:
        raise KeyError(f"{spec.task_id} raw data are missing columns: {sorted(missing)}")
    frame = frame.copy()
    frame[spec.target] = pd.to_numeric(frame[spec.target], errors="coerce")
    frame = frame.dropna(subset=[spec.target]).reset_index(drop=True)
    frame["sample_id"] = frame["ID"].map(_normalize_sample_id)
    if frame["sample_id"].duplicated().any():
        raise ValueError(f"{spec.task_id} contains duplicate normalized sample IDs")
    frame["source_order"] = np.arange(len(frame), dtype=int)
    return frame


def build_high_tail_split(
    frame: pd.DataFrame,
    target: str,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mirror the formal stable low-to-high target-extrapolation partition."""

    count = resolve_test_cap(len(frame), threshold)
    ordered = frame.sort_values(target, ascending=True, kind="stable")
    test_ids = frozenset(ordered.iloc[-count:]["sample_id"].astype(str))
    test = frame[frame["sample_id"].isin(test_ids)].sort_values(
        "source_order", kind="stable"
    )
    train = frame[~frame["sample_id"].isin(test_ids)].sort_values(
        "source_order", kind="stable"
    )
    if len(test) != count or len(train) + len(test) != len(frame):
        raise AssertionError("high-tail split has an unexpected row count")
    if float(train[target].max()) > float(test[target].min()):
        raise AssertionError("high-tail split violates target ordering")
    membership = frame[["sample_id", "ID", "source_order", target]].copy()
    membership["partition"] = np.where(
        membership["sample_id"].isin(test_ids), "test_high", "train_low"
    )
    membership = membership.rename(columns={target: "y_true"})
    return train.reset_index(drop=True), test.reset_index(drop=True), membership


def _wax_pipeline() -> WaxPipeline:
    return WaxPipeline(
        preprocess=PreprocessConfig(
            scaler="standard",
            missing="median",
            fit_scope="train",
            variance_floor_abs=0.0,
            variance_floor_rel=1e-8,
        ),
        ot=OTConfig(
            solver="exact",
            p=1.0,
            q=2.0,
            max_iter=1_000_000,
        ),
        attribution=AttributionConfig(
            mode="coupling_conditioned",
            max_dense_bytes=1 << 30,
        ),
        device="cpu",
    )


def compute_threshold_result(
    spec: TaskSpec,
    frame: pd.DataFrame,
    threshold: float,
) -> ThresholdResult:
    """Recompute one independent high-tail split and its WaX decomposition."""

    train, test, membership = build_high_tail_split(frame, spec.target, threshold)
    train_ready = train.copy()
    test_ready = test.copy()
    train_ready.index = pd.Index(train_ready["sample_id"], name="sample_id")
    test_ready.index = pd.Index(test_ready["sample_id"], name="sample_id")
    result = _wax_pipeline().analyze(
        train_ready,
        test_ready,
        feature_cols=spec.feature_names,
    )
    if not np.isfinite(result.distance) or result.distance <= 0:
        raise ValueError(f"{spec.task_id} top {threshold:.0%} has invalid W_x")

    preprocess_metadata = dict(result.metadata["preprocess"])
    active_features = tuple(str(feature) for feature in result._feature_names)
    if tuple(preprocess_metadata["active_features"]) != active_features:
        raise ValueError(f"{spec.task_id} active-feature metadata are inconsistent")
    excluded_features = tuple(dict(entry) for entry in preprocess_metadata["excluded_features"])
    exclusion_lookup = {
        str(entry["feature"]): str(entry["reason"]) for entry in excluded_features
    }
    feature_relevance = result.feature_relevance.reindex(spec.feature_names, fill_value=0.0)
    feature_frame = pd.DataFrame(
        {
            "task_id": spec.task_id,
            "task_label": spec.task_label,
            "threshold": threshold,
            "feature_order": np.arange(len(spec.feature_names), dtype=int),
            "feature_name": spec.feature_names,
            "role": [spec.feature_roles[feature] for feature in spec.feature_names],
            "active": [feature in active_features for feature in spec.feature_names],
            "exclusion_reason": [
                exclusion_lookup.get(feature, "") for feature in spec.feature_names
            ],
            "feature_wax_relevance": feature_relevance.to_numpy(dtype=float),
        }
    )
    feature_frame["wax_distance"] = result.distance
    feature_frame["feature_share"] = (
        feature_frame["feature_wax_relevance"] / result.distance
    )
    feature_frame["contribution_pct"] = 100.0 * feature_frame["feature_share"]
    feature_frame = feature_frame.sort_values(
        ["contribution_pct", "feature_order"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)

    sample_feature = result.sample_feature_relevance("target").reindex(
        index=test_ready.index,
        columns=spec.feature_names,
    )
    matched = result.matched_feature_values("target").reindex(
        index=test_ready.index,
        columns=spec.feature_names,
    )
    target_scaled = pd.DataFrame(
        result._target_scaled,
        index=test_ready.index,
        columns=active_features,
    )
    records: list[pd.DataFrame] = []
    global_lookup = feature_frame.set_index("feature_name")["feature_wax_relevance"]
    original_order = {feature: index for index, feature in enumerate(spec.feature_names)}
    for feature in active_features:
        feature_order = original_order[feature]
        signed_deviation = target_scaled[feature] - matched[feature]
        contribution = sample_feature[feature]
        rows = pd.DataFrame(
            {
                "task_id": spec.task_id,
                "task_label": spec.task_label,
                "threshold": threshold,
                "sample_id": test_ready.index,
                "feature_order": feature_order,
                "feature_name": feature,
                "role": spec.feature_roles[feature],
                "target": spec.target,
                "y_true": test_ready[spec.target].to_numpy(dtype=float),
                "raw_value": pd.to_numeric(test_ready[feature], errors="coerce").to_numpy(),
                "scaled_value": target_scaled[feature].to_numpy(dtype=float),
                "matched_scaled_value": matched[feature].to_numpy(dtype=float),
                "signed_deviation": signed_deviation.to_numpy(dtype=float),
                "feature_wax_relevance": contribution.to_numpy(dtype=float),
                "global_feature_wax_relevance": float(global_lookup.loc[feature]),
                "wax_distance": result.distance,
            }
        )
        rows["absolute_contribution_pct"] = (
            100.0 * rows["feature_wax_relevance"] / result.distance
        )
        rows["signed_contribution_pct"] = (
            np.sign(rows["signed_deviation"]) * rows["absolute_contribution_pct"]
        )
        records.append(rows)
    sample_frame = pd.concat(records, ignore_index=True)
    sample_frame = sample_frame.sort_values(
        ["feature_order", "sample_id"], kind="stable"
    ).reset_index(drop=True)

    if not np.isclose(feature_frame["contribution_pct"].sum(), 100.0, atol=1e-8):
        raise ValueError(f"{spec.task_id} top {threshold:.0%} feature mass is not 100%")
    if not np.isclose(sample_frame["absolute_contribution_pct"].sum(), 100.0, atol=1e-8):
        raise ValueError(f"{spec.task_id} top {threshold:.0%} sample mass is not 100%")

    membership.insert(0, "task_id", spec.task_id)
    membership.insert(1, "task_label", spec.task_label)
    membership.insert(2, "threshold", threshold)
    return ThresholdResult(
        task_id=spec.task_id,
        task_label=spec.task_label,
        target=spec.target,
        threshold=threshold,
        train_count=len(train),
        test_count=len(test),
        wax_distance=float(result.distance),
        feature_contributions=feature_frame,
        sample_contributions=sample_frame,
        split_membership=membership,
        excluded_features=excluded_features,
    )


def _display_features(feature_frame: pd.DataFrame, limit: int = 20) -> pd.DataFrame:
    ordered = feature_frame.sort_values(
        ["contribution_pct", "feature_order"], ascending=[False, True], kind="stable"
    ).copy()
    if len(ordered) <= limit:
        output = ordered[["feature_name", "contribution_pct"]].copy()
    else:
        output = ordered.iloc[: limit - 1][["feature_name", "contribution_pct"]].copy()
        output = pd.concat(
            [
                output,
                pd.DataFrame(
                    {
                        "feature_name": ["Other features"],
                        "contribution_pct": [
                            float(ordered.iloc[limit - 1 :]["contribution_pct"].sum())
                        ],
                    }
                ),
            ],
            ignore_index=True,
        )
    output["display_rank"] = np.arange(1, len(output) + 1, dtype=int)
    if not np.isclose(output["contribution_pct"].sum(), 100.0, atol=1e-8):
        raise ValueError("displayed feature contributions do not sum to 100%")
    return output


def _beeswarm_rows(result: ThresholdResult, feature_limit: int) -> pd.DataFrame:
    selected = result.feature_contributions[result.feature_contributions["active"]].head(
        feature_limit
    ).copy()
    features = selected["feature_name"].astype(str).tolist()
    rows = result.sample_contributions.copy()
    rank = {feature: index + 1 for index, feature in enumerate(features)}
    share = selected.set_index("feature_name")["contribution_pct"].to_dict()
    rows["displayed"] = rows["feature_name"].isin(features)
    rows["display_rank"] = rows["feature_name"].map(rank).astype("Int64")
    rows["display_feature_share_pct"] = rows["feature_name"].map(share)
    rows["jitter_offset"] = 0.0
    return rows


def _apply_beeswarm_layout(rows: pd.DataFrame, clip_limit: float) -> pd.DataFrame:
    output = rows.copy()
    output["contribution_clip_limit_pct"] = clip_limit
    output["clipped"] = output["signed_contribution_pct"].abs().gt(clip_limit)
    output["plot_contribution_pct"] = output["signed_contribution_pct"].clip(
        -clip_limit, clip_limit
    )
    bin_edges = np.linspace(-clip_limit, clip_limit, 41)
    displayed = output[output["displayed"]]
    for feature in displayed["feature_name"].drop_duplicates():
        feature_rows = displayed[displayed["feature_name"].eq(feature)]
        bins = np.digitize(
            feature_rows["plot_contribution_pct"].to_numpy(dtype=float),
            bin_edges[1:-1],
        )
        for bin_index in np.unique(bins):
            members = feature_rows.iloc[np.flatnonzero(bins == bin_index)].sort_values(
                ["y_true", "sample_id"], kind="stable"
            )
            count = len(members)
            offsets = (np.arange(count, dtype=float) - (count - 1) / 2.0) * 0.055
            maximum = float(np.max(np.abs(offsets))) if count else 0.0
            if maximum > 0.32:
                offsets *= 0.32 / maximum
            output.loc[members.index, "jitter_offset"] = offsets
    output["plot_y"] = np.where(
        output["displayed"],
        output["display_rank"].astype(float) - 1 + output["jitter_offset"],
        np.nan,
    )
    return output.sort_values(
        ["displayed", "display_rank", "plot_contribution_pct", "y_true", "sample_id"],
        ascending=[False, True, True, True, True],
        kind="stable",
    ).reset_index(drop=True)


def _kde_or_none(values: np.ndarray) -> tuple[gaussian_kde | None, float | None, str]:
    if len(values) < 2 or len(np.unique(values)) < 2:
        return None, None, "insufficient_unique_values"
    try:
        kde = gaussian_kde(values, bw_method="scott")
    except (ValueError, np.linalg.LinAlgError):
        return None, None, "singular_covariance"
    bandwidth = float(np.sqrt(kde.covariance[0, 0]))
    return kde, bandwidth, "ok"


def _distribution_frame(
    result: ThresholdResult,
    grid: np.ndarray,
    histogram_edges: np.ndarray,
    kde: gaussian_kde | None,
    status: str,
) -> pd.DataFrame:
    values = (
        result.split_membership[result.split_membership["partition"].eq("test_high")]
        .sort_values("source_order", kind="stable")
        [["sample_id", "y_true"]]
    )
    histogram_density, _ = np.histogram(
        values["y_true"].to_numpy(dtype=float),
        bins=histogram_edges,
        density=True,
    )
    records: list[dict[str, object]] = []
    for row in values.itertuples(index=False):
        records.append(
            {
                "record_type": "sample",
                "sample_id": row.sample_id,
                "y": float(row.y_true),
                "density": np.nan,
                "bin_left": np.nan,
                "bin_right": np.nan,
            }
        )
    for left, right, density in zip(
        histogram_edges[:-1], histogram_edges[1:], histogram_density
    ):
        records.append(
            {
                "record_type": "histogram",
                "sample_id": "",
                "y": float((left + right) / 2.0),
                "density": float(density),
                "bin_left": float(left),
                "bin_right": float(right),
            }
        )
    if kde is not None:
        density = kde(grid)
        for x_value, y_value in zip(grid, density):
            records.append(
                {
                    "record_type": "kde",
                    "sample_id": "",
                    "y": float(x_value),
                    "density": float(y_value),
                    "bin_left": np.nan,
                    "bin_right": np.nan,
                }
            )
        peak = float(grid[int(np.argmax(density))])
        integral = float(np.trapezoid(density, grid))
    else:
        peak = np.nan
        integral = np.nan
    output = pd.DataFrame.from_records(records)
    output.insert(0, "task_id", result.task_id)
    output.insert(1, "task_label", result.task_label)
    output.insert(2, "threshold", result.threshold)
    output["target"] = result.target
    output["target_median"] = float(values["y_true"].median())
    output["target_peak"] = peak
    output["kde_integral"] = integral
    output["kde_status"] = status
    return output


def prepare_task_plot_data(
    task_results: Sequence[ThresholdResult],
    feature_limit: int,
) -> TaskPlotScales:
    """Create common per-task axes and deterministic plot-ready tables."""

    if not 1 <= feature_limit <= 20:
        raise ValueError("sample-map-feature-limit must be between 1 and 20")
    ordered = sorted(task_results, key=lambda item: item.threshold)
    reference = ordered[-1]
    for result in ordered:
        result.displayed_features = _display_features(result.feature_contributions)
        result.beeswarm = _beeswarm_rows(result, feature_limit)

    all_absolute = np.concatenate(
        [
            result.beeswarm.loc[
                result.beeswarm["displayed"], "signed_contribution_pct"
            ].abs().to_numpy(dtype=float)
            for result in ordered
        ]
    )
    clip_limit = float(np.quantile(all_absolute, 0.995)) if len(all_absolute) else 1.0
    if not np.isfinite(clip_limit) or clip_limit <= 0:
        clip_limit = float(np.max(all_absolute)) if len(all_absolute) else 1.0
    clip_limit = max(clip_limit, 1e-9)
    for result in ordered:
        result.beeswarm = _apply_beeswarm_layout(result.beeswarm, clip_limit)

    bar_maximum = max(
        float(result.displayed_features["contribution_pct"].max()) for result in ordered
    )
    bar_x_max = max(5.0, 5.0 * math.ceil(1.08 * bar_maximum / 5.0))

    reference_values = reference.split_membership.loc[
        reference.split_membership["partition"].eq("test_high"), "y_true"
    ].to_numpy(dtype=float)
    color_min = float(reference_values.min())
    color_max = float(reference_values.max())
    if np.isclose(color_min, color_max):
        color_min -= 0.5
        color_max += 0.5

    kde_entries: dict[float, tuple[gaussian_kde | None, str]] = {}
    bandwidths: list[float] = []
    for result in ordered:
        values = result.split_membership.loc[
            result.split_membership["partition"].eq("test_high"), "y_true"
        ].to_numpy(dtype=float)
        kde, bandwidth, status = _kde_or_none(values)
        kde_entries[result.threshold] = (kde, status)
        if bandwidth is not None and np.isfinite(bandwidth):
            bandwidths.append(bandwidth)
    base_range = max(color_max - color_min, 1.0)
    padding = max(0.05 * base_range, 3.0 * max(bandwidths, default=0.0))
    distribution_x_min = color_min - padding
    distribution_x_max = color_max + padding
    grid = np.linspace(distribution_x_min, distribution_x_max, 512)

    raw_edges = np.histogram_bin_edges(reference_values, bins="fd")
    bin_count = int(np.clip(len(raw_edges) - 1, 5, 12))
    histogram_edges = np.linspace(color_min, color_max, bin_count + 1)
    if np.isclose(histogram_edges[0], histogram_edges[-1]):
        histogram_edges = np.linspace(color_min - 0.5, color_max + 0.5, bin_count + 1)

    density_maximum = 0.0
    for result in ordered:
        kde, status = kde_entries[result.threshold]
        distribution = _distribution_frame(result, grid, histogram_edges, kde, status)
        result.target_distribution = distribution
        result.target_median = float(distribution["target_median"].iloc[0])
        peak = float(distribution["target_peak"].iloc[0])
        result.target_peak = peak if np.isfinite(peak) else None
        integral = float(distribution["kde_integral"].iloc[0])
        result.kde_integral = integral if np.isfinite(integral) else None
        result.kde_status = status
        finite_density = distribution["density"].dropna()
        if not finite_density.empty:
            density_maximum = max(density_maximum, float(finite_density.max()))
    distribution_y_max = max(1e-6, 1.12 * density_maximum)
    return TaskPlotScales(
        bar_x_max=bar_x_max,
        beeswarm_clip=clip_limit,
        color_min=color_min,
        color_max=color_max,
        distribution_x_min=distribution_x_min,
        distribution_x_max=distribution_x_max,
        distribution_y_max=distribution_y_max,
        histogram_edges=tuple(float(value) for value in histogram_edges),
    )


def validate_top20_against_database(
    result: ThresholdResult,
    spec: TaskSpec,
    db_path: Path,
    analysis_id: str,
) -> dict[str, object]:
    """Audit the recomputed formal 20% split against the read-only DuckDB."""

    test_ids = frozenset(
        result.split_membership.loc[
            result.split_membership["partition"].eq("test_high"), "sample_id"
        ].astype(str)
    )
    if test_ids != spec.existing_test_ids:
        raise ValueError(f"{spec.task_id} recomputed 20% sample IDs differ from the manifest")
    with duckdb.connect(str(db_path), read_only=True) as connection:
        distance = connection.execute(
            """
            SELECT MAX(sw.wax_distance)
            FROM sample_wax AS sw
            JOIN splits AS sp USING (split_id)
            WHERE sw.analysis_id = ? AND sp.task_id = ?
              AND sp.ood_mode = 'pure_ood'
              AND sp.base_strategy = 'target_extrapolation'
              AND sp.fold_label = 'single'
            """,
            [analysis_id, spec.task_id],
        ).fetchone()[0]
        global_rows = connection.execute(
            """
            SELECT g.feature_name, MAX(g.global_feature_wax_relevance) AS relevance
            FROM global_feature_wax AS g
            JOIN splits AS sp USING (split_id)
            WHERE g.analysis_id = ? AND sp.task_id = ?
              AND sp.ood_mode = 'pure_ood'
              AND sp.base_strategy = 'target_extrapolation'
              AND sp.fold_label = 'single'
            GROUP BY g.feature_name
            """,
            [analysis_id, spec.task_id],
        ).fetchdf()
        sample_rows = connection.execute(
            """
            SELECT sf.sample_id, sf.feature_name, sf.feature_wax_relevance,
                   sf.signed_deviation
            FROM sample_feature_wax AS sf
            JOIN splits AS sp USING (split_id)
            WHERE sf.analysis_id = ? AND sp.task_id = ?
              AND sp.ood_mode = 'pure_ood'
              AND sp.base_strategy = 'target_extrapolation'
              AND sp.fold_label = 'single'
            """,
            [analysis_id, spec.task_id],
        ).fetchdf()
    distance_difference = abs(float(distance) - result.wax_distance)
    if distance_difference > 1e-8 + 1e-8 * abs(float(distance)):
        raise ValueError(f"{spec.task_id} recomputed 20% W_x differs from DuckDB")

    active_global = result.feature_contributions[result.feature_contributions["active"]]
    global_check = active_global.merge(
        global_rows,
        on="feature_name",
        how="outer",
        validate="one_to_one",
    )
    if global_check[["feature_wax_relevance", "relevance"]].isna().any().any():
        raise ValueError(f"{spec.task_id} 20% global features differ from DuckDB")
    global_difference = float(
        np.max(
            np.abs(
                global_check["feature_wax_relevance"].to_numpy(dtype=float)
                - global_check["relevance"].to_numpy(dtype=float)
            )
        )
    )

    sample_rows["sample_id"] = sample_rows["sample_id"].map(_normalize_sample_id)
    sample_check = result.sample_contributions.merge(
        sample_rows,
        on=["sample_id", "feature_name"],
        how="outer",
        suffixes=("_new", "_db"),
        validate="one_to_one",
    )
    required = [
        "feature_wax_relevance_new",
        "feature_wax_relevance_db",
        "signed_deviation_new",
        "signed_deviation_db",
    ]
    if sample_check[required].isna().any().any():
        raise ValueError(f"{spec.task_id} 20% sample-feature rows differ from DuckDB")
    relevance_difference = float(
        np.max(
            np.abs(
                sample_check["feature_wax_relevance_new"].to_numpy(dtype=float)
                - sample_check["feature_wax_relevance_db"].to_numpy(dtype=float)
            )
        )
    )
    deviation_difference = float(
        np.max(
            np.abs(
                sample_check["signed_deviation_new"].to_numpy(dtype=float)
                - sample_check["signed_deviation_db"].to_numpy(dtype=float)
            )
        )
    )
    tolerance = 1e-8
    if max(global_difference, relevance_difference, deviation_difference) > tolerance:
        raise ValueError(f"{spec.task_id} recomputed 20% attribution differs from DuckDB")
    return {
        "task_id": spec.task_id,
        "test_ids_match": True,
        "wax_distance_difference": distance_difference,
        "global_relevance_max_difference": global_difference,
        "sample_relevance_max_difference": relevance_difference,
        "signed_deviation_max_difference": deviation_difference,
    }


def prepare_sensitivity_analysis(
    project_root: Path,
    db_path: Path,
    analysis_id: str = DEFAULT_ANALYSIS_ID,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    feature_limit: int = 15,
) -> SensitivityBundle:
    """Build all 8 x threshold independent extrapolation attributions."""

    parsed = parse_thresholds(thresholds)
    if not 1 <= feature_limit <= 20:
        raise ValueError("sample-map-feature-limit must be between 1 and 20")
    specs = load_task_specs(db_path, project_root)
    results: dict[tuple[str, float], ThresholdResult] = {}
    scales: dict[str, TaskPlotScales] = {}
    audit_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for task_id in TASK_ORDER:
        spec = specs[task_id]
        frame = _load_task_frame(spec)
        task_results = [
            compute_threshold_result(spec, frame, threshold) for threshold in parsed
        ]
        test_sets = [
            frozenset(
                result.split_membership.loc[
                    result.split_membership["partition"].eq("test_high"), "sample_id"
                ].astype(str)
            )
            for result in task_results
        ]
        if any(not left.issubset(right) for left, right in pairwise(test_sets)):
            raise ValueError(f"{task_id} high-tail test sets are not nested")
        scales[task_id] = prepare_task_plot_data(task_results, feature_limit)
        for result in task_results:
            results[(task_id, result.threshold)] = result
            if np.isclose(result.threshold, 0.20):
                audit_rows.append(
                    validate_top20_against_database(
                        result,
                        spec,
                        db_path,
                        analysis_id,
                    )
                )
            top = result.feature_contributions.iloc[0]
            summary_rows.append(
                {
                    "task_id": task_id,
                    "task_label": spec.task_label,
                    "threshold": result.threshold,
                    "threshold_pct": round(100 * result.threshold),
                    "train_n": result.train_count,
                    "test_n": result.test_count,
                    "target": result.target,
                    "target_min": float(
                        result.split_membership.loc[
                            result.split_membership["partition"].eq("test_high"),
                            "y_true",
                        ].min()
                    ),
                    "target_max": float(
                        result.split_membership.loc[
                            result.split_membership["partition"].eq("test_high"),
                            "y_true",
                        ].max()
                    ),
                    "target_median": result.target_median,
                    "target_peak": result.target_peak,
                    "kde_integral": result.kde_integral,
                    "kde_status": result.kde_status,
                    "wax_distance": result.wax_distance,
                    "active_feature_count": int(result.feature_contributions["active"].sum()),
                    "excluded_feature_count": len(result.excluded_features),
                    "excluded_features": ";".join(
                        str(entry["feature"]) for entry in result.excluded_features
                    ),
                    "top_feature": str(top["feature_name"]),
                    "top_feature_contribution_pct": float(top["contribution_pct"]),
                    "beeswarm_clip_limit_pct": scales[task_id].beeswarm_clip,
                    "clipped_points": int(
                        result.beeswarm.loc[result.beeswarm["displayed"], "clipped"].sum()
                    ),
                    "source_file": str(spec.raw_path),
                    "source_sha256": spec.source_sha256,
                }
            )
    audit = {
        "analysis_id": analysis_id,
        "performed": any(np.isclose(parsed, 0.20)),
        "tasks": audit_rows,
    }
    settings = {
        "thresholds": list(parsed),
        "extrapolation_side": "low_to_high",
        "test_count_rule": "max(1, round(N * threshold))",
        "sample_map_feature_limit": feature_limit,
        "preprocessing": {
            "scaler": "standard",
            "missing": "median",
            "fit_scope": "train",
            "variance_floor_abs": 0.0,
            "variance_floor_rel": 1e-8,
        },
        "optimal_transport": {
            "solver": "exact",
            "p": 1.0,
            "q": 2.0,
            "max_iter": 1_000_000,
        },
        "attribution_mode": "coupling_conditioned",
        "beeswarm_clip_quantile": 0.995,
        "kde_bandwidth": "scott",
        "figure_contract": {
            "core_conclusion": (
                "Increasing target-tail severity changes the magnitude and composition of "
                "WaX feature attribution and the observed target distribution."
            ),
            "archetype": "quantitative grid",
            "panels": ["global contribution", "sample-target beeswarm", "target density"],
        },
        "task_plot_scales": {
            task_id: {
                "bar_x_max": scale.bar_x_max,
                "beeswarm_clip": scale.beeswarm_clip,
                "color_min": scale.color_min,
                "color_max": scale.color_max,
                "distribution_x_min": scale.distribution_x_min,
                "distribution_x_max": scale.distribution_x_max,
                "distribution_y_max": scale.distribution_y_max,
                "histogram_edges": list(scale.histogram_edges),
            }
            for task_id, scale in scales.items()
        },
    }
    return SensitivityBundle(
        thresholds=parsed,
        results=results,
        scales=scales,
        summary=pd.DataFrame.from_records(summary_rows),
        audit_20pct=audit,
        settings=settings,
    )


def _pretty_feature(value: object) -> str:
    text = str(value).replace("_", " ")
    if text.startswith("Thermo-Mechanical Treatment Temperature"):
        return "TMT temp. (deg C)"
    if text.startswith("Solution Temperature"):
        return "Solution temp. (deg C)"
    if text.startswith("Aging Temperature"):
        return "Aging temp. (deg C)"
    if text.startswith("Solution Time"):
        return "Solution time (h)"
    if text.startswith("Aging Time"):
        return "Aging time (h)"
    return text


def _target_label(target: str) -> str:
    if target == "UTS(MPa)":
        return "True UTS (MPa)"
    if target == "El(%)":
        return "True El (%)"
    if target.lower() == "yield strength":
        return "True yield strength (MPa)"
    return f"True {target}"


def render_threshold_figure(
    result: ThresholdResult,
    scales: TaskPlotScales,
) -> plt.Figure:
    """Render the publication-size three-panel sensitivity figure."""

    if result.displayed_features is None or result.beeswarm is None:
        raise ValueError("task plot data have not been prepared")
    if result.target_distribution is None:
        raise ValueError("target distribution has not been prepared")
    configure_style()
    figure = plt.figure(figsize=(183 / 25.4, 100 / 25.4), facecolor="white")
    grid = figure.add_gridspec(
        1,
        3,
        width_ratios=(1.0, 1.28, 0.86),
        left=0.125,
        right=0.985,
        bottom=0.16,
        top=0.95,
        wspace=0.72,
    )
    axes = [figure.add_subplot(grid[0, index]) for index in range(3)]

    displayed = result.displayed_features.iloc[::-1]
    axes[0].barh(
        [_pretty_feature(value) for value in displayed["feature_name"]],
        displayed["contribution_pct"],
        color=WX_COLOR,
        alpha=0.84,
    )
    axes[0].set_xlim(0.0, scales.bar_x_max)
    axes[0].set_xlabel(r"Contribution to $W_x$ (%)")
    axes[0].tick_params(axis="y", labelsize=4.8)
    axes[0].text(
        0.98,
        1.012,
        f"Top {100 * result.threshold:.0f}% | n = {result.test_count} | "
        f"sum = {result.displayed_features['contribution_pct'].sum():.1f}%",
        transform=axes[0].transAxes,
        ha="right",
        va="bottom",
        fontsize=4.8,
    )

    beeswarm = result.beeswarm[result.beeswarm["displayed"]]
    norm = Normalize(vmin=scales.color_min, vmax=scales.color_max)
    points = axes[1].scatter(
        beeswarm["plot_contribution_pct"],
        beeswarm["plot_y"],
        c=beeswarm["y_true"],
        cmap="cividis",
        norm=norm,
        s=6.5,
        alpha=0.82,
        edgecolors="none",
    )
    axes[1].axvline(0.0, color=LIGHT_GRAY, linewidth=0.6, zorder=0)
    feature_rows = beeswarm.drop_duplicates("feature_name").sort_values("display_rank")
    axes[1].set_yticks(
        np.arange(len(feature_rows)),
        [_pretty_feature(feature) for feature in feature_rows["feature_name"]],
    )
    axes[1].set_ylim(len(feature_rows) - 0.55, -0.55)
    axes[1].set_xlim(-1.04 * scales.beeswarm_clip, 1.04 * scales.beeswarm_clip)
    axes[1].set_xlabel(r"Signed sample-feature contribution to $W_x$ (%)")
    axes[1].tick_params(axis="y", labelsize=4.6)
    colorbar = figure.colorbar(points, ax=axes[1], fraction=0.04, pad=0.018)
    colorbar.set_label(_target_label(result.target), fontsize=5.0)
    colorbar.ax.tick_params(labelsize=4.2)

    distribution = result.target_distribution
    histogram = distribution[distribution["record_type"].eq("histogram")]
    axes[2].bar(
        histogram["y"],
        histogram["density"],
        width=histogram["bin_right"] - histogram["bin_left"],
        color=HISTOGRAM_GRAY,
        alpha=0.34,
        edgecolor="white",
        linewidth=0.35,
        align="center",
    )
    kde_rows = distribution[distribution["record_type"].eq("kde")]
    if not kde_rows.empty:
        axes[2].plot(
            kde_rows["y"],
            kde_rows["density"],
            color=TARGET_COLOR,
            linewidth=1.25,
            label="KDE",
        )
        axes[2].axvline(
            float(result.target_peak),
            color=TARGET_COLOR,
            linewidth=0.8,
            linestyle=":",
            label="Density peak",
        )
    axes[2].axvline(
        float(result.target_median),
        color=MID_GRAY,
        linewidth=0.8,
        linestyle="--",
        label="Median",
    )
    samples = distribution[distribution["record_type"].eq("sample")]
    axes[2].vlines(
        samples["y"],
        0.0,
        0.035 * scales.distribution_y_max,
        color=INK,
        alpha=0.45,
        linewidth=0.45,
    )
    axes[2].set_xlim(scales.distribution_x_min, scales.distribution_x_max)
    axes[2].set_ylim(0.0, scales.distribution_y_max)
    axes[2].set_xlabel(_target_label(result.target))
    axes[2].set_ylabel("Density")
    axes[2].grid(axis="y", color=LIGHT_GRAY, linewidth=0.4, alpha=0.65)
    axes[2].legend(loc="upper left", fontsize=4.2, handlelength=1.5)
    peak_text = "NA" if result.target_peak is None else f"{result.target_peak:.4g}"
    axes[2].text(
        0.98,
        0.97,
        f"peak = {peak_text}\nmedian = {float(result.target_median):.4g}",
        transform=axes[2].transAxes,
        ha="right",
        va="top",
        fontsize=4.6,
    )
    for label, axis in zip("abc", axes):
        axis.text(
            -0.18,
            1.035,
            label,
            transform=axis.transAxes,
            fontsize=8.0,
            fontweight="bold",
            va="bottom",
        )
    return figure


def _atomic_write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=path.suffix, dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_save_png(figure: plt.Figure, path: Path, dpi: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=f"{path.stem}_", suffix=".png", dir=path.parent
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        figure.savefig(
            temporary,
            format="png",
            dpi=dpi,
            facecolor="white",
            bbox_inches=None,
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _readme(bundle: SensitivityBundle) -> str:
    thresholds = ", ".join(f"{100 * value:.0f}%" for value in bundle.thresholds)
    return f"""# WaX target-extrapolation sensitivity

This directory contains independent high-tail target-extrapolation analyses for
{thresholds} across the eight formal tasks. Each PNG contains: (a) global WaX
feature shares, (b) sample-feature WaX contributions colored by raw `y_true`, and
(c) the observed target histogram, Scott-bandwidth Gaussian KDE, rug marks,
density peak and median.

For every threshold `p`, the highest `round(N*p)` target values form the test set
and all remaining samples form the training set. WaX is recomputed independently
with train-only standard scaling, median imputation, exact p=1/q=2 optimal
transport and coupling-conditioned attribution. The analysis is descriptive and
does not establish feature-property causality.

All figures are 183 mm x 100 mm, 600 dpi PNG. Quantitative source data, split
membership, settings and SHA-256 file hashes are retained alongside the figures.
"""


def _validate_png(path: Path, dpi: int) -> None:
    with Image.open(path) as image:
        if image.format != "PNG" or image.width <= 0 or image.height <= 0:
            raise ValueError(f"invalid PNG: {path}")
        observed = image.info.get("dpi")
        if observed is None or any(abs(float(value) - dpi) > 1.0 for value in observed):
            raise ValueError(f"unexpected PNG DPI for {path}: {observed}")
        if ImageStat.Stat(image.convert("L")).var[0] <= 1e-6:
            raise ValueError(f"blank PNG: {path}")


def export_sensitivity_bundle(
    bundle: SensitivityBundle,
    output_dir: Path,
    dpi: int = 600,
) -> list[Path]:
    """Export 32 PNGs, source data, summary, README and integrity manifest."""

    if dpi < 300:
        raise ValueError("publication exports require at least 300 dpi")
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for task_id in TASK_ORDER:
        task_figure_dir = output_dir / "figures" / task_id
        task_source_dir = output_dir / "source_data" / task_id
        for threshold in bundle.thresholds:
            result = bundle.results[(task_id, threshold)]
            key = threshold_key(threshold)
            figure_path = task_figure_dir / f"figure_{task_id}_{key}_wax_attribution.png"
            figure = render_threshold_figure(result, bundle.scales[task_id])
            try:
                _atomic_save_png(figure, figure_path, dpi)
            finally:
                plt.close(figure)
            _validate_png(figure_path, dpi)
            outputs.append(figure_path)

            source_frames = {
                "feature_contributions": result.feature_contributions,
                "sample_target_beeswarm": result.beeswarm,
                "target_distribution": result.target_distribution,
                "split_membership": result.split_membership,
            }
            for suffix, frame in source_frames.items():
                source_path = task_source_dir / f"{key}_{suffix}.csv"
                _atomic_write_csv(frame, source_path)
                outputs.append(source_path)

    summary_path = output_dir / "threshold_summary.csv"
    _atomic_write_csv(bundle.summary, summary_path)
    outputs.append(summary_path)
    readme_path = output_dir / "README.md"
    _atomic_write_text(readme_path, _readme(bundle))
    outputs.append(readme_path)

    forbidden = {".pdf", ".svg", ".tif", ".tiff", ".eps"}
    unexpected = [
        path for path in output_dir.rglob("*") if path.is_file() and path.suffix.lower() in forbidden
    ]
    if unexpected:
        raise ValueError(f"forbidden figure formats detected: {unexpected}")

    retained = [path for path in sorted(output_dir.rglob("*")) if path.is_file()]
    manifest_payload = {
        "schema_version": 1,
        "settings": bundle.settings,
        "audit_20pct": bundle.audit_20pct,
        "task_order": list(TASK_ORDER),
        "figure_count": len(list((output_dir / "figures").rglob("*.png"))),
        "files": [
            {
                "path": path.relative_to(output_dir).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in retained
            if path.name != "manifest.json"
        ],
    }
    manifest_path = output_dir / "manifest.json"
    _atomic_write_text(
        manifest_path,
        json.dumps(manifest_payload, indent=2, ensure_ascii=False),
    )
    outputs.append(manifest_path)
    return outputs

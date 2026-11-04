from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import yaml

BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parent
DATA = BUNDLE / "source_data"
OUT_SHARES = DATA / "Figure_S19_shares.csv"
OUT_PROTOCOL_SPLIT = DATA / "Figure_S19_protocol_split.csv"
OUT_EFFECTS = DATA / "Figure_S19_effects.csv"
OUT_DESCRIPTORS = DATA / "Figure_S19_descriptors.csv"
OUT_PERMUTATION = DATA / "Figure_S19_permutation.csv"
OUT_PROVENANCE = DATA / "provenance.json"
OUT_MANIFEST = BUNDLE / "source_manifest.yaml"
SHARE_DECIMALS = 4
ENVIRONMENT_COLUMNS = (
    "Rx",
    "Ry",
    "z_Rx",
    "z_Ry",
    "pattern_distance",
    "hhi",
    "top1_share",
    "composition_share",
)


def load_derivation(config_path: Path | None = None) -> dict:
    config_path = Path(config_path) if config_path else BUNDLE / "Figure_S19.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    derivation = dict(config["derivation"])
    derivation["_root"] = config_path.resolve().parent
    return derivation


def _upstream_path(derivation: dict) -> Path:
    path = (derivation["_root"] / derivation["upstream"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"upstream run table not found: {path}")
    return path


def _dummies(series: pd.Series, levels: list[str] | None = None) -> np.ndarray:
    """Indicator matrix, options given explicitly so the column order is fixed.

    The reference level is never passed in, which keeps the design full rank next
    to the intercept.
    """
    values = series.astype(str)
    if levels is None:
        levels = sorted(values.unique())[1:]
    return np.column_stack([(values == level).to_numpy(dtype=float) for level in levels])


def _weighted_r2(response: np.ndarray, blocks: list[np.ndarray], weight: np.ndarray) -> float:
    columns = [np.ones(len(response))] + [block for block in blocks if block.size]
    design = np.column_stack(columns)
    weighted = design * weight[:, None]
    coefficients = np.linalg.solve(design.T @ weighted, weighted.T @ response)
    residual = response - design @ coefficients
    centre = float((weight * response).sum() / weight.sum())
    total = float((weight * (response - centre) ** 2).sum())
    return 1.0 - float((weight * residual * residual).sum()) / total


def _shares(
    response: np.ndarray, task: np.ndarray, protocol: np.ndarray, weight: np.ndarray
) -> dict:
    """Two-block Shapley: order-free and exactly additive with the residual."""
    r2_task = _weighted_r2(response, [task], weight)
    r2_protocol = _weighted_r2(response, [protocol], weight)
    r2_full = _weighted_r2(response, [task, protocol], weight)
    task_share = 0.5 * r2_task + 0.5 * (r2_full - r2_protocol)
    protocol_share = 0.5 * r2_protocol + 0.5 * (r2_full - r2_task)
    return {
        "task_pct": round(100.0 * task_share, SHARE_DECIMALS),
        "protocol_pct": round(100.0 * protocol_share, SHARE_DECIMALS),
        "residual_pct": round(100.0 * (1.0 - r2_full), SHARE_DECIMALS),
        "task_nested_pct": round(100.0 * r2_task, SHARE_DECIMALS),
        "protocol_nested_pct": round(100.0 * (r2_full - r2_task), SHARE_DECIMALS),
        "r2_task": round(r2_task, SHARE_DECIMALS),
        "r2_protocol": round(r2_protocol, SHARE_DECIMALS),
        "r2_full": round(r2_full, SHARE_DECIMALS),
    }


def _protocol_split(
    response: np.ndarray, task: np.ndarray, indicators: dict[str, np.ndarray], weight: np.ndarray
) -> list[dict]:
    """Exact Shapley of the protocol block over its own members.

    The task block is always present as the structure prefix, so the children
    allocate the *parent* share instead of re-partitioning the whole variance.
    """
    names = list(indicators)
    size = len(names)
    if size > 20:
        raise ValueError(f"exact Shapley over {size} protocols is not tractable")
    weights = [_factorial(k) * _factorial(size - k - 1) / _factorial(size) for k in range(size)]
    base = _weighted_r2(response, [task], weight)
    values = np.empty(2**size)
    for mask in range(2**size):
        blocks = [indicators[names[i]] for i in range(size) if mask >> i & 1]
        values[mask] = _weighted_r2(response, [task] + blocks, weight)
    rows = []
    for index, name in enumerate(names):
        total = 0.0
        others = [i for i in range(size) if i != index]
        for subset in range(2 ** len(others)):
            members = [others[i] for i in range(len(others)) if subset >> i & 1]
            key = sum(1 << member for member in members)
            total += weights[len(members)] * (values[key | 1 << index] - values[key])
        rows.append(
            {
                "protocol": name,
                "share_pct": round(100.0 * total, SHARE_DECIMALS),
                "alone_pct": round(100.0 * (values[1 << index] - base), SHARE_DECIMALS),
            }
        )
    return rows


def _factorial(value: int) -> int:
    return math.factorial(value)


def _effects(frame: pd.DataFrame, derivation: dict) -> list[dict]:
    """Geometric-mean multiplier of each protocol against Random-CV, per axis.

    One log-ratio per task first (the task is the cluster), then the cluster mean
    is bootstrapped. ``angle`` is measured in the (log R_x, log R_y) plane, so 0
    degrees is a pure covariate push and 90 degrees a pure target push.
    """
    reference = derivation["reference_protocol"]
    responses = derivation["responses"]
    cluster_column = derivation["bootstrap"]["cluster"]
    seed = int(derivation["bootstrap"]["seed"])
    resamples = int(derivation["bootstrap"]["resamples"])
    protocols = list(derivation["protocols"])
    clusters = sorted(frame[cluster_column].unique())
    rng = np.random.default_rng(seed)
    rows = []
    for protocol in protocols:
        mask = frame["base_strategy"].isin([protocol, reference])
        subset = frame.loc[mask]
        per_task: dict[str, dict[str, np.ndarray]] = {key: {} for key in responses}
        for cluster in clusters:
            in_cluster = subset[subset[cluster_column] == cluster]
            treated = in_cluster[in_cluster["base_strategy"] == protocol]
            control = in_cluster[in_cluster["base_strategy"] == reference]
            if treated.empty or control.empty:
                continue
            for key, column in responses.items():
                per_task[key][cluster] = (
                    np.log(treated[column].to_numpy(dtype=float)).mean()
                    - np.log(control[column].to_numpy(dtype=float)).mean()
                )
        available = [
            cluster for cluster in clusters if all(cluster in per_task[key] for key in responses)
        ]
        if not available:
            raise ValueError(
                f"protocol '{protocol}' has no task with a paired reference observation"
            )
        picked = rng.integers(0, len(available), size=(resamples, len(available)))
        row: dict[str, object] = {
            "protocol": protocol,
            "reference": reference,
            "n_tasks": len(available),
            "n_environments": int((frame["base_strategy"] == protocol).sum()),
        }
        boot_points = {}
        for key, column in responses.items():
            deltas = np.array([per_task[key][cluster] for cluster in available])
            point = float(deltas.mean())
            boot = deltas[picked].mean(axis=1)
            low, high = np.percentile(boot, [2.5, 97.5])
            row[f"delta_log_{key}"] = round(point, SHARE_DECIMALS)
            row[f"ratio_{key}"] = round(float(np.exp(point)), SHARE_DECIMALS)
            row[f"ratio_{key}_low"] = round(float(np.exp(low)), SHARE_DECIMALS)
            row[f"ratio_{key}_high"] = round(float(np.exp(high)), SHARE_DECIMALS)
            row[f"p_{key}"] = round(_bootstrap_p(boot), SHARE_DECIMALS)
            row[f"geom_{column}"] = round(
                float(
                    np.exp(
                        frame.loc[frame["base_strategy"] == protocol, column].pipe(np.log).mean()
                    )
                ),
                SHARE_DECIMALS,
            )
            boot_points[key] = boot
        row["angle_deg"] = round(
            math.degrees(math.atan2(float(row["delta_log_ry"]), float(row["delta_log_rx"]))),
            SHARE_DECIMALS,
        )
        rows.append(row)
    return rows


def _bootstrap_p(boot: np.ndarray) -> float:
    """Two-sided bootstrap p for 'the multiplier differs from one'."""
    below = float((boot <= 0.0).mean())
    above = float((boot >= 0.0).mean())
    return min(1.0, 2.0 * min(below, above))


def _descriptors(
    frame: pd.DataFrame,
    derivation: dict,
    task: np.ndarray,
    protocol: np.ndarray,
    weight: np.ndarray,
) -> list[dict]:
    rows = []
    for column in derivation["descriptors"]:
        response = frame[column].to_numpy(dtype=float)
        shares = _shares(response, task, protocol, weight)
        rows.append(
            {
                "descriptor": column,
                "task_pct": shares["task_pct"],
                "protocol_pct": shares["protocol_pct"],
                "residual_pct": shares["residual_pct"],
            }
        )
    return rows


def _permutation(
    frame: pd.DataFrame,
    derivation: dict,
    response: np.ndarray,
    task_levels: list[str],
    protocol_levels: list[str],
    weight: np.ndarray,
    observed: float,
) -> dict:
    """Null distribution from relabelling protocols *within* each task.

    The design of the ladder (five Random-CV environments, five LOCO
    environments, one each for the other protocols, per task) is preserved, so
    the null asks whether the labels carry the severity variance or whether any
    relabelling would do.
    """
    seed = int(derivation["permutation"]["seed"])
    resamples = int(derivation["permutation"]["resamples"])
    rng = np.random.default_rng(seed)
    derivation["bootstrap"]["cluster"]
    task_block = _dummies(frame["task_id"], task_levels)
    null = np.empty(resamples)
    task_slices = [
        np.flatnonzero((frame["task_id"] == task).to_numpy())
        for task in sorted(frame["task_id"].unique())
    ]
    protocol_array = frame["base_strategy"].to_numpy()
    for draw in range(resamples):
        shuffled = protocol_array.copy()
        for index in task_slices:
            shuffled[index] = protocol_array[index][rng.permutation(len(index))]
        labels = pd.Series(shuffled)
        protocol_block = _dummies(labels, protocol_levels)
        null[draw] = _shares(response, task_block, protocol_block, weight)["protocol_pct"]
    exceed = int((null >= observed).sum())
    return {
        "observed_protocol_pct": round(observed, SHARE_DECIMALS),
        "null_mean_pct": round(float(null.mean()), SHARE_DECIMALS),
        "null_p95_pct": round(float(np.percentile(null, 95)), SHARE_DECIMALS),
        "p_value": round((1.0 + exceed) / (1.0 + resamples), 6),
        "resamples": resamples,
    }


def _environments(raw: pd.DataFrame, derivation: dict) -> pd.DataFrame:
    """Collapse the run table to one row per environment and assert it is legitimate."""
    unit = derivation["unit"]
    spread = raw.groupby(unit)[list(ENVIRONMENT_COLUMNS)].nunique().max()
    drifted = spread[spread > 1]
    if not drifted.empty:
        raise ValueError(
            f"these columns vary within one environment, so they are not environment-level quantities: {', '.join(drifted.index)}"
        )
    frame = raw.drop_duplicates(unit)[
        [unit, "task_id", "base_strategy", *ENVIRONMENT_COLUMNS]
    ].reset_index(drop=True)
    frame["cell"] = frame["task_id"].astype(str) + "|" + frame["base_strategy"].astype(str)
    return frame


def _weight(frame: pd.DataFrame, mode: str) -> np.ndarray:
    if mode == "env":
        return np.ones(len(frame))
    if mode == "cell":
        counts = frame.groupby("cell")["cell"].transform("size").to_numpy(dtype=float)
        weight = 1.0 / counts
        return weight / weight.mean()
    raise ValueError(f"unknown weighting '{mode}'")


def _scale(response: np.ndarray, scale: str) -> np.ndarray:
    if scale == "raw":
        return response
    if scale == "log":
        if (response <= 0).any():
            raise ValueError("log scale requested but a severity value is not positive")
        return np.log(response)
    raise ValueError(f"unknown scale '{scale}'")


def main(config_path: Path | None = None) -> None:
    derivation = load_derivation(config_path)
    upstream = _upstream_path(derivation)
    raw = pd.read_csv(upstream, encoding="utf-8-sig")
    frame = _environments(raw, derivation)
    reference = derivation["reference_protocol"]
    protocols = list(derivation["protocols"])
    if reference in protocols:
        raise ValueError("the reference protocol cannot also be a decomposed protocol")
    observed_protocols = set(frame["base_strategy"].unique())
    missing = observed_protocols - set(protocols) - {reference}
    if missing:
        raise ValueError(f"protocols present upstream but not configured: {sorted(missing)}")
    task_levels = sorted(frame["task_id"].unique())[1:]
    protocol_levels = list(protocols)
    task_block = _dummies(frame["task_id"], task_levels)
    shares_rows: list[dict] = []
    split_rows: list[dict] = []
    descriptor_rows: list[dict] = []
    permutation_rows: list[dict] = []
    primary = derivation["primary"]
    for design in derivation["designs"]:
        weight = _weight(frame, design["weight"])
        protocol_block = _dummies(frame["base_strategy"], protocol_levels)
        for key, column in derivation["responses"].items():
            response = _scale(frame[column].to_numpy(dtype=float), design["scale"])
            shares = _shares(response, task_block, protocol_block, weight)
            shares_rows.append(
                {
                    "design": design["key"],
                    "response": key,
                    "scale": design["scale"],
                    "weight": design["weight"],
                    "n_environments": len(frame),
                    "n_cells": int(frame["cell"].nunique()),
                    **shares,
                }
            )
            indicators = {
                name: _dummies(frame["base_strategy"], [name]) for name in protocol_levels
            }
            children = _protocol_split(response, task_block, indicators, weight)
            for row in children:
                counts = frame.loc[frame["base_strategy"] == row["protocol"], "cell"].nunique()
                split_rows.append(
                    {
                        "design": design["key"],
                        "response": key,
                        "n_environments": len(frame),
                        "protocol": row["protocol"],
                        "share_pct": row["share_pct"],
                        "alone_pct": row["alone_pct"],
                        "share_of_block_pct": round(
                            100.0 * row["share_pct"] / shares["protocol_pct"], SHARE_DECIMALS
                        )
                        if shares["protocol_pct"]
                        else 0.0,
                        "env_cells": int(counts),
                    }
                )
            child_sum = sum(row["share_pct"] for row in children)
            if abs(child_sum - shares["protocol_pct"]) > 0.01:
                raise ValueError(
                    f"design '{design['key']}', response '{key}': protocol children sum to {child_sum:.4f} % but the parent block is {shares['protocol_pct']:.4f} %; the within-block Shapley allocation is broken"
                )
            if design["key"] == primary:
                permutation = _permutation(
                    frame,
                    derivation,
                    response,
                    task_levels,
                    protocol_levels,
                    weight,
                    shares["protocol_pct"],
                )
                permutation_rows.append({"design": design["key"], "response": key, **permutation})
            if design["key"] == primary and key == next(iter(derivation["responses"])):
                descriptor_rows.extend(
                    {"design": design["key"], **row}
                    for row in _descriptors(frame, derivation, task_block, protocol_block, weight)
                )
    effects_rows = _effects(frame, derivation)
    DATA.mkdir(parents=True, exist_ok=True)
    shares_frame = pd.DataFrame(shares_rows)
    split_frame = pd.DataFrame(split_rows)
    effects_frame = pd.DataFrame(effects_rows)
    descriptor_frame = pd.DataFrame(descriptor_rows)
    permutation_frame = pd.DataFrame(permutation_rows)
    shares_frame.to_csv(OUT_SHARES, index=False)
    split_frame.to_csv(OUT_PROTOCOL_SPLIT, index=False)
    effects_frame.to_csv(OUT_EFFECTS, index=False)
    descriptor_frame.to_csv(OUT_DESCRIPTORS, index=False)
    permutation_frame.to_csv(OUT_PERMUTATION, index=False)
    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "upstream": str(upstream.relative_to(ROOT)).replace("\\", "/"),
        "upstream_sha256": hashlib.sha256(upstream.read_bytes()).hexdigest(),
        "upstream_rows": len(raw),
        "analysis_unit": derivation["unit"],
        "n_environments": len(frame),
        "n_cells": int(frame["cell"].nunique()),
        "responses": derivation["responses"],
        "reference_protocol": reference,
        "protocols": protocols,
        "designs": derivation["designs"],
        "primary_design": primary,
        "estimator": "weighted OLS with intercept; R^2 = 1 - SS_res / SS_tot with the weighted mean. Task and protocol enter as two blocks, so the reported shares are the two-block Shapley values and Task + Protocol + Residual = 100 % by construction.",
        "protocol_split": {
            "allocator": "exact Shapley within the protocol block, task prefix always present",
            "sums_to_parent": True,
            "subsets": 2 ** len(protocols),
        },
        "bootstrap": derivation["bootstrap"],
        "permutation": {
            "resamples": derivation["permutation"]["resamples"],
            "scheme": "protocol labels permuted within each task, ladder design preserved",
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "git_revision": _git_revision(),
    }
    OUT_PROVENANCE.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "figure": "Figure_S19",
        "derived_by": "derive_source_data.py",
        "upstream": provenance["upstream"],
        "files": {},
    }
    for path in (
        OUT_SHARES,
        OUT_PROTOCOL_SPLIT,
        OUT_EFFECTS,
        OUT_DESCRIPTORS,
        OUT_PERMUTATION,
        OUT_PROVENANCE,
    ):
        manifest["files"][path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
    OUT_MANIFEST.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    _report(shares_frame, split_frame, effects_frame, descriptor_frame, permutation_frame, primary)


def _git_revision() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=BUNDLE,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return completed.stdout.strip() or None


def _report(
    shares: pd.DataFrame,
    split: pd.DataFrame,
    effects: pd.DataFrame,
    descriptors: pd.DataFrame,
    permutation: pd.DataFrame,
    primary: str,
) -> None:
    print(f"\nseverity variance shares (n = {int(shares['n_environments'].iloc[0])} environments)")
    print(
        f"   {'design':<9s} {'resp':<4s} {'task':>6s} {'protocol':>9s} {'residual':>9s}   (nested task / protocol)"
    )
    for row in shares.itertuples():
        marker = "*" if row.design == primary else " "
        print(
            f"{marker}  {row.design:<9s} {row.response:<4s} {row.task_pct:6.2f} {row.protocol_pct:9.2f} {row.residual_pct:9.2f}   ({row.task_nested_pct:.2f} / {row.protocol_nested_pct:.2f})"
        )
    for design in [primary] + [key for key in shares["design"].unique() if key != primary]:
        for response in shares["response"].unique():
            rows = split[(split["design"] == design) & (split["response"] == response)].sort_values(
                "share_pct", ascending=False
            )
            parent = shares.loc[
                (shares["design"] == design) & (shares["response"] == response), "protocol_pct"
            ].iloc[0]
            print(
                f"\n[{design}/{response}] protocol block split, parent {parent:.2f} % (sum {rows['share_pct'].sum():.2f} %)"
            )
            for row in rows.itertuples():
                print(
                    f"   {row.protocol:<22s} share {row.share_pct:6.3f} % ({row.share_of_block_pct:5.1f} % of block) | alone {row.alone_pct:6.3f} % | {row.env_cells:3d} cells"
                )
    print("\nseverity multiplier vs Random-CV (geometric mean, task-cluster bootstrap)")
    print(f"   {'protocol':<22s} {'R_x':>16s} {'R_y':>16s} {'angle':>7s}")
    for row in effects.itertuples():
        print(
            f"   {row.protocol:<22s} {row.ratio_rx:6.2f} [{row.ratio_rx_low:5.2f},{row.ratio_rx_high:6.2f}] {row.ratio_ry:6.2f} [{row.ratio_ry_low:5.2f},{row.ratio_ry_high:6.2f}] {row.angle_deg:7.1f}"
        )
    print(f"\nblock shares of the four shift descriptors [{descriptors['design'].iloc[0]}]")
    for row in descriptors.itertuples():
        print(
            f"   {row.descriptor:<20s} task {row.task_pct:6.2f} %  protocol {row.protocol_pct:6.2f} %"
        )
    print("\nwithin-task protocol relabelling null")
    for row in permutation.itertuples():
        print(
            f"   {row.response}: observed {row.observed_protocol_pct:6.2f} % | null {row.null_mean_pct:6.2f} % (95th {row.null_p95_pct:6.2f} %) | p = {row.p_value:.5f}"
        )

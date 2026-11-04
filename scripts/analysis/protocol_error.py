from __future__ import annotations

import hashlib
import json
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
OUT_DECOMPOSITION = DATA / "Figure_S17_decomposition.csv"
OUT_DIRECT = DATA / "Figure_S17_direct.csv"
OUT_SHAPLEY = DATA / "Figure_S17_shapley.csv"
OUT_EFFECTS = DATA / "Figure_S17_protocol_effects.csv"
OUT_PROTOCOL_SPLIT = DATA / "Figure_S17_protocol_split.csv"
OUT_PROVENANCE = DATA / "provenance.json"
OUT_MANIFEST = BUNDLE / "source_manifest.yaml"
SHARE_DECIMALS = 4


def load_derivation(config_path: Path | None = None) -> dict:
    config_path = Path(config_path) if config_path else BUNDLE / "Figure_S17.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    derivation = dict(config["derivation"])
    derivation["_root"] = config_path.resolve().parent
    return derivation


def _upstream_path(derivation: dict) -> Path:
    path = (derivation["_root"] / derivation["upstream"]).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"upstream run table not found: {path}")
    return path


def _dummies(series: pd.Series) -> np.ndarray:
    """Treatment-coded indicator matrix (first level dropped, intercept added by the caller)."""
    return pd.get_dummies(series.astype(str), drop_first=True).to_numpy(dtype=float)


def _design(response: np.ndarray, blocks: list[np.ndarray]) -> np.ndarray:
    columns = [np.ones(len(response))] + [b for b in blocks if b.size]
    return np.column_stack(columns)


def _r2(response: np.ndarray, blocks: list[np.ndarray]) -> float:
    design = _design(response, blocks)
    coefficients, *_ = np.linalg.lstsq(design, response, rcond=None)
    residual = response - design @ coefficients
    total = float(((response - response.mean()) ** 2).sum())
    return 1.0 - float(residual @ residual) / total


def _block_matrix(frame: pd.DataFrame, blocks: list[dict]) -> dict[str, np.ndarray]:
    matrices = {}
    for block in blocks:
        if block["kind"] == "category":
            matrices[block["name"]] = _dummies(frame[block["column"]])
        else:
            matrices[block["name"]] = frame[block["column"]].to_numpy(dtype=float)[:, None]
    return matrices


def _nested_shares(
    response: np.ndarray, blocks: list[dict], matrices: dict[str, np.ndarray]
) -> list[dict]:
    rows = []
    stacked: list[np.ndarray] = []
    previous = 0.0
    for block in blocks:
        stacked.append(matrices[block["name"]])
        current = _r2(response, stacked)
        rows.append(
            {
                "block": block["name"],
                "role": block["role"],
                "share_pct": round((current - previous) * 100.0, SHARE_DECIMALS),
                "r2_cumulative": round(current, SHARE_DECIMALS),
            }
        )
        previous = current
    rows.append(
        {
            "block": "Residual",
            "role": "residual",
            "share_pct": round((1.0 - previous) * 100.0, SHARE_DECIMALS),
            "r2_cumulative": 1.0,
        }
    )
    return rows


def _shapley(
    response: np.ndarray, blocks: list[dict], matrices: dict[str, np.ndarray]
) -> list[dict]:
    """Exact Shapley decomposition of R^2 over the named blocks (2^n subsets)."""
    names = [b["name"] for b in blocks]
    count = len(names)
    cache: dict[int, float] = {0: 0.0}
    for mask in range(1, 1 << count):
        chosen = [matrices[names[i]] for i in range(count) if mask >> i & 1]
        cache[mask] = _r2(response, chosen)
    weight_for = {}
    for size in range(count):
        weight_for[size] = _factorial(size) * _factorial(count - size - 1) / _factorial(count)
    shares = []
    for index, name in enumerate(names):
        bit = 1 << index
        total = 0.0
        for mask in range(1 << count):
            if mask & bit:
                continue
            total += weight_for[_bit_count(mask)] * (cache[mask | bit] - cache[mask])
        shares.append(
            {
                "block": name,
                "role": blocks[index]["role"],
                "share_pct": round(total * 100.0, SHARE_DECIMALS),
            }
        )
    shares.append(
        {
            "block": "Residual",
            "role": "residual",
            "share_pct": round((1.0 - cache[(1 << count) - 1]) * 100.0, SHARE_DECIMALS),
        }
    )
    return shares


def _factorial(n: int) -> int:
    value = 1
    for step in range(2, n + 1):
        value *= step
    return value


def _bit_count(mask: int) -> int:
    return mask.bit_count()


def _protocol_split(
    frame: pd.DataFrame, response: np.ndarray, blocks: list[dict], matrices: dict[str, np.ndarray]
) -> list[dict]:
    """Split the protocol block into its individual protocols by exact Shapley.

    The players are the protocol's own indicator columns; the structure blocks
    (task and model identity) are held in the base set, exactly as in the prefix
    of the nested decomposition. By Shapley efficiency the children therefore
    sum to the R^2 increment of the whole protocol block over the structure
    baseline - that is, to the protocol share of the nested decomposition - so
    the child rows add up to the parent bar instead of re-partitioning 100%.

    ``alone_pct`` is the simpler one-at-a-time reading (protocol added on top of
    the structure baseline, nothing else in the model) and is reported next to
    the Shapley share because the two differ where protocols share variance.
    """
    protocol_block = next(block for block in blocks if block["role"] == "protocol")
    base = [matrices[block["name"]] for block in blocks if block["role"] == "structure"]
    labels = frame[protocol_block["column"]].to_numpy()
    levels = sorted(set(labels))
    players = {level: (labels == level).astype(float)[:, None] for level in levels}
    count = len(levels)
    baseline = _r2(response, base)
    cache: dict[int, float] = {0: baseline}
    for mask in range(1, 1 << count):
        chosen = [players[levels[i]] for i in range(count) if mask >> i & 1]
        cache[mask] = _r2(response, base + chosen)
    rows = []
    for index, level in enumerate(levels):
        bit = 1 << index
        total = 0.0
        for mask in range(1 << count):
            if mask & bit:
                continue
            size = _bit_count(mask)
            weight = _factorial(size) * _factorial(count - size - 1) / _factorial(count)
            total += weight * (cache[mask | bit] - cache[mask])
        rows.append(
            {
                "protocol": level,
                "share_pct": round(total * 100.0, SHARE_DECIMALS),
                "alone_pct": round((cache[bit] - baseline) * 100.0, SHARE_DECIMALS),
                "env_cells": len(set(frame.loc[labels == level, "environment_id"])),
                "n_rows": int((labels == level).sum()),
            }
        )
    rows.sort(key=lambda row: row["share_pct"], reverse=True)
    return rows


def _direct_mediated(
    response: np.ndarray, blocks: list[dict], matrices: dict[str, np.ndarray]
) -> list[dict]:
    structure = [matrices[b["name"]] for b in blocks if b["role"] == "structure"]
    protocol = [matrices[b["name"]] for b in blocks if b["role"] == "protocol"]
    covariates = [matrices[b["name"]] for b in blocks if b["role"] == "covariate"]
    r2_structure = _r2(response, structure)
    r2_with_protocol = _r2(response, structure + protocol)
    r2_with_covariates = _r2(response, structure + covariates)
    r2_full = _r2(response, structure + protocol + covariates)
    total = r2_with_protocol - r2_structure
    direct = r2_full - r2_with_covariates
    shared = total - direct
    return [
        {"metric": "r2_structure_only", "value": round(r2_structure, SHARE_DECIMALS)},
        {"metric": "r2_with_protocol", "value": round(r2_with_protocol, SHARE_DECIMALS)},
        {"metric": "r2_with_covariates", "value": round(r2_with_covariates, SHARE_DECIMALS)},
        {"metric": "r2_full", "value": round(r2_full, SHARE_DECIMALS)},
        {"metric": "protocol_total", "value": round(total, SHARE_DECIMALS)},
        {"metric": "protocol_direct", "value": round(direct, SHARE_DECIMALS)},
        {"metric": "protocol_shared", "value": round(shared, SHARE_DECIMALS)},
        {
            "metric": "protocol_mediated_fraction",
            "value": round(shared / total, SHARE_DECIMALS) if total else 0.0,
        },
        {"metric": "protocol_total_pct", "value": round(total * 100.0, SHARE_DECIMALS)},
        {"metric": "protocol_direct_pct", "value": round(direct * 100.0, SHARE_DECIMALS)},
        {"metric": "protocol_shared_pct", "value": round(shared * 100.0, SHARE_DECIMALS)},
        {"metric": "residual", "value": round(1.0 - r2_full, SHARE_DECIMALS)},
        {"metric": "n_runs", "value": float(len(response))},
    ]


def _protocol_effects(frame: pd.DataFrame, reference: str, seed: int, resamples: int) -> list[dict]:
    """Paired effect size of each protocol against the reference, one ratio per task x model cell."""
    cells = frame.pivot_table(
        index=["task_id", "model_id"], columns="base_strategy", values="nrmse", aggfunc="mean"
    )
    protocols = [column for column in cells.columns if column != reference]
    reference_values = cells[reference]
    rng = np.random.default_rng(seed)
    tasks = frame["task_id"].unique()
    cell_tasks = cells.index.get_level_values("task_id")
    rows = []
    for protocol in protocols:
        values = cells[protocol]
        complete = values.notna() & reference_values.notna()
        ratio = values[complete] / reference_values[complete]
        log_ratio = np.log(ratio.to_numpy(dtype=float))
        point = float(np.exp(log_ratio.mean()))
        boot = np.empty(resamples)
        cluster_tasks = cell_tasks[complete].to_numpy()
        for draw in range(resamples):
            picked = rng.choice(tasks, size=len(tasks), replace=True)
            sample = []
            for task in picked:
                mask = cluster_tasks == task
                if mask.any():
                    sample.append(log_ratio[mask])
            boot[draw] = np.exp(np.concatenate(sample).mean())
        low, high = np.percentile(boot, [2.5, 97.5])
        worse = int((ratio > 1).sum())
        sign_test = _sign_test(worse, int(complete.sum()))
        rows.append(
            {
                "protocol": protocol,
                "reference": reference,
                "cells": int(complete.sum()),
                "geom_mean_ratio": round(point, 4),
                "ci_low": round(float(low), 4),
                "ci_high": round(float(high), 4),
                "cells_worse": worse,
                "sign_test_p": round(sign_test, 6),
                "mean_nrmse": round(
                    float(frame.loc[frame["base_strategy"] == protocol, "nrmse"].mean()), 4
                ),
            }
        )
    reference_mean = float(frame.loc[frame["base_strategy"] == reference, "nrmse"].mean())
    rows.append(
        {
            "protocol": reference,
            "reference": reference,
            "cells": int(reference_values.notna().sum()),
            "geom_mean_ratio": 1.0,
            "ci_low": 1.0,
            "ci_high": 1.0,
            "cells_worse": 0,
            "sign_test_p": 1.0,
            "mean_nrmse": round(reference_mean, 4),
        }
    )
    order = {name: index for index, name in enumerate([reference] + protocols)}
    return sorted(rows, key=lambda row: order[row["protocol"]])


def _sign_test(wins: int, total: int) -> float:
    """Two-sided exact binomial sign test."""
    if total == 0:
        return 1.0
    from math import comb

    tail = sum(comb(total, k) for k in range(min(wins, total - wins) + 1)) / 2**total
    return min(1.0, 2.0 * tail)


def main(config_path: Path | None = None) -> None:
    derivation = load_derivation(config_path)
    upstream = _upstream_path(derivation)
    raw = pd.read_csv(upstream, encoding="utf-8-sig")
    response_column = derivation["response"]
    blocks = derivation["blocks"]
    scopes = derivation["scopes"]
    decomposition_rows: list[dict] = []
    shapley_rows: list[dict] = []
    direct_rows: list[dict] = []
    effects_rows: list[dict] = []
    split_rows: list[dict] = []
    for scope, excluded in scopes.items():
        frame = raw[~raw["base_strategy"].isin(list(excluded or []))].copy()
        if frame.empty:
            raise ValueError(f"scope '{scope}' excludes every run")
        response = frame[response_column].to_numpy(dtype=float)
        matrices = _block_matrix(frame, blocks)
        for row in _nested_shares(response, blocks, matrices):
            decomposition_rows.append({"scope": scope, "n_runs": len(frame), **row})
        for row in _shapley(response, blocks, matrices):
            shapley_rows.append({"scope": scope, "n_runs": len(frame), **row})
        children = _protocol_split(frame, response, blocks, matrices)
        parent_share = next(
            row["share_pct"]
            for row in decomposition_rows
            if row["scope"] == scope and row["role"] == "protocol"
        )
        child_sum = sum(row["share_pct"] for row in children)
        if abs(child_sum - parent_share) > 0.01:
            raise ValueError(
                f"scope '{scope}': protocol children sum to {child_sum:.4f} % but the parent block is {parent_share:.4f} %; the within-block Shapley allocation is broken"
            )
        for row in children:
            split_rows.append({"scope": scope, "n_runs": len(frame), **row})
        for row in _direct_mediated(response, blocks, matrices):
            direct_rows.append({"scope": scope, "n_runs": len(frame), **row})
        bootstrap = derivation["bootstrap"]
        if derivation["reference_protocol"] in set(frame["base_strategy"]):
            for row in _protocol_effects(
                frame, derivation["reference_protocol"], bootstrap["seed"], bootstrap["resamples"]
            ):
                effects_rows.append({"scope": scope, "n_runs": len(frame), **row})
    DATA.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(decomposition_rows).to_csv(OUT_DECOMPOSITION, index=False)
    pd.DataFrame(shapley_rows).to_csv(OUT_SHAPLEY, index=False)
    pd.DataFrame(direct_rows).to_csv(OUT_DIRECT, index=False)
    pd.DataFrame(effects_rows).to_csv(OUT_EFFECTS, index=False)
    pd.DataFrame(split_rows).to_csv(OUT_PROTOCOL_SPLIT, index=False)
    provenance = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "upstream": str(upstream.relative_to(ROOT)).replace("\\", "/"),
        "upstream_sha256": hashlib.sha256(upstream.read_bytes()).hexdigest(),
        "upstream_rows": len(raw),
        "response": response_column,
        "block_order": [block["name"] for block in blocks],
        "scopes": {scope: list(excluded or []) for scope, excluded in scopes.items()},
        "estimator": "OLS with intercept via numpy.linalg.lstsq; R^2 = 1 - SS_res / SS_tot",
        "shapley_subsets": 2 ** len(blocks),
        "protocol_split": {
            "allocator": "exact Shapley within the protocol block, structure prefix always present",
            "sums_to_parent": True,
            "subsets": "2 ** number of protocols per scope",
        },
        "bootstrap": derivation["bootstrap"],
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
        "figure": "Figure_S17",
        "derived_by": "derive_source_data.py",
        "upstream": provenance["upstream"],
        "files": {},
    }
    for path in (
        OUT_DECOMPOSITION,
        OUT_DIRECT,
        OUT_SHAPLEY,
        OUT_EFFECTS,
        OUT_PROTOCOL_SPLIT,
        OUT_PROVENANCE,
    ):
        manifest["files"][path.name] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size,
        }
    OUT_MANIFEST.write_text(
        yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    _report(
        pd.DataFrame(decomposition_rows),
        pd.DataFrame(shapley_rows),
        pd.DataFrame(direct_rows),
        pd.DataFrame(effects_rows),
        pd.DataFrame(split_rows),
    )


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
    decomposition: pd.DataFrame,
    shapley: pd.DataFrame,
    direct: pd.DataFrame,
    effects: pd.DataFrame,
    split: pd.DataFrame,
) -> None:
    for scope in decomposition["scope"].unique():
        rows = decomposition[decomposition["scope"] == scope]
        print(f"\n[{scope}] nested R^2 decomposition (n = {int(rows['n_runs'].iloc[0])})")
        for row in rows.itertuples():
            print(
                f"   {row.block:<16s} {row.share_pct:7.3f} %   cumulative R^2 {row.r2_cumulative:.4f}"
            )
        print(f"   {'sum':<16s} {rows['share_pct'].sum():7.3f} %")
        other = shapley[shapley["scope"] == scope]
        print(
            "   Shapley (order-free): "
            + ", ".join(
                f"{r.block} {r.share_pct:.2f}" for r in other.itertuples() if r.block != "Residual"
            )
        )
        metrics = direct[direct["scope"] == scope].set_index("metric")["value"]
        print(
            f"   protocol total {metrics['protocol_total_pct']:.2f} % | direct {metrics['protocol_direct_pct']:.2f} % | shared {metrics['protocol_shared_pct']:.2f} % ({metrics['protocol_mediated_fraction'] * 100:.1f} % mediated)"
        )
        block = split[split["scope"] == scope]
        print(
            f"   protocol block split (Shapley within block, sums to {block['share_pct'].sum():.2f} %):"
        )
        for row in block.itertuples():
            print(
                f"      {row.protocol:<22s} share {row.share_pct:6.3f} % | alone {row.alone_pct:6.3f} % | {row.env_cells:3d} environments, {row.n_rows:4d} runs"
            )
    print("\nprotocol ladder vs reference (geometric mean ratio of cell NRMSE)")
    for scope in effects["scope"].unique():
        subset = effects[effects["scope"] == scope]
        print(f"   [{scope}]")
        for row in subset.itertuples():
            print(
                f"      {row.protocol:<12s} mean {row.mean_nrmse:.3f} | ratio {row.geom_mean_ratio:.3f} [{row.ci_low:.3f}, {row.ci_high:.3f}] | worse {row.cells_worse}/{row.cells} | p {row.sign_test_p:.1e}"
            )

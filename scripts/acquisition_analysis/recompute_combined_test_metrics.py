from __future__ import annotations

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_PROJECT_ROOT))
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from scripts.acquisition_analysis.backfill_split_closure import (  # noqa: E402
    reconstruct_selected_states,
)
from wax.acquisition.manifests import ManifestBundle  # noqa: E402
from wax.acquisition.models import TrainOnlyPreprocessor  # noqa: E402
from wax.acquisition.policies import wax_distance  # noqa: E402
from wax.acquisition.runner import discover_bundles  # noqa: E402
from wax.acquisition.schema import (  # noqa: E402
    ModelComparisonConfig,
    atomic_json,
    load_model_comparison_config,
)


OUTPUT_COLUMNS = (
    "trajectory_id",
    "manifest_id",
    "task_id",
    "loco_cluster",
    "partition_seed",
    "model_name",
    "policy",
    "acquisition_seed",
    "round",
    "budget_count",
    "budget_fraction",
    "pool_size_initial",
    "ood_evaluation_size",
    "randcv_test_size",
    "combined_test_size",
    "combined_mae",
    "relative_combined_mae",
    "wx_combined_reference",
    "wx_combined_closure",
    "selected_ids_hash",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def _preprocessor(config: ModelComparisonConfig) -> TrainOnlyPreprocessor:
    return TrainOnlyPreprocessor(
        missing=config.preprocessing.missing,
        variance_floor_abs=config.preprocessing.variance_floor_abs,
        variance_floor_rel=config.preprocessing.variance_floor_rel,
    )


def _manifest_combined_geometry(
    bundle: ManifestBundle,
    states: Iterable[tuple[str, tuple[str, ...]]],
    config: ModelComparisonConfig,
) -> list[dict[str, object]]:
    if set(bundle.manifest.evaluation_ids) & set(bundle.manifest.randcv_ids):
        raise RuntimeError("OOD evaluation and RandCV test IDs overlap")
    preprocessor = _preprocessor(config)
    t0_features = bundle.features(bundle.t0)
    preprocessor.fit(t0_features)
    combined_test_x = pd.concat(
        [
            preprocessor.transform(bundle.features(bundle.evaluation)),
            preprocessor.transform(bundle.features(bundle.randcv)),
        ],
        axis=0,
    )
    expected_size = len(bundle.evaluation) + len(bundle.randcv)
    if len(combined_test_x) != expected_size or combined_test_x.index.duplicated().any():
        raise RuntimeError("combined test feature matrix does not preserve disjoint sample IDs")
    records: list[dict[str, object]] = []
    for selected_hash, selected_ids in states:
        selected_x = (
            bundle.features(bundle.pool.loc[list(selected_ids)])
            if selected_ids
            else t0_features.iloc[:0]
        )
        train_raw_x = pd.concat([t0_features, selected_x], axis=0)
        train_x = preprocessor.transform(train_raw_x)
        records.append(
            {
                "manifest_id": bundle.manifest.manifest_id,
                "selected_ids_hash": selected_hash,
                "selected_count": len(selected_ids),
                "combined_test_size_geometry": expected_size,
                "wx_combined_reference": wax_distance(
                    train_x,
                    combined_test_x,
                    config.wax,
                ),
            }
        )
    return records


def recompute_combined_geometry(
    states: Mapping[tuple[str, str], tuple[str, ...]],
    bundles_by_manifest: Mapping[str, ManifestBundle],
    config: ModelComparisonConfig,
    *,
    max_workers: int,
) -> pd.DataFrame:
    by_manifest: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    for (manifest_id, selected_hash), selected_ids in states.items():
        by_manifest.setdefault(manifest_id, []).append((selected_hash, selected_ids))
    records: list[dict[str, object]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _manifest_combined_geometry,
                bundles_by_manifest[manifest_id],
                sorted(items, key=lambda item: (len(item[1]), item[0])),
                config,
            ): manifest_id
            for manifest_id, items in sorted(by_manifest.items())
        }
        for future in as_completed(futures):
            records.extend(future.result())
    geometry = pd.DataFrame.from_records(records).sort_values(
        ["manifest_id", "selected_count", "selected_ids_hash"]
    )
    if len(geometry) != len(states):
        raise RuntimeError("combined geometry did not return every selected-ID state")
    if geometry.duplicated(["manifest_id", "selected_ids_hash"]).any():
        raise RuntimeError("combined geometry contains duplicate states")
    return geometry.reset_index(drop=True)


def build_combined_test_metrics(
    runs: pd.DataFrame,
    geometry: pd.DataFrame,
) -> pd.DataFrame:
    required = {
        "trajectory_id",
        "manifest_id",
        "task_id",
        "loco_cluster",
        "partition_seed",
        "model_name",
        "policy",
        "acquisition_seed",
        "round",
        "budget_count",
        "budget_fraction",
        "pool_size_initial",
        "evaluation_size",
        "randcv_size",
        "mae",
        "randcv_mae",
        "selected_ids_hash",
    }
    missing = sorted(required.difference(runs.columns))
    if missing:
        raise ValueError(f"model acquisition runs are missing columns: {missing}")
    output = runs[
        [
            "trajectory_id",
            "manifest_id",
            "task_id",
            "loco_cluster",
            "partition_seed",
            "model_name",
            "policy",
            "acquisition_seed",
            "round",
            "budget_count",
            "budget_fraction",
            "pool_size_initial",
            "evaluation_size",
            "randcv_size",
            "mae",
            "randcv_mae",
            "selected_ids_hash",
        ]
    ].copy()
    output = output.merge(
        geometry,
        on=["manifest_id", "selected_ids_hash"],
        how="left",
        validate="many_to_one",
    )
    if output[["wx_combined_reference", "combined_test_size_geometry"]].isna().any().any():
        raise RuntimeError("one or more run rows have no combined geometry state")
    output["combined_test_size"] = output["evaluation_size"] + output["randcv_size"]
    if not output["combined_test_size"].eq(output["combined_test_size_geometry"]).all():
        raise RuntimeError("combined test size differs between run metadata and geometry")
    output["combined_mae"] = (
        output["evaluation_size"] * output["mae"]
        + output["randcv_size"] * output["randcv_mae"]
    ) / output["combined_test_size"]
    mae_baseline = output[output["budget_count"].eq(0)][
        ["trajectory_id", "combined_mae"]
    ].rename(columns={"combined_mae": "combined_mae_budget0"})
    if mae_baseline["trajectory_id"].duplicated().any():
        raise RuntimeError("trajectory has more than one budget-0 combined MAE")
    output = output.merge(mae_baseline, on="trajectory_id", how="left", validate="many_to_one")
    if (output["combined_mae_budget0"] <= 0).any():
        raise RuntimeError("budget-0 combined MAE must be positive")
    output["relative_combined_mae"] = (
        output["combined_mae"] / output["combined_mae_budget0"]
    )
    wx_baseline = geometry[geometry["selected_count"].eq(0)][
        ["manifest_id", "wx_combined_reference"]
    ].rename(columns={"wx_combined_reference": "wx_combined_budget0"})
    if wx_baseline["manifest_id"].duplicated().any():
        raise RuntimeError("manifest has more than one budget-0 combined W_x")
    output = output.merge(wx_baseline, on="manifest_id", how="left", validate="many_to_one")
    if (output["wx_combined_budget0"] <= 0).any():
        raise RuntimeError("budget-0 combined W_x must be positive")
    output["wx_combined_closure"] = (
        1.0 - output["wx_combined_reference"] / output["wx_combined_budget0"]
    )
    output = output.rename(
        columns={
            "evaluation_size": "ood_evaluation_size",
            "randcv_size": "randcv_test_size",
        }
    )
    output = output.loc[:, OUTPUT_COLUMNS].sort_values(
        ["trajectory_id", "round", "budget_count"]
    )
    numeric = [
        "combined_mae",
        "relative_combined_mae",
        "wx_combined_reference",
        "wx_combined_closure",
    ]
    if not np.isfinite(output[numeric].to_numpy(dtype=float)).all():
        raise RuntimeError("combined-test metrics contain non-finite values")
    budget_zero = output[output["budget_count"].eq(0)]
    if not np.allclose(budget_zero["relative_combined_mae"], 1.0, atol=1e-12, rtol=0):
        raise RuntimeError("budget-0 relative combined MAE is not one")
    if not np.allclose(budget_zero["wx_combined_closure"], 0.0, atol=1e-12, rtol=0):
        raise RuntimeError("budget-0 combined closure is not zero")
    return output.reset_index(drop=True)


def recompute_combined_test_metrics(
    config: ModelComparisonConfig,
    output_path: str | Path,
    audit_path: str | Path,
    *,
    max_workers: int,
) -> Path:
    root = config.output_dir
    runs_path = root / "model_acquisition_runs.csv"
    runs = pd.read_csv(runs_path, dtype={"selected_ids_hash": str})
    bundles = discover_bundles(config)
    bundles_by_manifest = {bundle.manifest.manifest_id: bundle for bundle in bundles}
    states = reconstruct_selected_states(runs, bundles_by_manifest)
    geometry = recompute_combined_geometry(
        states,
        bundles_by_manifest,
        config,
        max_workers=max_workers,
    )
    metrics = build_combined_test_metrics(runs, geometry)
    output = Path(output_path)
    _atomic_csv(output, metrics)
    audit = {
        "status": "passed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "definition": "sample-level concatenation of OOD evaluation and RandCV test",
        "sample_weighting": "uniform over all concatenated test samples",
        "combined_mae_formula": "(n_ood*mae_ood+n_randcv*mae_randcv)/(n_ood+n_randcv)",
        "combined_closure_formula": "1-Wx(train,concat(ood,randcv))/Wx(T0,concat(ood,randcv))",
        "preprocessor_fit_scope": "T0 only, frozen across budgets",
        "ot_solver": config.wax.solver,
        "manifest_count": len(bundles_by_manifest),
        "trajectory_count": int(metrics["trajectory_id"].nunique()),
        "run_row_count": len(metrics),
        "geometry_state_count": len(geometry),
        "combined_test_size_min": int(metrics["combined_test_size"].min()),
        "combined_test_size_max": int(metrics["combined_test_size"].max()),
        "budget_zero_relative_mae_max_error": float(
            np.abs(
                metrics.loc[metrics["budget_count"].eq(0), "relative_combined_mae"] - 1.0
            ).max()
        ),
        "budget_zero_closure_max_error": float(
            np.abs(
                metrics.loc[metrics["budget_count"].eq(0), "wx_combined_closure"]
            ).max()
        ),
        "source_run_sha256": _sha256(runs_path),
        "source_csv": str(output.resolve()),
    }
    atomic_json(Path(audit_path), audit)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Recompute metrics after sample-level merging of OOD and RandCV tests."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--max-workers", type=int, default=4)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_model_comparison_config(args.config)
    output = args.output or (
        config.output_dir / "source_data" / "figure_acquisition_combined_test_metrics.csv"
    )
    audit = args.audit or (config.output_dir / "combined_test_recomputation_audit.json")
    result = recompute_combined_test_metrics(
        config,
        output,
        audit,
        max_workers=args.max_workers,
    )
    print(result)
    print(audit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

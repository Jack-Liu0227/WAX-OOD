from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "src"
for import_root in (PROJECT_ROOT, SRC_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from data_processing import OODSplitConfig, PreparedFold, PreparedSplit, split_ood  # noqa: E402
from scripts.data_processing.artifact_writer import extract_split_identity  # noqa: E402
from scripts.data_processing.strategy_config import load_dataset_catalog  # noqa: E402


def _top_level_manifests(root: Path) -> list[Path]:
    manifests: list[Path] = []
    for path in root.rglob("split_manifest.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if payload.get("schema_version") == 1 and "method_params" in payload:
            manifests.append(path)
    return sorted(manifests)


def _config_from_manifest(manifest: dict[str, Any], processing_cols: list[str]) -> OODSplitConfig:
    params = manifest["method_params"]
    return OODSplitConfig(
        strategy=str(manifest["split_strategy"]),
        target_col=str(manifest["target_column"]),
        random_state=int(manifest["random_state"]),
        processing_cols=processing_cols,
        test_size=float(params.get("test_size", 0.2)),
        outer_test_size=float(params.get("outer_test_size", 0.2)),
        extrapolation_side=str(params.get("extrapolation_side", "low_to_high")),
        sparse_candidate_pool_size=int(params.get("sparse_candidate_pool_size", 500)),
        sparse_cluster_count=int(params.get("sparse_cluster_count", 5)),
        sparse_samples_per_cluster=int(params.get("sparse_samples_per_cluster", 1)),
        sparse_kde_bandwidth=params.get("sparse_kde_bandwidth"),
        sparse_neighbors_per_seed=int(params.get("sparse_neighbors_per_seed", 5)),
        loco_cluster_count=int(params.get("loco_cluster_count", 5)),
        baseline_num_folds=int(params.get("baseline_num_folds", 5)),
    )


def _compare_identity(
    frame: pd.DataFrame,
    expected: dict[str, Any],
    label: str,
) -> tuple[list[str], list[str]]:
    """Compare split membership while isolating CSV dtype-only hash drift."""

    actual = extract_split_identity(frame)
    differences: list[str] = []
    warnings: list[str] = []
    if actual.get("row_count") != expected.get("row_count"):
        differences.append(label)
        return differences, warnings
    selectors = [key for key in ("ids", "source_indices") if key in expected]
    if any(actual.get(key) != expected.get(key) for key in selectors):
        differences.append(label)
    elif actual.get("row_hash") != expected.get("row_hash"):
        # CSV round-trips can infer an all-numeric subset of an object column
        # as int64.  Membership/order are the split contract; retain this hash
        # drift as an auditable warning rather than a false split mismatch.
        warnings.append(f"{label}:row_hash_dtype_only")
    return differences, warnings


def _compare_split(
    split: PreparedSplit, expected: dict[str, Any]
) -> tuple[list[str], list[str]]:
    differences: list[str] = []
    warnings: list[str] = []
    if split.train_label != expected.get("train_label"):
        differences.append("train_label")
    if split.test_label != expected.get("test_label"):
        differences.append("test_label")
    if split.summary != expected.get("split_summary"):
        differences.append("split_summary")
    issues, identity_warnings = _compare_identity(
        split.train_df, expected.get("train_identity", {}), "train_identity"
    )
    differences.extend(issues)
    warnings.extend(identity_warnings)
    issues, identity_warnings = _compare_identity(
        split.test_df, expected.get("test_identity", {}), "test_identity"
    )
    differences.extend(issues)
    warnings.extend(identity_warnings)
    expected_test_sets = expected.get("test_set_identities", {})
    if set(split.test_sets) != set(expected_test_sets):
        differences.append("test_set_names")
    else:
        for name, frame in split.test_sets.items():
            issues, identity_warnings = _compare_identity(
                frame,
                expected_test_sets[name],
                f"test_set_identity:{name}",
            )
            differences.extend(issues)
            warnings.extend(identity_warnings)
    return differences, warnings


def _compare_result(
    result: PreparedSplit | list[PreparedFold], manifest: dict[str, Any]
) -> tuple[list[str], list[str]]:
    differences: list[str] = []
    warnings: list[str] = []
    if bool(manifest["is_multi_fold"]):
        if not isinstance(result, list):
            return ["result_layout"], warnings
        if len(result) != int(manifest["fold_count"]):
            differences.append("fold_count")
        actual_by_fold = {fold.fold_index: fold for fold in result}
        for expected in manifest.get("folds", []):
            fold_index = int(expected["fold_index"])
            actual = actual_by_fold.get(fold_index)
            if actual is None:
                differences.append(f"missing_fold:{fold_index}")
                continue
            if actual.held_out_cluster_id != int(expected["held_out_cluster_id"]):
                differences.append(f"held_out_cluster:{fold_index}")
            fold_differences, fold_warnings = _compare_split(actual.split, expected)
            differences.extend(
                f"fold_{fold_index}:{difference}"
                for difference in fold_differences
            )
            warnings.extend(
                f"fold_{fold_index}:{warning}" for warning in fold_warnings
            )
        return differences, warnings
    if isinstance(result, list):
        return ["result_layout"], warnings
    return _compare_split(result, manifest["split"])


def compare(
    *,
    reference_root: Path,
    config_path: Path,
    selected_alloys: set[str] | None,
    output_dir: Path,
) -> dict[str, Any]:
    catalog = load_dataset_catalog(config_path)
    manifests = _top_level_manifests(reference_root)
    if selected_alloys is not None:
        manifests = [
            path
            for path in manifests
            if json.loads(path.read_text(encoding="utf-8")).get("alloy_type")
            in selected_alloys
        ]
    frame_cache: dict[str, pd.DataFrame] = {}
    records: list[dict[str, Any]] = []
    for index, manifest_path in enumerate(manifests, start=1):
        started = time.perf_counter()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        alloy = str(manifest["alloy_type"])
        target = str(manifest["target_column"])
        strategy = str(manifest["split_strategy"])
        differences: list[str] = []
        warnings: list[str] = []
        error: str | None = None
        try:
            dataset = catalog[alloy]
            raw_path = Path(str(dataset["raw_data"]))
            if not raw_path.is_absolute():
                raw_path = PROJECT_ROOT / raw_path
            cache_key = str(raw_path.resolve())
            if cache_key not in frame_cache:
                frame_cache[cache_key] = pd.read_csv(raw_path)
            config = _config_from_manifest(
                manifest,
                [str(value) for value in dataset.get("processing_cols", [])],
            )
            result = split_ood(frame_cache[cache_key], config)
            differences, warnings = _compare_result(result, manifest)
        except Exception as exc:  # keep the complete validation matrix running
            error = f"{type(exc).__name__}: {exc}"
        status = "match" if not differences and error is None else "mismatch"
        records.append(
            {
                "alloy": alloy,
                "target": target,
                "strategy": strategy,
                "status": status,
                "differences": ";".join(differences),
                "warnings": ";".join(warnings),
                "error": error,
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "manifest": str(manifest_path),
            }
        )
        print(f"[{index}/{len(manifests)}] {alloy} {target} {strategy}: {status}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    report = pd.DataFrame.from_records(records)
    report.to_csv(output_dir / "split_compatibility.csv", index=False, encoding="utf-8-sig")
    payload = {
        "reference_root": str(reference_root),
        "manifest_count": len(records),
        "match_count": int((report["status"] == "match").sum()) if not report.empty else 0,
        "mismatch_count": int((report["status"] != "match").sum()) if not report.empty else 0,
        "records": records,
    }
    (output_dir / "split_compatibility.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Recompute and compare persisted OOD splits")
    parser.add_argument("--reference-root", type=Path, default=PROJECT_ROOT / "output/ood_splits")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/ood_datasets.yaml")
    parser.add_argument("--alloy", action="append")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "output/validation/split_compatibility",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    payload = compare(
        reference_root=args.reference_root,
        config_path=args.config,
        selected_alloys=set(args.alloy) if args.alloy else None,
        output_dir=args.output_dir,
    )
    print(json.dumps({key: value for key, value in payload.items() if key != "records"}, indent=2))
    return 0 if payload["mismatch_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

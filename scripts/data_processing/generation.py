from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from joblib import delayed

from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument, run_parallel, validate_jobs
from scripts.data_processing import get_supported_split_strategies, split_ood
from scripts.data_processing.artifacts import build_split_output_dir, write_split_bundle
from scripts.data_processing.config import (
    METHOD_PARAMS,
    build_split_config,
    load_dataset_catalog,
    strategies_for_mode,
)


def _generate_one(
    *,
    frame: pd.DataFrame,
    alloy_type: str,
    data_file: str,
    dataset: dict[str, Any],
    processing_cols: list[str],
    target_col: str,
    representation: dict[str, Any],
    strategy: str,
    random_state: int,
    output_root: Path,
    skip_existing: bool,
) -> dict[str, Any]:
    method_params = dict(METHOD_PARAMS[strategy])
    config = build_split_config(
        strategy,
        target_col,
        processing_cols,
        random_state,
        dataset_config=dataset,
        representation=representation,
    )
    effective_params = config.processor_kwargs()
    for key in tuple(method_params):
        if key in effective_params:
            method_params[key] = effective_params[key]
    if str(representation.get("id", "native")) != "native":
        method_params["representation"] = representation
    result = split_ood(frame, config)
    representation_id = str(representation.get("id", "native"))
    output_dir = build_split_output_dir(
        output_root,
        alloy_type,
        data_file,
        target_col,
        strategy,
        representation_id=representation_id,
    )
    embedding_model = dict(representation.get("params", {})).get("text_model")
    manifest = write_split_bundle(
        output_dir,
        result,
        alloy_type=alloy_type,
        data_file=data_file,
        target_column=target_col,
        method_name=strategy,
        method_params=method_params,
        random_state=random_state,
        skip_existing=skip_existing,
        representation_id=representation_id,
        representation_kind=str(representation.get("backend", "native")),
        embedding_model=None if embedding_model is None else str(embedding_model),
        task_id=None if dataset.get("task_id") is None else str(dataset["task_id"]),
    )
    return {
        "alloy_type": alloy_type,
        "target_column": target_col,
        "split_strategy": strategy,
        "representation_id": representation_id,
        "output_dir": manifest["output_dir"],
        "is_multi_fold": manifest["is_multi_fold"],
    }


def generate(args: argparse.Namespace, *, project_root: Path) -> list[dict[str, Any]]:
    jobs = validate_jobs(getattr(args, "jobs", DEFAULT_JOBS))
    catalog_path = Path(args.config)
    if not catalog_path.is_absolute():
        catalog_path = project_root / catalog_path
    catalog = load_dataset_catalog(catalog_path)
    selected_alloys = args.alloy or list(catalog)
    unknown_alloys = sorted(set(selected_alloys).difference(catalog))
    if unknown_alloys:
        raise ValueError(f"unknown alloy entries: {', '.join(unknown_alloys)}")
    available_targets = {
        str(target) for name in selected_alloys for target in catalog[name].get("targets", [])
    }
    unknown_targets = set(args.target or []).difference(available_targets)
    if unknown_targets:
        raise ValueError(f"unknown target entries: {', '.join(sorted(unknown_targets))}")
    strategies = args.strategy or strategies_for_mode(args.mode or "pure")
    supported = set(get_supported_split_strategies())
    unknown_strategies = sorted(set(strategies).difference(supported))
    if unknown_strategies:
        raise ValueError(f"unsupported strategies: {', '.join(unknown_strategies)}")
    output_root = Path(args.output_root)
    scheduled = []
    for alloy_type in selected_alloys:
        dataset = catalog[alloy_type]
        data_file = str(dataset["raw_data"])
        data_path = Path(data_file)
        if not data_path.is_absolute():
            data_path = project_root / data_path
        frame = pd.read_csv(data_path)
        if "ID" not in frame.columns:
            frame = frame.copy()
            frame.insert(0, "ID", [f"{alloy_type}-{index}" for index in range(len(frame))])
        targets = [str(value) for value in dataset.get("targets", [])]
        if args.target:
            requested_targets = set(args.target)
            targets = [target for target in targets if target in requested_targets]
        processing_cols = [str(value) for value in dataset.get("processing_cols", [])]
        configured_representations = dataset.get(
            "representations", [{"id": "native", "backend": "native"}]
        )
        representations: list[dict[str, Any]] = []
        for entry in configured_representations:
            representations.append(
                {"id": entry, "backend": entry} if isinstance(entry, str) else dict(entry)
            )
        if getattr(args, "representation", None):
            selected = set(args.representation)
            representations = [
                entry for entry in representations if str(entry.get("id")) in selected
            ]
        if not representations:
            raise ValueError(f"no configured representations matched {alloy_type}")
        for target_col in targets:
            for representation in representations:
                representation = dict(representation)
                if (
                    getattr(args, "embedding_model", None)
                    and representation.get("backend") == "text_embedding"
                ):
                    if len(args.embedding_model) != 1:
                        raise ValueError("pass one --embedding-model per generation run")
                    representation["params"] = {
                        **dict(representation.get("params", {})),
                        "text_model": args.embedding_model[0],
                    }
                for strategy in strategies:
                    scheduled.append(
                        delayed(_generate_one)(
                            frame=frame,
                            alloy_type=alloy_type,
                            data_file=data_file,
                            dataset=dataset,
                            processing_cols=processing_cols,
                            target_col=target_col,
                            representation=representation,
                            strategy=strategy,
                            random_state=args.random_state,
                            output_root=output_root,
                            skip_existing=args.skip_existing,
                        )
                    )
    return run_parallel(scheduled, jobs=jobs)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate deterministic dataset shifts")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--output-root", default="Model_Results/processed/ood_splits")
    strategy_selection = parser.add_mutually_exclusive_group()
    strategy_selection.add_argument(
        "--mode",
        choices=["pure", "hybrid", "all", "ood"],
        default=None,
        help="strategy group to generate: pure (default), hybrid, or all; ood is retained as an alias for pure",
    )
    strategy_selection.add_argument(
        "--strategy",
        action="append",
        help="generate only this strategy; repeat the option to select multiple strategies",
    )
    parser.add_argument("--dataset", "--alloy", dest="alloy", action="append")
    parser.add_argument("--target", action="append")
    parser.add_argument("--representation", action="append")
    parser.add_argument("--embedding-model", action="append")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-existing", action="store_true")
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    return parser

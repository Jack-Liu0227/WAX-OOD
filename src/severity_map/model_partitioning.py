"""Content-preserving partitioning of representation model-evaluation artifacts."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from severity_map.artifacts import atomic_write_csv, sha256_file
from severity_map.representation_model_evaluation import ModelEvaluationResult


@dataclass(frozen=True, slots=True)
class ModelPartitionDestination:
    """Filesystem destination for one disjoint model partition."""

    component_dir: Path
    predictions_path: Path


@dataclass(frozen=True, slots=True)
class PartitionedModelEvaluation:
    """Partitioned tables plus destination metadata."""

    results: dict[str, ModelEvaluationResult]
    destinations: dict[str, ModelPartitionDestination]


def _route(representation_id: str, representation_routes: dict[str, str]) -> str:
    try:
        return representation_routes[representation_id]
    except KeyError as exc:
        raise ValueError(f"no model partition route for representation {representation_id}") from exc


def _with_partition(table: pd.DataFrame, routes: dict[str, str]) -> pd.DataFrame:
    if "representation_id" not in table:
        raise ValueError("model table is missing representation_id")
    output = table.copy()
    output["partition_id"] = [
        _route(str(value), routes) for value in output["representation_id"]
    ]
    return output


def _link_or_copy(source: Path, destination: Path, prefer_hardlinks: bool) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if prefer_hardlinks:
        try:
            os.link(source, destination)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(source, destination)
    return "copy2"


def _filter_partition(table: pd.DataFrame, partition_id: str) -> pd.DataFrame:
    return table[table["partition_id"].astype(str).eq(partition_id)].drop(
        columns="partition_id"
    ).reset_index(drop=True)


def partition_model_evaluation(
    evaluation: ModelEvaluationResult,
    *,
    source_component_dir: str | Path,
    destinations: dict[str, ModelPartitionDestination],
    representation_routes: dict[str, str],
    expected_model_counts: dict[str, int] | None = None,
    prefer_hardlinks: bool = True,
) -> PartitionedModelEvaluation:
    """Partition tables and immutable model files without changing model bytes."""

    if set(representation_routes.values()).difference(destinations):
        raise ValueError("every representation route must name a configured destination")
    source_root = Path(source_component_dir).resolve(strict=False)
    tables = {
        "predictions": _with_partition(evaluation.predictions, representation_routes),
        "fold_metrics": _with_partition(evaluation.fold_metrics, representation_routes),
        "task_metrics": _with_partition(evaluation.task_metrics, representation_routes),
        "inner_tuning": _with_partition(evaluation.inner_tuning, representation_routes),
        "model_manifest": _with_partition(evaluation.model_manifest, representation_routes),
    }
    observed_partitions = set(tables["model_manifest"]["partition_id"].astype(str))
    if observed_partitions != set(destinations):
        raise ValueError(
            f"model partitions differ from destinations: {observed_partitions} != {set(destinations)}"
        )
    output_results: dict[str, ModelEvaluationResult] = {}
    for partition_id, destination in destinations.items():
        component_dir = destination.component_dir.resolve(strict=False)
        if component_dir.exists() or destination.predictions_path.exists():
            raise FileExistsError(f"model partition destination already exists: {partition_id}")
        component_dir.mkdir(parents=True)
        manifest = _filter_partition(tables["model_manifest"], partition_id)
        if expected_model_counts is not None:
            expected = expected_model_counts[partition_id]
            if len(manifest) != expected:
                raise ValueError(
                    f"partition {partition_id} expected {expected} models, found {len(manifest)}"
                )
        artifact_methods: list[str] = []
        rewritten_model_paths: list[str] = []
        rewritten_preprocessor_paths: list[str] = []
        try:
            for row in manifest.itertuples(index=False):
                source_model = source_root / str(row.model_path)
                source_preprocessor = source_root / str(row.preprocessor_path)
                if not source_model.is_file() or not source_preprocessor.is_file():
                    raise FileNotFoundError(
                        f"source model artifacts are missing for {row.task_id}/{row.fold}"
                    )
                if sha256_file(source_model) != str(row.model_sha256):
                    raise ValueError(f"source model hash mismatch: {source_model}")
                if sha256_file(source_preprocessor) != str(row.preprocessor_sha256):
                    raise ValueError(f"source preprocessor hash mismatch: {source_preprocessor}")
                model_relative = Path("models") / Path(str(row.model_path)).relative_to("models")
                preprocessor_relative = Path("models") / Path(
                    str(row.preprocessor_path)
                ).relative_to("models")
                model_destination = component_dir / model_relative
                preprocessor_destination = component_dir / preprocessor_relative
                method_model = _link_or_copy(
                    source_model, model_destination, prefer_hardlinks
                )
                method_preprocessor = _link_or_copy(
                    source_preprocessor, preprocessor_destination, prefer_hardlinks
                )
                if sha256_file(model_destination) != str(row.model_sha256):
                    raise ValueError(f"partitioned model hash mismatch: {model_destination}")
                if sha256_file(preprocessor_destination) != str(row.preprocessor_sha256):
                    raise ValueError(
                        f"partitioned preprocessor hash mismatch: {preprocessor_destination}"
                    )
                artifact_methods.extend([method_model, method_preprocessor])
                rewritten_model_paths.append(model_relative.as_posix())
                rewritten_preprocessor_paths.append(preprocessor_relative.as_posix())
            manifest["model_path"] = rewritten_model_paths
            manifest["preprocessor_path"] = rewritten_preprocessor_paths
            manifest["artifact_materialization"] = [
                "+".join(artifact_methods[index : index + 2])
                for index in range(0, len(artifact_methods), 2)
            ]
            predictions = _filter_partition(tables["predictions"], partition_id)
            fold_metrics = _filter_partition(tables["fold_metrics"], partition_id)
            task_metrics = _filter_partition(tables["task_metrics"], partition_id)
            inner_tuning = _filter_partition(tables["inner_tuning"], partition_id)
            atomic_write_csv(component_dir / "fold_metrics.csv", fold_metrics)
            atomic_write_csv(component_dir / "task_metrics.csv", task_metrics)
            atomic_write_csv(component_dir / "inner_tuning.csv", inner_tuning)
            atomic_write_csv(component_dir / "model_manifest.csv", manifest)
            atomic_write_csv(destination.predictions_path, predictions)
        except Exception:
            shutil.rmtree(component_dir, ignore_errors=True)
            destination.predictions_path.unlink(missing_ok=True)
            raise
        transformed = {
            key: value
            for key, value in evaluation.transformed_tests.items()
            if _route(str(key[3]), representation_routes) == partition_id
        }
        output_results[partition_id] = ModelEvaluationResult(
            predictions=predictions,
            fold_metrics=fold_metrics,
            task_metrics=task_metrics,
            inner_tuning=inner_tuning,
            model_manifest=manifest,
            transformed_tests=transformed,
        )
    assigned = sum(len(result.model_manifest) for result in output_results.values())
    if assigned != len(evaluation.model_manifest):
        raise AssertionError("model partitioning did not assign every manifest row exactly once")
    return PartitionedModelEvaluation(output_results, destinations)


def load_partitioned_model_evaluation(
    destinations: dict[str, ModelPartitionDestination],
    *,
    expected_model_counts: dict[str, int],
) -> ModelEvaluationResult:
    """Load and concatenate three validated schema-v3 model partitions."""

    frames: dict[str, list[pd.DataFrame]] = {
        "predictions": [],
        "fold_metrics": [],
        "task_metrics": [],
        "inner_tuning": [],
        "model_manifest": [],
    }
    for partition_id, destination in destinations.items():
        component = destination.component_dir.resolve(strict=True)
        required = {
            "predictions": destination.predictions_path,
            "fold_metrics": component / "fold_metrics.csv",
            "task_metrics": component / "task_metrics.csv",
            "inner_tuning": component / "inner_tuning.csv",
            "model_manifest": component / "model_manifest.csv",
        }
        missing = [name for name, path in required.items() if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"partition {partition_id} is missing {missing}")
        for name, path in required.items():
            table = pd.read_csv(path)
            table["partition_id"] = partition_id
            frames[name].append(table)
        manifest = frames["model_manifest"][-1]
        expected = expected_model_counts[partition_id]
        if len(manifest) != expected:
            raise ValueError(
                f"partition {partition_id} expected {expected} models, found {len(manifest)}"
            )
        for row in manifest.itertuples(index=False):
            model = component / str(row.model_path)
            preprocessor = component / str(row.preprocessor_path)
            if not model.is_file() or sha256_file(model) != str(row.model_sha256):
                raise ValueError(f"invalid cached model artifact: {model}")
            if not preprocessor.is_file() or sha256_file(preprocessor) != str(
                row.preprocessor_sha256
            ):
                raise ValueError(f"invalid cached preprocessor artifact: {preprocessor}")
    combined = {
        name: pd.concat(parts, ignore_index=True) for name, parts in frames.items()
    }
    return ModelEvaluationResult(
        predictions=combined["predictions"],
        fold_metrics=combined["fold_metrics"],
        task_metrics=combined["task_metrics"],
        inner_tuning=combined["inner_tuning"],
        model_manifest=combined["model_manifest"],
        transformed_tests={},
    )

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable

from .catalog import BERT_ROOT, DEFAULT_TARGET, FEWSHOT_ROOT


MetricStats = dict[tuple[str, str, str, str, str], list[float]]


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_readme(path: Path) -> None:
    path.write_text(
        """# OOD 结果归档

本目录由 `scripts.ood_import.import_ood_results` 以复制方式生成；源文件不会移动、重命名或删除。

- `results/pure_ood/`：Pure OOD，包括 target extrapolation、random-CV baseline 和五种 k5 协议。
- `results/hybrid_ood/k5/`：Hybrid OOD 六种协议。
- `_common/`：Traditional ML 共享的特征、划分、manifest、公共日志和公共汇总。
- `traditional_ml/`：CatBoost、LightGBM、MLP、sklearn RF 和 XGBoost 的模型专属结果。
- `manifest/`：逐文件来源、目标、大小、SHA-256 和复制状态。
- `summary/`：指标长表、指标统计、预测文件索引和覆盖情况。

TabPFN V2 Numeric 按用户要求完全排除。
""",
        encoding="utf-8",
    )


def write_local_gitignore(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Large imported artifacts stay local and are not intended for Git.",
                "results/",
                "manifest/file_manifest.csv",
                "manifest/checksums.sha256",
                "",
            ]
        ),
        encoding="utf-8",
    )


def write_source_roots(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "version: 1",
                "operation: copy",
                f'target: "{DEFAULT_TARGET}"',
                "sources:",
                f'  bert_output: "{BERT_ROOT}"',
                f'  fewshot_k5: "{FEWSHOT_ROOT}"',
                "excluded_models:",
                "  - tabpfnv2_numeric",
                "",
            ]
        ),
        encoding="utf-8",
    )


def flatten_numeric_json(value: Any, prefix: str = "") -> Iterable[tuple[str, float]]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        yield prefix or "value", float(value)
    elif isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from flatten_numeric_json(child, child_prefix)


def add_metric_stats(
    stats: MetricStats,
    key: tuple[str, str, str, str, str],
    value: float,
) -> None:
    if key not in stats:
        stats[key] = [0.0, 0.0, 0.0, value, value]
    state = stats[key]
    state[0] += 1
    state[1] += value
    state[2] += value * value
    state[3] = min(state[3], value)
    state[4] = max(state[4], value)


def _record_json_metrics(
    result: dict[str, Any],
    path: Path,
    lower_name: str,
    metrics_writer: csv.DictWriter,
    stats: MetricStats,
) -> None:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    for metric_key, value in flatten_numeric_json(payload):
        metrics_writer.writerow(
            {
                "mode": result["mode"],
                "model": result["model"],
                "scenario": result["scenario"],
                "metric_file": lower_name,
                "metric_key": metric_key,
                "record_index": "",
                "value": value,
                "path": result["target_relative"],
            }
        )
        add_metric_stats(
            stats,
            (
                result["mode"],
                result["model"],
                result["scenario"],
                lower_name,
                metric_key,
            ),
            value,
        )


def _record_csv_metrics(
    result: dict[str, Any],
    path: Path,
    lower_name: str,
    metrics_writer: csv.DictWriter,
    stats: MetricStats,
) -> None:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_index, row in enumerate(csv.DictReader(handle)):
            for key, raw_value in row.items():
                if raw_value is None or not raw_value.strip():
                    continue
                try:
                    value = float(raw_value)
                except ValueError:
                    continue
                if not math.isfinite(value):
                    continue
                metrics_writer.writerow(
                    {
                        "mode": result["mode"],
                        "model": result["model"],
                        "scenario": result["scenario"],
                        "metric_file": lower_name,
                        "metric_key": key,
                        "record_index": row_index,
                        "value": value,
                        "path": result["target_relative"],
                    }
                )
                add_metric_stats(
                    stats,
                    (
                        result["mode"],
                        result["model"],
                        result["scenario"],
                        lower_name,
                        key,
                    ),
                    value,
                )


def consume_summary_file(
    result: dict[str, Any],
    metrics_writer: csv.DictWriter,
    predictions_writer: csv.DictWriter,
    failures_writer: csv.DictWriter,
    stats: MetricStats,
) -> None:
    path = Path(result["target_path"])
    lower_name = path.name.lower()
    lower_parts = {part.lower() for part in path.parts}
    if "prediction" in lower_name or "predictions" in lower_parts:
        predictions_writer.writerow(
            {
                "mode": result["mode"],
                "model": result["model"],
                "scenario": result["scenario"],
                "path": result["target_relative"],
                "size": result["size"],
                "sha256": result["sha256"],
            }
        )

    if path.suffix.lower() == ".json" and "metric" in lower_name:
        try:
            _record_json_metrics(result, path, lower_name, metrics_writer, stats)
        except Exception as exc:  # noqa: BLE001
            failures_writer.writerow({"path": result["target_relative"], "error": str(exc)})

    summary_names = {
        "best_model_cross_validation_results.csv",
        "best_trial_test_mean_cv_results.csv",
        "global_mean_test_cv_results.csv",
    }
    if lower_name in summary_names:
        try:
            _record_csv_metrics(result, path, lower_name, metrics_writer, stats)
        except Exception as exc:  # noqa: BLE001
            failures_writer.writerow({"path": result["target_relative"], "error": str(exc)})


def build_metrics_summary(stats: MetricStats) -> list[dict[str, Any]]:
    summary_rows: list[dict[str, Any]] = []
    for key, state in sorted(stats.items()):
        count, total, sum_sq, minimum, maximum = state
        variance = max(0.0, (sum_sq - total * total / count) / (count - 1)) if count > 1 else 0.0
        summary_rows.append(
            {
                "mode": key[0],
                "model": key[1],
                "scenario": key[2],
                "metric_file": key[3],
                "metric_key": key[4],
                "count": int(count),
                "mean": total / count,
                "stdev": math.sqrt(variance),
                "min": minimum,
                "max": maximum,
            }
        )
    return summary_rows


def write_import_summary(
    path: Path,
    *,
    expected_files: int,
    copied_count: int,
    skipped_count: int,
    error_count: int,
    expected_bytes: int,
) -> None:
    path.write_text(
        "\n".join(
            [
                "# OOD 导入汇总",
                "",
                "- 操作：复制（源文件未移动或删除）",
                f"- 计划文件数：{expected_files}",
                f"- 成功复制：{copied_count}",
                f"- 已存在且哈希一致：{skipped_count}",
                f"- 错误：{error_count}",
                f"- 总字节数：{expected_bytes}",
                "- TabPFN V2 Numeric：按要求排除",
                "",
            ]
        ),
        encoding="utf-8",
    )

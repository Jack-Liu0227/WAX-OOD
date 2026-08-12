from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Sequence


TASK_ORDER = (
    "al_uts",
    "hea_el",
    "hea_uts",
    "matbench_steel_ys",
    "steel_el",
    "steel_uts",
    "ti_el",
    "ti_uts",
)

TASK_LABELS = {
    "al_uts": "Al UTS",
    "hea_el": "HEA El",
    "hea_uts": "HEA UTS",
    "matbench_steel_ys": "Matbench Steel YS",
    "steel_el": "Steel El",
    "steel_uts": "Steel UTS",
    "ti_el": "Ti El",
    "ti_uts": "Ti UTS",
}

UNIQUE_X_TASKS = (
    "al_uts",
    "hea_uts",
    "matbench_steel_ys",
    "steel_uts",
    "ti_uts",
)

FIGURES = (
    ("wax", "figure_role_attribution_main.png", "Composition/process attribution 主图"),
    (
        "wax",
        "figure_role_attribution_loco_by_cluster.png",
        "按 held-out LOCO cluster 展开的 composition/process attribution",
    ),
    ("wax", "figure_role_w2_sensitivity.png", "W1/W2 role attribution 敏感性"),
    ("wax", "figure_loco_subgroup_main.png", "LOCO subgroup attribution 主图"),
    (
        "wax",
        "figure_loco_subgroup_all_relevance.png",
        "全部任务的 cluster-pooled WaX relevance",
    ),
    (
        "wax",
        "figure_loco_subgroup_all_burden.png",
        "全部任务的 transport burden",
    ),
    ("primary", "main/figure_acquisition_main.png", "正式 acquisition 主图"),
    ("secondary", "figure_acquisition_secondary.png", "几何基线与 oracle 诊断"),
)

MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
MARKDOWN_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict[str, str], key: str) -> float:
    return float(row[key])


def _percent(value: float, digits: int = 1) -> str:
    return f"{100.0 * value:.{digits}f}%"


def _number_list(values: Iterable[Any]) -> str:
    return ", ".join(str(value) for value in values)


def _row(
    rows: Iterable[dict[str, str]],
    **criteria: str,
) -> dict[str, str]:
    matches = [row for row in rows if all(row.get(key) == value for key, value in criteria.items())]
    if len(matches) != 1:
        raise ValueError(f"Expected one row for {criteria}, found {len(matches)}")
    return matches[0]


def _paths(project_root: Path) -> dict[str, Path]:
    wax = project_root / "output" / "wax_followups"
    primary = project_root / "output" / "acquisition" / "full_acquisition"
    secondary = project_root / "output" / "acquisition" / "secondary_geometry_oracle"
    return {
        "wax": wax,
        "primary": primary,
        "secondary": secondary,
        "wax_source": wax / "source_data",
        "primary_source": primary / "source_data",
        "secondary_source": secondary / "source_data",
        "migration": project_root / "output" / "results_migration_audit.json",
    }


def required_inputs(project_root: Path) -> tuple[Path, ...]:
    paths = _paths(project_root)
    required = [
        paths["wax"] / "validation_summary.json",
        paths["wax"] / "environment.json",
        paths["wax"] / "data" / "wax_followups.duckdb",
        paths["wax_source"] / "role_task_loco_summary.csv",
        paths["wax_source"] / "role_loco_cluster_attribution.csv",
        paths["wax_source"] / "cluster_wax.csv",
        paths["wax_source"] / "cluster_max_burden.csv",
        paths["wax_source"] / "feature_role_audit.csv",
        paths["wax_source"] / "w1_w2_role_comparison.csv",
        paths["primary"] / "acquisition_statistics.json",
        paths["primary"] / "workflow_summary.json",
        paths["primary"] / "run_config.json",
        paths["primary_source"] / "paired_effect_summary.csv",
        paths["primary_source"] / "task_policy_aulc.csv",
        paths["primary_source"] / "task_balanced_curves.csv",
        paths["primary_source"] / "task_balanced_support_curves.csv",
        paths["primary_source"] / "sample_efficiency.csv",
        paths["secondary"] / "secondary_acquisition_statistics.json",
        paths["secondary"] / "workflow_summary.json",
        paths["secondary_source"] / "secondary_task_balanced_curves.csv",
        paths["secondary_source"] / "secondary_task_balanced_support_curves.csv",
        paths["migration"],
    ]
    for group, filename, _ in FIGURES:
        required.append(paths[group] / "figures" / filename)
    return tuple(required)


def _assert_inputs(project_root: Path) -> None:
    missing = [path for path in required_inputs(project_root) if not path.is_file()]
    if missing:
        listing = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Missing WaX review inputs:\n{listing}")


def _relative_link(target: Path, report_path: Path) -> str:
    return Path(os.path.relpath(target, report_path.parent)).as_posix()


def _data_link(label: str, target: Path, report_path: Path) -> str:
    return f"[{label}]({_relative_link(target, report_path)})"


def _figure(
    alt: str,
    image: Path,
    source_paths: Sequence[tuple[str, Path]],
    report_path: Path,
) -> str:
    links = "；".join(_data_link(label, path, report_path) for label, path in source_paths)
    return f"![{alt}]({_relative_link(image, report_path)})\n\n数据入口：{links}。"


def _cluster_concentration(
    cluster_rows: list[dict[str, str]],
    task_id: str,
) -> tuple[float, float, float]:
    heldout: dict[str, list[float]] = defaultdict(list)
    burdens: list[float] = []
    for row in cluster_rows:
        if row["task_id"] != task_id:
            continue
        heldout[row["heldout_cluster"]].append(_float(row, "source_relevance_share"))
        burdens.append(_float(row, "transport_burden"))

    effective_counts: list[float] = []
    top_shares: list[float] = []
    for shares in heldout.values():
        effective_counts.append(math.exp(-sum(value * math.log(value) for value in shares if value > 0)))
        top_shares.append(max(shares))
    return mean(effective_counts), mean(top_shares), max(burdens)


def _curve_value(
    rows: list[dict[str, str]],
    policy: str,
    budget: float,
) -> float:
    row = _row(rows, policy=policy, budget_fraction=str(budget))
    return _float(row, "mean")


def _role_table(
    role_rows: list[dict[str, str]],
    validation: dict[str, Any],
) -> str:
    lines = [
        "| 任务 | Composition | Processing | 特征角色覆盖（comp/proc） |",
        "|---|---:|---:|---:|",
    ]
    for task_id in TASK_ORDER:
        comp = _row(role_rows, task_id=task_id, role="composition")
        process = _row(role_rows, task_id=task_id, role="process")
        process_text = (
            _percent(_float(process, "share"))
            if process["role_available"].lower() == "true"
            else "N/A"
        )
        counts = validation["feature_role_counts"][task_id]
        lines.append(
            f"| {TASK_LABELS[task_id]} | {_percent(_float(comp, 'share'))} | "
            f"{process_text} | {counts['composition']}/{counts['process']} |"
        )
    return "\n".join(lines)


def _cluster_table(cluster_rows: list[dict[str, str]]) -> str:
    lines = [
        "| 独立 X 空间 | 有效 source clusters | 最大 source share（均值） | 最大 burden |",
        "|---|---:|---:|---:|",
    ]
    for task_id in UNIQUE_X_TASKS:
        effective, top_share, max_burden = _cluster_concentration(cluster_rows, task_id)
        lines.append(
            f"| {TASK_LABELS[task_id]} | {effective:.2f} | {_percent(top_share)} | "
            f"{max_burden:.2f} |"
        )
    return "\n".join(lines)


def _task_aulc_table(aulc_rows: list[dict[str, str]]) -> str:
    values = {
        (row["task_id"], row["policy"]): _float(row, "aulc")
        for row in aulc_rows
        if row["metric"] == "relative_ood_mae"
    }
    lines = [
        "| 任务 | WaX AULC | WaX - random | WaX - uncertainty |",
        "|---|---:|---:|---:|",
    ]
    for task_id in TASK_ORDER:
        wax = values[(task_id, "wax_contribution")]
        random = values[(task_id, "random")]
        uncertainty = values[(task_id, "uncertainty")]
        lines.append(
            f"| {TASK_LABELS[task_id]} | {wax:.3f} | {wax - random:+.3f} | "
            f"{wax - uncertainty:+.3f} |"
        )
    return "\n".join(lines)


def _migration_table(migration: dict[str, Any]) -> str:
    lines = [
        "| 原路径 | 最终路径 | 文件数 | 内容保持 |",
        "|---|---|---:|---:|",
    ]
    for item in migration["mappings"]:
        preserved = "是" if item["content_preserved"] else "否"
        lines.append(
            f"| `{item['old_path']}` | `{item['new_path']}` | "
            f"{item['after']['file_count']:,} | {preserved} |"
        )
    return "\n".join(lines)


def render_report(project_root: Path, report_path: Path) -> str:
    project_root = project_root.resolve()
    report_path = report_path.resolve()
    _assert_inputs(project_root)
    paths = _paths(project_root)

    validation = _read_json(paths["wax"] / "validation_summary.json")
    role_rows = _read_csv(paths["wax_source"] / "role_task_loco_summary.csv")
    cluster_rows = _read_csv(paths["wax_source"] / "cluster_wax.csv")
    primary_stats = _read_json(paths["primary"] / "acquisition_statistics.json")
    primary_workflow = _read_json(paths["primary"] / "workflow_summary.json")
    primary_config = _read_json(paths["primary"] / "run_config.json")["config"]
    effects = _read_csv(paths["primary_source"] / "paired_effect_summary.csv")
    aulc_rows = _read_csv(paths["primary_source"] / "task_policy_aulc.csv")
    mae_curves = _read_csv(paths["primary_source"] / "task_balanced_curves.csv")
    support_curves = _read_csv(paths["primary_source"] / "task_balanced_support_curves.csv")
    secondary_stats = _read_json(paths["secondary"] / "secondary_acquisition_statistics.json")
    secondary_workflow = _read_json(paths["secondary"] / "workflow_summary.json")
    secondary_curves = _read_csv(
        paths["secondary_source"] / "secondary_task_balanced_curves.csv"
    )
    migration = _read_json(paths["migration"])

    wax_random = _row(
        effects,
        policy="wax_contribution",
        comparator="random",
        metric="relative_ood_mae",
    )
    wax_uncertainty = _row(
        effects,
        policy="wax_contribution",
        comparator="uncertainty",
        metric="relative_ood_mae",
    )
    w1_w2 = validation["w1_w2_statistics"]
    completed_primary = primary_workflow["complete_count"] + primary_workflow["skipped_count"]
    completed_secondary = (
        secondary_workflow["complete_count"] + secondary_workflow["skipped_count"]
    )

    role_main = _figure(
        "Composition/process attribution 主图",
        paths["wax"] / "figures" / "figure_role_attribution_main.png",
        (
            ("Pure LOCO 汇总", paths["wax_source"] / "role_task_loco_summary.csv"),
            ("全环境汇总", paths["wax_source"] / "role_environment_summary.csv"),
        ),
        report_path,
    )
    role_loco_cluster = _figure(
        "按 held-out LOCO cluster 展开的 composition/process attribution",
        paths["wax"] / "figures" / "figure_role_attribution_loco_by_cluster.png",
        (
            (
                "cluster-resolved role attribution",
                paths["wax_source"] / "role_loco_cluster_attribution.csv",
            ),
            (
                "fold-level role attribution",
                paths["wax_source"] / "role_split_wide.csv",
            ),
        ),
        report_path,
    )
    role_sensitivity = _figure(
        "W1 与 W2 U-WaX role attribution 敏感性",
        paths["wax"] / "figures" / "figure_role_w2_sensitivity.png",
        (
            ("W1/W2 对照", paths["wax_source"] / "w1_w2_role_comparison.csv"),
            ("特征角色审计", paths["wax_source"] / "feature_role_audit.csv"),
        ),
        report_path,
    )
    subgroup_main = _figure(
        "LOCO subgroup attribution 主图",
        paths["wax"] / "figures" / "figure_loco_subgroup_main.png",
        (
            ("cluster relevance/burden", paths["wax_source"] / "cluster_wax.csv"),
            (
                "all 25 source-cluster maxima",
                paths["wax_source"] / "cluster_max_burden.csv",
            ),
            ("burden 排序", paths["wax_source"] / "cluster_burden_ranking.csv"),
        ),
        report_path,
    )
    subgroup_relevance = _figure(
        "全部任务的 cluster-pooled WaX relevance",
        paths["wax"] / "figures" / "figure_loco_subgroup_all_relevance.png",
        (("cluster relevance/burden", paths["wax_source"] / "cluster_wax.csv"),),
        report_path,
    )
    subgroup_burden = _figure(
        "全部任务的 transport burden",
        paths["wax"] / "figures" / "figure_loco_subgroup_all_burden.png",
        (("cluster relevance/burden", paths["wax_source"] / "cluster_wax.csv"),),
        report_path,
    )
    acquisition_main = _figure(
        "正式 acquisition 主图",
        paths["primary"] / "figures" / "main" / "figure_acquisition_main.png",
        (
            ("task-balanced MAE", paths["primary_source"] / "task_balanced_curves.csv"),
            (
                "fixed-reference W_x closure",
                paths["primary_source"] / "task_balanced_support_curves.csv",
            ),
            ("配对效应", paths["primary_source"] / "paired_effect_summary.csv"),
        ),
        report_path,
    )
    acquisition_secondary = _figure(
        "几何基线与 oracle 诊断",
        paths["secondary"] / "figures" / "figure_acquisition_secondary.png",
        (
            (
                "secondary MAE",
                paths["secondary_source"] / "secondary_task_balanced_curves.csv",
            ),
            (
                "secondary W_x closure",
                paths["secondary_source"] / "secondary_task_balanced_support_curves.csv",
            ),
        ),
        report_path,
    )

    report = f"""# WaX 最新结果总览

本报告汇总当前保留的三组最终结果，所有数值均从相邻 CSV/JSON 自动读取。报告用于检查结果和决定下一步分析，不修改论文正文，也不把探索性结果写成确认性结论。

## 一、最终结果目录

| 目录 | 定位 | 规模与状态 |
|---|---|---|
| `output/wax_followups` | Composition/process attribution 与 LOCO subgroup attribution | W1 {validation['w1_split_count']} splits；Pure LOCO {validation['w1_loco_fold_count']} folds；W2 {validation['w2_loco_fold_count']} folds |
| `output/acquisition/full_acquisition` | WaX contribution、uncertainty、random 正式比较 | {primary_stats['expected_task_count']} tasks；{primary_workflow['job_count']} task-fold jobs；{primary_stats['run_count']:,} trajectories；{primary_stats['failure_count']} failures |
| `output/acquisition/secondary_geometry_oracle` | k-center 几何基线与 oracle-error 诊断上界 | {len(secondary_stats['tasks'])} tasks；{secondary_workflow['job_count']} task-fold jobs；{secondary_workflow['run_count']} trajectories；{secondary_workflow['failure_count']} failures |

正式 acquisition 与 secondary diagnostic 是两类互补实验，不是同一实验的旧版和新版。最近一次 resume 中，正式实验有 {primary_workflow['skipped_count']:,} 条、补充实验有 {secondary_workflow['skipped_count']} 条已完成轨迹被正确跳过；因此有效结果数分别是 {completed_primary:,} 和 {completed_secondary}，不能把 `complete_count=0` 误读为没有结果。

## 二、方法设置与解释边界

正式 WaX 分析保持 `p=1, q=2, alpha=1, beta=2`、exact OT、uniform weights、train-only standardization 和 median imputation。W2 敏感性分析使用 `p=q=2` 重新计算 coupling，并以 U-WaX coordinate subspaces 汇总 composition/process；它是独立模型，不能与 W1 数值混合。

WaX relevance 解释所选 Wasserstein 模型及其固定 optimal coupling 中的 transport cost。它不等价于因果贡献、预测置信度、加入样本后的反事实收益，也不包含 feature 改变后 optimal matching 重新排列的 counterfactual。

## 三、Composition 与 processing attribution

{_role_table(role_rows, validation)}

Steel 和 Matbench Steel 没有 processing 变量，所以 processing 显示为 `N/A`，不能解释为“processing shift 等于 0”。HEA El/UTS、Steel El/UTS、Ti El/UTS 共享相同 X 空间和 split，其 WaX 分解相同是输入几何的确定性结果，不是不同预测目标独立产生的证据。

W1 role conservation 的数据库级最大残差为 `{validation['w1_max_role_conservation_residual']:.3e}`。W2 最大 conservation residual 为 `{validation['w2_max_conservation_residual']:.3e}`，最大 orthogonality error 为 `{validation['w2_max_orthogonality_error']:.1e}`。40 个 LOCO folds 上，W1 与 W2 role share 的 Spearman 相关为 `{w1_w2['spearman_r']:.3f}`，平均绝对差为 `{w1_w2['mean_absolute_share_difference']:.3f}`；这支持总体排序具有敏感性稳健性，但不表示两个距离模型相同。

{role_main}

{role_loco_cluster}

{role_sensitivity}

## 四、LOCO subgroup attribution

矩阵固定为“行 = held-out test cluster，列 = source training cluster”。`source_relevance_share` 衡量固定 coupling 的 cluster-pooled relevance；`transport_burden = relevance share / training mass share`，大于 1 表示该 source cluster 承担了高于样本质量占比的 transport burden。

{_cluster_table(cluster_rows)}

Steel 的 source relevance 最集中，而 Ti 更分散。高 burden 可以定位需要检查的 source/held-out 方向，但单独不能证明 coverage deficit 的因果来源，也不能证明某个 cluster 加入训练后必然改善预测。

{subgroup_main}

{subgroup_relevance}

{subgroup_burden}

## 五、正式 acquisition experiment

正式实验使用 {primary_config['model']['n_estimators']} 棵树的 Random Forest，partition seeds 为 `{_number_list(primary_config['partition']['partition_seeds'])}`，model seeds 为 `{_number_list(primary_config['seeds']['model'])}`，random acquisition seeds 为 `{_number_list(primary_config['seeds']['random_acquisition'])}`，预算为 `{_number_list(primary_config['budgets']['fractions'])}`。统计单位是 task，覆盖 8 tasks × 5 LOCO folds，failure log 为空。

Relative-MAE normalized AULC 越小越好。WaX 相对 random 的平均差为 `{_float(wax_random, 'mean_delta_aulc'):+.4f}`，95% CI `{_float(wax_random, 'ci_low'):+.4f}` 至 `{_float(wax_random, 'ci_high'):+.4f}`，任务胜出 `{wax_random['wins']}/8`；相对 uncertainty 的平均差为 `{_float(wax_uncertainty, 'mean_delta_aulc'):+.4f}`，95% CI `{_float(wax_uncertainty, 'ci_low'):+.4f}` 至 `{_float(wax_uncertainty, 'ci_high'):+.4f}`，任务胜出 `{wax_uncertainty['wins']}/8`。两个置信区间均跨 0，因此不能主张 WaX acquisition 普遍优于或普遍劣于比较策略。

{_task_aulc_table(aulc_rows)}

表中负差值表示 WaX 的 error AULC 更低。优势主要出现在部分任务，而不是跨任务一致出现。

在 40% acquisition budget，task-balanced relative MAE 为：WaX `{_curve_value(mae_curves, 'wax_contribution', 0.4):.3f}`、random `{_curve_value(mae_curves, 'random', 0.4):.3f}`、uncertainty `{_curve_value(mae_curves, 'uncertainty', 0.4):.3f}`。对应 fixed-reference W_x closure 为：WaX `{_percent(_curve_value(support_curves, 'wax_contribution', 0.4), 2)}`、random `{_percent(_curve_value(support_curves, 'random', 0.4), 2)}`、uncertainty `{_percent(_curve_value(support_curves, 'uncertainty', 0.4), 2)}`。

这说明当前 WaX score 更直接地优化 transport geometry；几何 closure 的改善没有稳定转化为 MAE 改善。`I_l = mR_l/W_x` 是当前 transport cost 的 attribution，不是加入该样本后的 marginal predictive utility。

{acquisition_main}

## 六、k-center 与 oracle 诊断

Secondary experiment 仅使用一个 partition seed 和一个 model seed，共 {secondary_workflow['run_count']} 条轨迹。k-center 只访问 feature geometry，可以作为补充几何基线；oracle-error 使用 candidate labels，只是诊断上界，不能作为可部署 acquisition 策略，也不能与正式三策略的多 seed 结果作同等统计推断。

在 40% budget，k-center 的 relative MAE 为 `{_curve_value(secondary_curves, 'kcenter', 0.4):.3f}`，oracle diagnostic 为 `{_curve_value(secondary_curves, 'oracle_error', 0.4):.3f}`。这些结果用于说明几何覆盖和标签信息上界，而不是替代正式主实验。

{acquisition_secondary}

## 七、当前证据支持什么

1. WaX 可以把观测到的 W_x 定量分配到 composition/process subspaces，并满足 conservation audit。
2. LOCO cluster pooling 能识别固定 transport plan 中不成比例的 source-cluster burden，以及明显的方向不对称。
3. WaX-guided acquisition 更稳定地缩小 fixed-reference transport gap，但当前 8-task 实验没有显示稳定的 MAE 优势。
4. 任务间异质性是当前最重要的后续研究对象，应分析“何种 geometry-error alignment 条件下 WaX acquisition 有效”，而不是只追加更多总体平均曲线。

## 八、当前证据不能支持什么

1. 不能把 WaX relevance 写成 causal feature/sample importance。
2. 不能把 transport burden 直接写成经实验验证的 coverage deficit。
3. 不能把 W_x closure 当作预测误差必然下降的替代指标。
4. 不能把 oracle-error 结果当作无标签 acquisition 性能。
5. 当前不进行 HEA 35→40% threshold 或 24-alloy discontinuity 分析，也不建立独立的 HEA descriptor-space Wasserstein 模型。

## 九、数据入口

| 内容 | 入口 |
|---|---|
| WaX 派生数据库 | {_data_link('wax_followups.duckdb', paths['wax'] / 'data' / 'wax_followups.duckdb', report_path)} |
| WaX validation | {_data_link('validation_summary.json', paths['wax'] / 'validation_summary.json', report_path)} |
| 全部 WaX source tables | {_data_link('source_data', paths['wax_source'], report_path)} |
| 正式 acquisition 原始表 | {_data_link('acquisition_runs.csv', paths['primary'] / 'acquisition_runs.csv', report_path)} |
| 正式 acquisition 统计 | {_data_link('acquisition_statistics.json', paths['primary'] / 'acquisition_statistics.json', report_path)} |
| 正式 acquisition source tables | {_data_link('source_data', paths['primary_source'], report_path)} |
| Secondary 原始表 | {_data_link('acquisition_runs.csv', paths['secondary'] / 'acquisition_runs.csv', report_path)} |
| Secondary 统计 | {_data_link('secondary_acquisition_statistics.json', paths['secondary'] / 'secondary_acquisition_statistics.json', report_path)} |
| 迁移审计 | {_data_link('results_migration_audit.json', paths['migration'], report_path)} |

## 十、去版本化迁移记录

{_migration_table(migration)}

目录移动后文件内容聚合哈希保持一致。执行时生成的 `run_config.json` 和内部 `analysis_id` 保持原样，作为不可变 provenance；最终目录、当前 YAML 配置、派生数据库和本报告名称均不再使用版本后缀。
"""
    return report.rstrip() + "\n"


def validate_markdown(report: str, report_path: Path) -> None:
    images = MARKDOWN_IMAGE_RE.findall(report)
    if len(images) != len(FIGURES):
        raise ValueError(f"Expected {len(FIGURES)} embedded images, found {len(images)}")

    missing: list[Path] = []
    for raw_target in MARKDOWN_LINK_RE.findall(report):
        if "://" in raw_target or raw_target.startswith("#"):
            continue
        target = (report_path.parent / raw_target.strip("<>")).resolve()
        if not target.exists():
            missing.append(target)
    if missing:
        listing = "\n".join(f"- {path}" for path in missing)
        raise FileNotFoundError(f"Broken local Markdown links:\n{listing}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the version-free WaX results review from current result tables."
    )
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("WAX_latest_results_review.md"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate that the existing report exactly matches regenerated content",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    project_root = args.project_root.resolve()
    report_path = args.output
    if not report_path.is_absolute():
        report_path = project_root / report_path
    report_path = report_path.resolve()

    report = render_report(project_root, report_path)
    validate_markdown(report, report_path)
    if args.check:
        existing = report_path.read_text(encoding="utf-8")
        if existing != report:
            raise ValueError(f"Report is stale: {report_path}")
        print(f"validated WaX results review: {report_path}")
        return 0

    report_path.write_text(report, encoding="utf-8")
    print(f"wrote WaX results review: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

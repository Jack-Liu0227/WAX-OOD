"""Build figures and a Chinese Markdown report from a completed Ry benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.plotting.plot_ry_ensemble import ABLATION_LABELS, SPLIT_LABELS, render_comparisons

JOINT = "ensemble_ry_only"


def write_report(output_dir: Path) -> Path:
    """Render a report without training models or modifying benchmark source tables."""
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") not in {2, 3}:
        raise ValueError("Report requires schema-2 or schema-3 results with disjoint outer splits")
    summary = pd.read_csv(output_dir / "summary.csv").set_index(["evaluation_split", "model"])
    paired = pd.read_csv(output_dir / "paired_deltas.csv")
    rf = paired.loc[paired["model"].eq(JOINT)].set_index("evaluation_split").loc[list(SPLIT_LABELS)]
    rf = rf.reset_index()
    ablations = pd.read_csv(output_dir / "ablation_deltas.csv").set_index(
        ["evaluation_split", "reference_model"]
    )
    available_refs = [ref for ref in ABLATION_LABELS if (next(iter(SPLIT_LABELS)), ref) in ablations.index]
    ablations = ablations.loc[
        [(split, reference) for split in SPLIT_LABELS for reference in available_refs]
    ].reset_index()
    render_comparisons(output_dir, rf, ablations)
    columns = "| 划分 | 标准 RF MAE | Ry 集成 MAE | 配对 ΔMAE（95% 区间） | MAE 改善种子 |"
    rf_rows = [columns, "| --- | ---: | ---: | ---: | ---: |"]
    for row in rf.itertuples(index=False):
        split = row.evaluation_split
        baseline = summary.loc[(split, "single_rf"), "mae_mean"]
        joint = summary.loc[(split, JOINT), "mae_mean"]
        delta = _interval(row.mae_delta_mean, row.mae_delta_ci95_low, row.mae_delta_ci95_high)
        rf_rows.append(
            f"| {SPLIT_LABELS[split]} | {baseline:.2f} | {joint:.2f} | {delta} | "
            f"{row.mae_wins}/{row.n_seeds} |"
        )
    ablation_rows = [
        "| 划分 | 对照 | 配对 ΔMAE（95% 区间） | MAE 改善种子 |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in ablations.itertuples(index=False):
        delta = _interval(row.mae_delta_mean, row.mae_delta_ci95_low, row.mae_delta_ci95_high)
        ablation_rows.append(
            f"| {SPLIT_LABELS[row.evaluation_split]} | {ABLATION_LABELS[row.reference_model]} | "
            f"{delta} | {row.mae_wins}/{row.n_seeds} |"
        )
    rf_table = "\n".join(rf_rows)
    ablation_table = "\n".join(ablation_rows)
    seed_count = len(manifest["seeds"])
    result_note = _baseline_result(rf)
    text = f"""# Ry 定量误差加权集成：Benchmark 报告

数据集：`{Path(manifest['data_path']).name}`，{manifest['rows']} 条记录；
预测目标：`{manifest['target']}`；随机种子数：{seed_count}。误差使用目标变量的原始单位。

## 与标准随机森林比较

{result_note}

{rf_table}

![Ry 集成相对标准 RF 的配对 MAE 和 RMSE 差](rf_comparison.png)

图 1. 点为种子配对误差差的均值，线段为 95% Student t 区间（至少两个种子时绘制）。
差值为 Ry 集成减去对照，负值有利于 Ry 集成。原始数值见 [paired_deltas.csv](paired_deltas.csv)。

## 加权消融

{ablation_table}

![Ry 集成相对等权基线的配对误差差](ablation_comparison.png)

图 2. 等权集成与 Ry 集成共享同一组成员预测，差值衡量引入集合级 Ry 定量风险加权后的变化。
原始数值见 [ablation_deltas.csv](ablation_deltas.csv)。

## 划分与权重

- ID 行级随机留出。OOD 分别留出目标高尾和低尾，同值样本不跨测试边界。
- `single_rf` 在完整外层训练集上拟合，是标准 RF 基线。
- 训练集内部构建从随机划分到高/低尾 OOD 的不同偏移程度环境，计算 $R_y = W_y / W_{{y,\\mathrm{{random}}}}$，并定量拟合各成员的幂律误差曲线 $\\mathrm{{NRMSE}}_m(R_y) = c_m R_y^{{\\gamma_m}}$。
- 推理时不使用测试目标，基于集成预测分布与训练集目标分布的集合级 1-Wasserstein 距离动态估计 $\\hat{{R}}_y(X_{{\\mathrm{{test}}}})$，按对称逆风险 Softmax 给出成员权重。
- OOD 留出样本跨种子固定，配对区间反映拟合和校准随机性，不能当作跨数据集的不确定性。

## 数据与复现

[汇总指标](summary.csv) · [逐种子指标](raw/seed_metrics.csv) · [预测](raw/predictions.csv) ·
[样本权重](raw/sample_weights.csv) · [划分记录](raw/split_membership.csv) ·
[校准记录](raw/calibration_rows.csv) · [配置、输入散列与环境](manifest.json)。

从仓库根目录运行 `python -B -m scripts.analysis.report_ry_ensemble --results <结果目录>` 重绘。
"""
    report = output_dir / "report_zh.md"
    temporary = report.with_suffix(".md.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(report)
    return report


def _interval(mean: float, low: float, high: float) -> str:
    return f"{mean:+.2f} [{low:+.3f}, {high:+.3f}]" if np.isfinite(low) else f"{mean:+.2f}（无区间）"


def _baseline_result(rf: pd.DataFrame) -> str:
    improves = rf["mae_delta_ci95_high"].lt(0)
    if improves.all():
        return "本次评估的三个划分中，Ry 集成相对标准 RF 的 MAE 差值区间都低于零。"
    if improves.any():
        return "只有部分划分的 MAE 差值区间低于零，本次评估不支持跨划分一致改善。"
    if rf["mae_delta_ci95_high"].notna().all():
        return "三个划分都没有显示 Ry 集成的 MAE 低于标准 RF 的配对区间证据。"
    return "种子数不足以在全部划分上估计配对区间，以下仅描述本次结果。"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args(argv)
    print(write_report(args.results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

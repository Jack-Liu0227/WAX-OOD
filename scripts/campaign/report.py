"""Generate a Chinese methods and results report from campaign tables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from campaign.naming import METHOD_NAMES, method_label
from scripts.campaign.plot_comparison import figure_name


def named_methods(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.assign(policy=frame.policy.replace(METHOD_NAMES)).rename(
        columns={"policy": "method_name"}
    )


def markdown_table(frame: pd.DataFrame) -> str:
    def cell(value: Any) -> str:
        if isinstance(value, (float, np.floating)):
            if np.isinf(value):
                return "∞" if value > 0 else "−∞"
            return f"{value:.4f}" if np.isfinite(value) else "NA"
        return str(value).replace("|", "/").replace("\n", " ")
    lines = ["| " + " | ".join(map(str, frame.columns)) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    lines.extend("| " + " | ".join(cell(value) for value in row) + " |"
                 for row in frame.itertuples(index=False, name=None))
    return "\n".join(lines)


def generate_campaign_report(
    output: Path, manifest: dict[str, Any], metrics: pd.DataFrame, coverage: pd.DataFrame,
    comparisons: pd.DataFrame, fits: pd.DataFrame,
) -> None:
    if manifest.get("protocol") == "set_sa_bo":
        _generate_set_report(output, manifest, metrics, coverage, comparisons, fits)
        return
    scope = ("配置定义的完整比较矩阵" if manifest["result_scope"] == "configured_matrix" else
             "指定子集，结论仅适用于本次运行条件")
    fit_summary = fits.reindex(columns=[
        "task_id", "model_id", "acquisition_rule", "policy", "beta_y", "beta_x",
        "supported_fraction", "prior_information_fraction",
    ])
    word_protocol = manifest.get("protocol") in {"sa_bo", "sa_bo_a0_a5"}
    labels = METHOD_NAMES
    lines = ["# SA-BO acquisition comparison" if word_protocol else "# 合金设计策略比较",
             "", f"运行范围：{scope}。",
             f"已完成 {manifest['finished_runs']} / {manifest['expected_runs']} 次配置内运行。",
             f"种子：{manifest.get('seeds', [])}；代理：{', '.join(manifest.get('models', []))}。",
             "结果允许方法无优势、校准过宽、门控失效等结论；没有预设 Full SA-BO 必须获胜。", "",
             "## 采集方法", "",
             "| 方法 | 策略键 | 不确定性 | 采集规则 |",
             "| --- | --- | --- | --- |"]
    definitions = [
             "| Random | random | 原始标准差，仅用于诊断 | 均匀随机 |",
             "| Greedy | greedy | 原始标准差，仅用于诊断 | 按预测均值排序 |",
             "| UCB | ucb | 原始标准差 | 按 μ + κσ 排序 |",
             "| Standard BO | ei | 原始标准差 | 全池 EI |",
             "| Coverage-aware batch acquisition | state_aware | 原始标准差 | 覆盖区用 UCB，未覆盖区按均值探索并限制同簇名额 |",
             "| Nearest-neighbor distance ablation | state_aware_nn | 原始标准差 | 覆盖区用 UCB，未覆盖区优先选距离最远的候选 |",
             "| Global recalibration | ei_global | 全局重校准 | 全池 EI |",
             "| Severity calibration | ei_severity | 两轴严重度校准 | 全池 EI |",
             "| Gate only | ei_gate_raw | 原始标准差 | EI + 门控探索 |",
             "| Full SA-BO | ei_gate_severity | 两轴严重度校准 | EI + 门控探索 |",
             "| Shift-weighted conformal | ei_shift_weighted | 密度比加权的独立留出区间 | 有限区间用 EI；无界区间仅用于补位 |"]
    for definition in definitions:
        _, policy, rest = definition.split(" | ", 2)
        if manifest.get("protocol") == "legacy_comparison" or policy in metrics.policy.unique():
            lines.append(f"| {labels[policy]} | {policy} | {rest}")
    lines += ["", "[方法名称表](method_names.csv)列出各方法对应的策略键。",
             "PI 与 pessimistic_20 是预设的次级采集规则，结果与 EI 分开汇总。", "",
             "## 公式、底层实现与来源", "",
             "方法规格来源为 Severity_aware_BO_project_v2-2.docx 第 3.1–3.5 节、表 2 和表 3。",
             r"当前标签集为 $L_t=\{y_i\}_{i=1}^n$，定义训练标签尺度：", "",
             r"$$d_y=\mathrm{median}_j\frac{1}{n-1}\sum_{i\ne j}|y_j-y_i|.$$", "",
             (r"$$\hat r_y(x)=\frac{n^{-1}\sum_i|\mu(x)-y_i|}{d_y},\quad"
             r"r_y(x)=\frac{n^{-1}\sum_i|y(x)-y_i|}{d_y}.$$"), "",
             "前者用于选点，后者只在揭示标签后用于评价。常数标签导致分母为零时直接报错。",
             r"$r_x$ 为候选到当前标签集的平均 5NN 距离，除以标签集内部 LOO 5NN 距离中位数。",
             "缩放器只拟合当前标签集。几何覆盖阈值取当前标签集内部距离比的配置分位数，默认 95%。", "",
             "每轮构造 top 10/20/30% frontier、标签集内 KMeans 留簇和 random 5-fold。",
             "每个内部训练部分重新拟合模型、缩放器和距离基线，记录留出误差及两轴严重度。", "",
             r"$$\log(|e|/\sigma)=\alpha+\beta_y\log\hat r_y+\beta_x\log r_x.$$", "",
             "实现使用 scipy least_squares 的 Huber loss；附加向 beta_y=0.3 收缩的残差。",
             "同一样本多次留出时，回归残差权重为出现次数的平方根倒数。",
             "按样本 ID 固定随机拆分 law_fit 和 quantile，避免同一误差同时拟合误差律并估算分位。",
             "这是相对原项目说明的明确实现细化。内部训练部分仍会重叠，因此不能宣称严格 split-conformal 保证。", "",
             r"$$s(x)=\max(\sigma,\epsilon)\exp(\alpha+\beta_y\log\hat r_y+\beta_x\log r_x).$$", "",
             "epsilon 为当前训练标签尺度乘配置 sigma_floor_fraction，触发次数记录在 calibration_fit。",
             ("分位集按 Word 对留出观测的 |e|/s 直接取有限样本顺序统计量。"
              if word_protocol else "旧协议先对重复留出 ID 取最大 |e|/s，再取有限样本分位。"), "",
             (r"$$k=\lceil(m+1)0.9\rceil,\quad\hat q=a_{(k)},\quad"
             r"I_{90}(x)=[\mu-\hat q s,\mu+\hat q s],\quad\sigma_{cal}=\hat q s/\Phi^{-1}(0.95).$$"), "",
             "样本数不足以产生有限分位时直接报错。Global recalibration 只用 random 5-fold 的原始误差比估计一个全局因子。",
             "raw 区间使用 mu ± Phi^-1(0.95) sigma；其覆盖质量需要检验。", "",
             "门控仅使用内部留簇观测。按配置固定 r_x 箱逐箱计算 raw sigma 与绝对误差的 Spearman，",
             "在箱内按样本 bootstrap 得到 90% 相关区间。首次下界不大于零的箱下界为 r_x*。",
             "样本不足或 sigma 恒定等不可评估的箱不触发阈值。",
             "空箱不触发阈值；全部可评估箱都有正相关证据时阈值为无穷，候选全部 supported。",
             "没有可评估箱时单独记录证据不足。covered 距离分区和 supported 信息性分区均保留。", "",
             r"$$EI=(\mu-y^+)\Phi(z)+\sigma_{used}\phi(z),\quad z=(\mu-y^+)/\sigma_{used}.$$", "",
             "rho=0.25 的探索配额按 floor(rho*b+0.5) 取整，rho>0 至少一个槽位。",
             "unsupported 按 mu 降序且每簇最多一个；supported 按 EI。探索候选不足时先补 supported；",
             "supported 不足时继续补 unsupported 并放松簇约束。每个回退原因都记录。", "",
             r"$$skill=MAE(\bar y_{L_t},y_{batch})/MAE(\mu,y_{batch}).$$", "",
             "skill 分 supported/unsupported 记录，低于 1 表示不如训练均值；该指标只记录，不停止实验。",
             "观测缺席的区域会重置连续低 skill 计数。", "",
             "## 数据隔离与评价边界", "",
             "先预测并冻结整批候选，再读取实际标签，下一轮重新训练。selections.csv 中 mu/sigma/interval 为选点时的值。",
             "A4/A5 的门控和探索簇只拟合当前 L_t。",
             ("按 Word §4.1：S1 初始标签不高于全池 P80；S2 仅排除单个成分簇；"
              "S3 同时满足两项。场景簇仅用配置中 composition 特征拟合。"
              if word_protocol else "旧基准 S2 同时排除隐藏簇及全局 top-5%。"),
             "[初始划分表](../data/initial_design.csv)记录逐场景、逐种子的样本 ID、哈希及约束计数。",
             "按 task/model/acquisition 预先规定使用所有方法 的 realized r_y 三分位，标签揭示后统一计算并保存 cutpoints。",
             "表中 Wilson 区间仅是描述性区间；跨种子重复材料不是独立实验。H1a 在 seed 层配对高低箱 coverage。",
             "超出校准范围比较使用 realized_r_y 与内部留出 realized_r_y 最大值，避免把预测严重度与实测严重度混比。",
             "H2/H3 先在每个 seed 内平均簇 case，再 Wilcoxon。未命中时间用预算上限截断，并保留命中事件标志。",
             "BH 校正覆盖每个 model/acquisition/hypothesis/endpoint 家族内的所有任务、场景及对照。",
             "少于 5 个配对 seed 不计算 p 值。S1、S2、S3 和强度、延伸率、额外验证任务分别展示。", "",
             "## 结果汇总", ""]
    summary = metrics.groupby(["task_id", "model_id", "acquisition_rule", "scenario", "policy"]
                              ).agg(mean_auc=("normalized_discovery_auc", "mean"),
                                    hidden_auc=("hidden_discovery_auc", "mean"),
                                    mean_first_top_budget=("restricted_first_top_budget", "mean"),
                                    mean_best=("best_measured", "mean"),
                                    seeds=("seed", "nunique")).reset_index()
    lines.append(markdown_table(summary.assign(policy=summary.policy.map(labels))))
    for keys, group in metrics.groupby(["task_id", "model_id", "acquisition_rule"]):
        task, model, acquisition = keys
        means = group.groupby("policy").normalized_discovery_auc.mean()
        best = means.idxmax()
        lines += ["", f"### {task} / {model} / {acquisition}", "",
                  (f"当前配置内等权场景平均 AUC 最高为 {METHOD_NAMES[best]}，"
                  f"AUC={means[best]:.4f}。"),
                  "该排名只描述当前运行；有限种子和轮数不能证明方法普遍占优。", "",
                  f"![{task} {model}](" + figure_name(task, model, acquisition) + ")"]
    lines += ["", "## 前沿覆盖率和区间宽度", "",
              markdown_table(named_methods(coverage)[["task_id", "model_id", "acquisition_rule", "method_name",
                                       "axis", "bin", "n", "coverage_90", "in_85_95_band",
                                       "normalized_mean_width", "n_unbounded", "beyond_calibration_n",
                                       "beyond_calibration_coverage"]]), "",
              "H1b 的目标是每箱 85%–95%，过宽导致接近 100% 覆盖不能直接称为成功。",
              "beyond_calibration_n 为零时不能检验向校准范围之外的泛化。", "",
              "## H1a/H2/H3 配对检验", ""]
    lines.append(markdown_table(comparisons) if not comparisons.empty else "尚无可计算的对照。")
    lines += ["", "## 校准和门控诊断", "",
              markdown_table(named_methods(fit_summary.groupby(["task_id", "model_id", "acquisition_rule", "policy"]
                                          ).agg(beta_y=("beta_y", "mean"),
                                                beta_x=("beta_x", "mean"),
                                                supported_fraction=("supported_fraction", "mean"),
                                                prior_fraction=("prior_information_fraction", "mean")
                                                ).reset_index())), "",
              "prior_information_fraction 是按设计矩阵计算的先验惩罚信息占比诊断，不是贝叶斯后验概率。",
              "## 文件与复现", "",
              "data/campaign.sqlite 用 gzip CSV BLOB 保存每次运行的 7 张原始表，单次运行事务提交，支持 --resume。",
              "data/selections.csv 与 rounds.csv 便于直接查看；diagnostics 保存汇总、覆盖、检验、拟合与 skill。",
              "全候选预选快照默认只保存第一个 seed；每个 seed 的被选样本预测都保存。",
              "source.zip 保存代码、配置、测试和本方法说明，provenance.json 保存输入与代码哈希及环境。",
              "断点恢复要求配置、代码、输入和环境的 fingerprint 全部相同，防止混合不同定义的结果。",
              "原始观测可通过 scripts.campaign.run.read_run_tables 读取。",
              "主方法不具有设计诱导 OOD 下的形式覆盖保证，是否达到目标依赖本报告的真实回溯观测。", ""]
    path = output / "diagnostics" / "campaign_report_zh.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)


def _generate_set_report(
    output: Path, manifest: dict[str, Any], metrics: pd.DataFrame, coverage: pd.DataFrame,
    comparisons: pd.DataFrame, fits: pd.DataFrame,
) -> None:
    """Document the set protocol using its actual definitions and all registered methods."""
    summary = (metrics.groupby(["task_id", "model_id", "scenario", "seed", "policy"])
               [["normalized_discovery_auc", "hidden_discovery_auc", "restricted_first_top_budget",
                 "restricted_first_top_in_cluster_budget"]].mean().reset_index())
    grouped = summary.groupby(["task_id", "model_id", "scenario", "policy"]).agg(
        discovery_auc=("normalized_discovery_auc", "mean"),
        hidden_auc=("hidden_discovery_auc", "mean"),
        first_top_budget=("restricted_first_top_budget", "mean"),
        hidden_first_top_budget=("restricted_first_top_in_cluster_budget", "mean"),
        paired_seeds=("seed", "nunique"),
    ).reset_index()
    grouped["policy"] = grouped.policy.map(method_label)
    lines = ["# Set-SA-BO 新代码模拟结果", "",
             f"完成 {manifest['finished_runs']} / {manifest['expected_runs']} 次运行。",
             f"运行范围：{manifest['result_scope']}。种子：{manifest['seeds']}。", "",
             "所有方法共享每个任务、案例和种子的相同初始样本 ID。候选目标值仅用于选点后的评价。",
             "集合级 Rx 为压缩经验分布的质量守恒 1-Wasserstein 距离与已测集随机 CV 基准之比。",
             "批选覆盖增益为加权原型最近距离缩减，是设施选址目标；它与质量守恒 W1 分开记录。",
             "目标前沿校准按样本 ID 区分参数拟合和分位数校准；尺度选择使用拟合集内部留出折。",
             "OOF 训练集重叠及自适应 OOD 采样不满足交换性，本结果不声称严格覆盖保证。", "",
             "## 发现效率", "", markdown_table(grouped), "",
             "同一 seed 的隐藏簇案例先求均值，再作为一个配对重复。未命中事件按预算上限截尾，原始事件标志保留。", "",
             "## 配对假设检验", "",
             markdown_table(comparisons) if not comparisons.empty else "当前子集不足以计算配对检验。", "",
             "## 采样后区间覆盖", "",
             "这里的覆盖率针对各策略实际测量的样本。固定候选池比较见独立 fixed_pool 结果。", "",
             markdown_table(coverage), "", "## 输出与复现", "",
             "原始逐轮数据见 data/rounds.csv，逐点记录见 data/selections.csv。",
             "诊断表见 diagnostics/，配置与输入、源码身份见 effective_config.json 和 provenance.json。",
             "source.zip 保存运行时源码；SQLite 保存逐运行检查点，支持指纹一致的 --resume。",
             "所有本次生成的图均为 600 dpi PNG。", ""]
    path = output / "diagnostics" / "campaign_report_zh.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    os.replace(temporary, path)

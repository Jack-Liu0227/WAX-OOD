# WaX 最新结果总览

本报告汇总当前保留的三组最终结果，所有数值均从相邻 CSV/JSON 自动读取。报告用于检查结果和决定下一步分析，不修改论文正文，也不把探索性结果写成确认性结论。

## 一、最终结果目录

| 目录 | 定位 | 规模与状态 |
|---|---|---|
| `output/wax_followups` | Composition/process attribution 与 LOCO subgroup attribution | W1 232 splits；Pure LOCO 40 folds；W2 40 folds |
| `output/acquisition/full_acquisition` | WaX contribution、uncertainty、random 正式比较 | 8 tasks；40 task-fold jobs；1,800 trajectories；0 failures |
| `output/acquisition/secondary_geometry_oracle` | k-center 几何基线与 oracle-error 诊断上界 | 8 tasks；40 task-fold jobs；80 trajectories；0 failures |

正式 acquisition 与 secondary diagnostic 是两类互补实验，不是同一实验的旧版和新版。最近一次 resume 中，正式实验有 1,800 条、补充实验有 80 条已完成轨迹被正确跳过；因此有效结果数分别是 1,800 和 80，不能把 `complete_count=0` 误读为没有结果。

## 二、方法设置与解释边界

正式 WaX 分析保持 `p=1, q=2, alpha=1, beta=2`、exact OT、uniform weights、train-only standardization 和 median imputation。W2 敏感性分析使用 `p=q=2` 重新计算 coupling，并以 U-WaX coordinate subspaces 汇总 composition/process；它是独立模型，不能与 W1 数值混合。

WaX relevance 解释所选 Wasserstein 模型及其固定 optimal coupling 中的 transport cost。它不等价于因果贡献、预测置信度、加入样本后的反事实收益，也不包含 feature 改变后 optimal matching 重新排列的 counterfactual。

## 三、Composition 与 processing attribution

| 任务 | Composition | Processing | 特征角色覆盖（comp/proc） |
|---|---:|---:|---:|
| Al UTS | 43.2% | 56.8% | 18/13 |
| HEA El | 79.6% | 20.4% | 14/8 |
| HEA UTS | 79.6% | 20.4% | 14/8 |
| Matbench Steel YS | 100.0% | N/A | 14/0 |
| Steel El | 100.0% | N/A | 19/0 |
| Steel UTS | 100.0% | N/A | 19/0 |
| Ti El | 71.0% | 29.0% | 9/6 |
| Ti UTS | 71.0% | 29.0% | 9/6 |

Steel 和 Matbench Steel 没有 processing 变量，所以 processing 显示为 `N/A`，不能解释为“processing shift 等于 0”。HEA El/UTS、Steel El/UTS、Ti El/UTS 共享相同 X 空间和 split，其 WaX 分解相同是输入几何的确定性结果，不是不同预测目标独立产生的证据。

W1 role conservation 的数据库级最大残差为 `1.400e-08`。W2 最大 conservation residual 为 `1.421e-14`，最大 orthogonality error 为 `0.0e+00`。40 个 LOCO folds 上，W1 与 W2 role share 的 Spearman 相关为 `0.945`，平均绝对差为 `0.031`；这支持总体排序具有敏感性稳健性，但不表示两个距离模型相同。

![Composition/process attribution 主图](output/wax_followups/figures/figure_role_attribution_main.png)

数据入口：[Pure LOCO 汇总](output/wax_followups/source_data/role_task_loco_summary.csv)；[全环境汇总](output/wax_followups/source_data/role_environment_summary.csv)。

![按 held-out LOCO cluster 展开的 composition/process attribution](output/wax_followups/figures/figure_role_attribution_loco_by_cluster.png)

数据入口：[cluster-resolved role attribution](output/wax_followups/source_data/role_loco_cluster_attribution.csv)；[fold-level role attribution](output/wax_followups/source_data/role_split_wide.csv)。

![W1 与 W2 U-WaX role attribution 敏感性](output/wax_followups/figures/figure_role_w2_sensitivity.png)

数据入口：[W1/W2 对照](output/wax_followups/source_data/w1_w2_role_comparison.csv)；[特征角色审计](output/wax_followups/source_data/feature_role_audit.csv)。

## 四、LOCO subgroup attribution

矩阵固定为“行 = held-out test cluster，列 = source training cluster”。`source_relevance_share` 衡量固定 coupling 的 cluster-pooled relevance；`transport_burden = relevance share / training mass share`，大于 1 表示该 source cluster 承担了高于样本质量占比的 transport burden。

| 独立 X 空间 | 有效 source clusters | 最大 source share（均值） | 最大 burden |
|---|---:|---:|---:|
| Al UTS | 3.40 | 47.1% | 2.28 |
| HEA UTS | 3.70 | 37.1% | 1.71 |
| Matbench Steel YS | 3.60 | 39.4% | 1.46 |
| Steel UTS | 2.44 | 67.6% | 3.20 |
| Ti UTS | 3.77 | 36.0% | 1.43 |

Steel 的 source relevance 最集中，而 Ti 更分散。高 burden 可以定位需要检查的 source/held-out 方向，但单独不能证明 coverage deficit 的因果来源，也不能证明某个 cluster 加入训练后必然改善预测。

![LOCO subgroup attribution 主图](output/wax_followups/figures/figure_loco_subgroup_main.png)

数据入口：[cluster relevance/burden](output/wax_followups/source_data/cluster_wax.csv)；[all 25 source-cluster maxima](output/wax_followups/source_data/cluster_max_burden.csv)；[burden 排序](output/wax_followups/source_data/cluster_burden_ranking.csv)。

![全部任务的 cluster-pooled WaX relevance](output/wax_followups/figures/figure_loco_subgroup_all_relevance.png)

数据入口：[cluster relevance/burden](output/wax_followups/source_data/cluster_wax.csv)。

![全部任务的 transport burden](output/wax_followups/figures/figure_loco_subgroup_all_burden.png)

数据入口：[cluster relevance/burden](output/wax_followups/source_data/cluster_wax.csv)。

## 五、正式 acquisition experiment

正式实验使用 256 棵树的 Random Forest，partition seeds 为 `17, 29, 43`，model seeds 为 `1001, 2003, 3001`，random acquisition seeds 为 `101, 211, 307`，预算为 `0.0, 0.05, 0.1, 0.2, 0.4`。统计单位是 task，覆盖 8 tasks × 5 LOCO folds，failure log 为空。

Relative-MAE normalized AULC 越小越好。WaX 相对 random 的平均差为 `+0.0140`，95% CI `-0.0080` 至 `+0.0324`，任务胜出 `1/8`；相对 uncertainty 的平均差为 `+0.0027`，95% CI `-0.0145` 至 `+0.0207`，任务胜出 `4/8`。两个置信区间均跨 0，因此不能主张 WaX acquisition 普遍优于或普遍劣于比较策略。

| 任务 | WaX AULC | WaX - random | WaX - uncertainty |
|---|---:|---:|---:|
| Al UTS | 0.840 | +0.029 | +0.003 |
| HEA El | 0.859 | +0.037 | +0.006 |
| HEA UTS | 0.829 | +0.006 | -0.041 |
| Matbench Steel YS | 0.859 | +0.052 | +0.058 |
| Steel El | 0.784 | +0.031 | -0.008 |
| Steel UTS | 0.934 | +0.002 | -0.004 |
| Ti El | 0.764 | -0.052 | +0.013 |
| Ti UTS | 0.920 | +0.008 | -0.005 |

表中负差值表示 WaX 的 error AULC 更低。优势主要出现在部分任务，而不是跨任务一致出现。

在 40% acquisition budget，task-balanced relative MAE 为：WaX `0.733`、random `0.727`、uncertainty `0.739`。对应 fixed-reference W_x closure 为：WaX `6.28%`、random `5.67%`、uncertainty `5.26%`。

这说明当前 WaX score 更直接地优化 transport geometry；几何 closure 的改善没有稳定转化为 MAE 改善。`I_l = mR_l/W_x` 是当前 transport cost 的 attribution，不是加入该样本后的 marginal predictive utility。

![正式 acquisition 主图](output/acquisition/full_acquisition/figures/main/figure_acquisition_main.png)

数据入口：[task-balanced MAE](output/acquisition/full_acquisition/source_data/task_balanced_curves.csv)；[fixed-reference W_x closure](output/acquisition/full_acquisition/source_data/task_balanced_support_curves.csv)；[配对效应](output/acquisition/full_acquisition/source_data/paired_effect_summary.csv)。

数据入口：[task-policy AULC](output/acquisition/full_acquisition/source_data/task_policy_aulc.csv)；[sample efficiency](output/acquisition/full_acquisition/source_data/sample_efficiency.csv)。

## 六、k-center 与 oracle 诊断

Secondary experiment 仅使用一个 partition seed 和一个 model seed，共 80 条轨迹。k-center 只访问 feature geometry，可以作为补充几何基线；oracle-error 使用 candidate labels，只是诊断上界，不能作为可部署 acquisition 策略，也不能与正式三策略的多 seed 结果作同等统计推断。

在 40% budget，k-center 的 relative MAE 为 `0.702`，oracle diagnostic 为 `0.653`。这些结果用于说明几何覆盖和标签信息上界，而不是替代正式主实验。

![几何基线与 oracle 诊断](output/acquisition/secondary_geometry_oracle/figures/figure_acquisition_secondary.png)

数据入口：[secondary MAE](output/acquisition/secondary_geometry_oracle/source_data/secondary_task_balanced_curves.csv)；[secondary W_x closure](output/acquisition/secondary_geometry_oracle/source_data/secondary_task_balanced_support_curves.csv)。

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
| WaX 派生数据库 | [wax_followups.duckdb](output/wax_followups/data/wax_followups.duckdb) |
| WaX validation | [validation_summary.json](output/wax_followups/validation_summary.json) |
| 全部 WaX source tables | [source_data](output/wax_followups/source_data) |
| 正式 acquisition 原始表 | [acquisition_runs.csv](output/acquisition/full_acquisition/acquisition_runs.csv) |
| 正式 acquisition 统计 | [acquisition_statistics.json](output/acquisition/full_acquisition/acquisition_statistics.json) |
| 正式 acquisition source tables | [source_data](output/acquisition/full_acquisition/source_data) |
| Secondary 原始表 | [acquisition_runs.csv](output/acquisition/secondary_geometry_oracle/acquisition_runs.csv) |
| Secondary 统计 | [secondary_acquisition_statistics.json](output/acquisition/secondary_geometry_oracle/secondary_acquisition_statistics.json) |
| 迁移审计 | [results_migration_audit.json](output/results_migration_audit.json) |

## 十、去版本化迁移记录

| 原路径 | 最终路径 | 文件数 | 内容保持 |
|---|---|---:|---:|
| `output/wax_followups_v1` | `output/wax_followups` | 57 | 是 |
| `output/acquisition/full_acquisition_v4` | `output/acquisition/full_acquisition` | 1,829 | 是 |
| `output/acquisition/secondary_geometry_oracle_v1` | `output/acquisition/secondary_geometry_oracle` | 96 | 是 |

目录移动后文件内容聚合哈希保持一致。执行时生成的 `run_config.json` 和内部 `analysis_id` 保持原样，作为不可变 provenance；最终目录、当前 YAML 配置、派生数据库和本报告名称均不再使用版本后缀。

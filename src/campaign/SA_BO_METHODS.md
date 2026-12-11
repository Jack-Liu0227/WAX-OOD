# SA-BO：A0–A6 的公式、代码和验证状态

编号以 `Severity_aware_BO_project_v2-2.docx` §3、表 2 和表 3 为准。旧合金设计基准里的 `A4` 是 `state_aware`，与本项目的 `A4` 不同。

## 采集规则

考虑最大化任务。令 $L_t$ 为本轮开始时的已测集，$U_t$ 为未测池，$b$ 为批量，$y^+=\max_{i\in L_t}y_i$。本轮预测均值为 $\mu(x)$，原始标准差为 $\sigma(x)$。固定批量内按分数降序取样，分数并列时按样本 ID 排序。`

$$
\Delta(x)=\mu(x)-y^+,\qquad
\operatorname{EI}(x;\sigma')=\Delta(x)\Phi\!\left(\frac{\Delta(x)}{\sigma'}\right)
 +\sigma'\phi\!\left(\frac{\Delta(x)}{\sigma'}\right).
$$

这里 $\Phi,\phi$ 是标准正态分布函数和密度，$\sigma'\to 0$ 时 EI 为 $\max(\Delta,0)$。每轮先冻结选点和预测，再揭示这批样本的真实值。

| Arm | 策略键 | 原理 |
| --- | --- | --- |
| A0 Random | `random` | 从 $U_t$ 等概率无放回抽取 $b$ 个。每个无序批次概率为 $1/\binom{|U_t|}{b}$。 |
| A1 Standard BO | `ei` | 全池按 $\operatorname{EI}(x;\sigma)$ 排序。 |
| A2 Global recalibration | `ei_global` | 从随机内部留出得到统一乘子 $c_g$，全池按 $\operatorname{EI}(x;c_g\bar\sigma)$ 排序。 |
| A3 Severity calibration | `ei_severity` | 用两个严重度坐标校准不确定性，全池按 $\operatorname{EI}(x;\sigma_{\mathrm{cal}})$ 排序。 |
| A4 Gate only | `ei_gate_raw` | 有支持的槽位按 $\operatorname{EI}(x;\sigma)$ 排序；无支持的探索槽位按 $\mu$ 排序并限制同簇名额。 |
| A5 Full SA-BO | `ei_gate_severity` | 用 A4 的门和探索规则，用 A3 的 $\sigma_{\mathrm{cal}}$ 计算有支持槽位的 EI 和报告区间。 |
| A6 Shift-weighted conformal | `ei_shift_weighted` | 将已测集独立留出，按候选与校准源域的密度比加权。用有限区间的半宽换算标准差后算 EI，无界时执行显式回退。 |

实现入口：[policies.py](policies.py)、[engine.py](engine.py)。原始正态区间为 $\mu\pm z_\ell\sigma$，其中 $z_\ell=\Phi^{-1}((1+\ell)/2)$，默认 $\ell=0.9$。A0 用原始预测和区间做诊断，抽样本身不读取它们。

## 两轴严重度与 A2/A3 校准

$$
d_y=\operatorname{median}_j\frac{\sum_{i\ne j}|y_j-y_i|}{n-1},\qquad
\hat r_y(x)=\frac{\sum_i|\mu(x)-y_i|}{n\,d_y},\quad
r_y(x)=\frac{\sum_i|y(x)-y_i|}{n\,d_y}.
$$

第一项分子是点质量 $\delta_{\mu(x)}$ 与经验标签分布的 $W_1$。$\hat r_y$ 用于采集，$r_y$ 只在揭示真实值后评价。该坐标表示与训练标签分布的相对距离；落在训练范围内也可以有较大的比值。$d_y=0$ 时实现报错。

$$
\tilde x=\operatorname{StandardScaler}_{L_t}(x),\qquad
D_k(x,L_t)=\frac1k\sum_{j\in\operatorname{kNN}(\tilde x,\tilde L_t)}\|\tilde x-\tilde x_j\|_2,\qquad
r_x(x)=\frac{D_k(x,L_t)}{\operatorname{median}_{j\in L_t}D_k(x_j,L_t\setminus\{j\})}.
$$

默认 $k=5$，分母退化时采用实现规定的单位距离。模型特征和顺序来自配置。实现：[severity.py](severity.py)、[coverage.py](coverage.py)。

每轮在 $L_t$ 内做顶部 10%、20%、30% 留出、KMeans 逐簇留出及随机五折。每个划分分别拟合代理和分母，获得 $e_j=y_j-\mu_j$。令 $\epsilon=d_y\times10^{-6}$（默认），$\bar\sigma=\max(\sigma,\epsilon)$，且 $Q_\ell(a)=a_{(\lceil(m+1)\ell\rceil)}$ 是 $m$ 个分数的有限样本顺序统计量。

$$
c_g=\frac{Q_\ell\{\,|e_j|/\bar\sigma_j:\text{随机折}\,\}}{z_\ell},\qquad
\log\frac{\max(|e_j|,\epsilon)}{\bar\sigma_j}
=\alpha+\beta_y\log\max(\hat r_{y,j},10^{-12})+\beta_x\log\max(r_{x,j},10^{-12})+\eta_j.
$$

A3 按样本 ID 随机划分误差律拟合集及分位数集；对重复留出的拟合残差乘 $1/\sqrt{m_j}$ 后做 Huber 回归，并给 $\beta_y$ 加入残差 $\sqrt{\lambda}(\beta_y-0.3)$，默认 $\lambda=5$。留给分位数的 ID 若出现多次，取最大绝对误差分数：

$$
s(x)=\bar\sigma(x)\exp\!\left[\alpha+\beta_y\log\max(\hat r_y,10^{-12})+\beta_x\log\max(r_x,10^{-12})\right],\quad
a_i=\max_{j:\operatorname{ID}(j)=i}\frac{|e_j|}{s_j},\quad
q=Q_\ell(a),\quad I_\ell(x)=\mu(x)\pm q\,s(x),\quad \sigma_{\mathrm{cal}}=q\,s(x)/z_\ell.
$$

重复 ID 取最大值可能使区间变宽。内部划分的训练样本会重叠，选中候选还会随轮次改变；A2/A3 的覆盖率在回放里按经验值检验。实现：[calibration.py](calibration.py)。

## A4/A5 门控和选点

固定 $r_x$ 分箱。每箱只用内部留簇样本，计算 Spearman $\rho_h=\operatorname{corr}(\operatorname{rank}\sigma_j,\operatorname{rank}|e_j|)$，默认对该箱有放回抽样 1,000 次，以第 5 和第 95 百分位作区间。样本不足或 Spearman 不可定义的箱单独记录。

$$
r_x^*=\min\{\text{箱下界}_h: h\text{ 可评估且 }\mathrm{CI}_{0.90}^{\mathrm{low}}(\rho_h)\le0\},\qquad
\mathrm{supported}(x)=\mathbf1[r_x(x)\le r_x^*].
$$

触发集合为空时 $r_x^*=+\infty$。这是“缺少正相关证据”的判据。门关闭时，给无支持区预留 $b_e=\min(b,\max(1,\lfloor 0.25 b+0.5\rfloor))$ 个槽位；实际探索比例沿任务配置。用只在当前 $L_t$ 拟合的 KMeans 为探索分簇，按 $\mu$ 取每簇至多 1 个。探索候选不足先用支持区补位，支持区仍不足时放宽探索簇上限。固定场景簇仍用于评估隐藏簇发现和批次多样性。

技能监控在揭示标签后按槽位区域计算 $\mathrm{skill}=\operatorname{MAE}(y,\bar y_{L_t})/\operatorname{MAE}(y,\mu)$。小于 1 表示不如训练均值；回放只记日志。实现：[adaptation.py](adaptation.py)、[policies.py](policies.py)、[engine.py](engine.py)。

## A6 加权分位数和能力边界

每轮默认按 75%/25% 将 $L_t$ 拆成代理训练和独立校准两部分。用训练部分拟合代理，并以其标签尺度计算 $\epsilon$。校准分数为 $a_i=|y_i-\mu_i|/\bar\sigma_i$。回放实现用逻辑回归区分训练特征与当前未测池特征；若 $D=1$ 是来自未测池，估计权重为

$$
\hat w(x)=\frac{\Pr(D=1\mid x)}{\Pr(D=0\mid x)}\frac{n_{\mathrm{train}}}{n_{\mathrm{pool}}}.
$$

设 $W=\sum_i w_i+w(x)$。加权经验分布将校准分数 $a_i$ 的质量设为 $w_i/W$，将候选自己的质量 $w(x)/W$ 放在 $+\infty$。取该分布的下侧 $\ell$ 分位数：

$$
q_w(x)=\inf\{q:\sum_{i:a_i\le q}w_i\ge\ell W\},\qquad
I^w_\ell(x)=\mu(x)\pm q_w(x)\bar\sigma(x),\quad
\sigma_w(x)=q_w(x)\bar\sigma(x)/z_\ell.
$$

若有限分数的总质量不足，即 $w(x)/W>1-\ell$，$q_w=+\infty$。A6 优先选有有限区间的候选并用 $\operatorname{EI}(x;\sigma_w)$ 排序；需要补位时只对无界候选用原始 EI，并保留其原始无界区间和选点原因。这样的区间虽然覆盖必然为真，但对决策没有有限宽度信息，结果表单列无界数。A6 训练只用已测集的一部分，比较发现速度时要把这一训练样本量差异算进去。

实现：[weighted_conformal.py](weighted_conformal.py)、[engine.py](engine.py)。`weighted_conformal_quantiles` 可直接接收已知权重。在 Fannjiang 等人的设计诱导偏移设定中，split 形式的权重需要对应给定训练集的实际设计分布，且条件标签机制与支撑重叠满足条件（[论文](https://doi.org/10.1073/pnas.2204569119)）。本回放估计的是均匀池特征分布与已测源域的比值，最终测试输入由自适应 EI 批选决定，S1/S3 还按真实目标截断初始集。因此 A6 是一个可运行的加权比较臂，其结果不能当作该定理对当前回放的形式覆盖保证。

## 其余方法

| 策略键 | 打分或槽位规则 |
| --- | --- |
| `greedy` | 取最大的 $\mu$。 |
| `ucb` | 取最大的 $\mu+\kappa\sigma$，默认 $\kappa=1$。 |
| `state_aware` | 以 $L_t$ 内部 LOO 距离比的 95% 分位数判定几何覆盖，覆盖区按 UCB，未覆盖区按 $\mu$ 且限制同簇名额。 |
| `state_aware_nn` | 同一几何覆盖规则，未覆盖区改为按 $r_x$ 从大到小选，不限制同簇名额。这里用的是平均 kNN 距离比。 |

另外，`pi` 和 `pessimistic_20` 是 A1–A5 可替换 EI 的评分规则，并非独立 arm。分别是 $\Phi(\Delta/\sigma')$ 和 $\mu+\Phi^{-1}(0.2)\sigma'$；有门控时只替换支持区评分。

## 当前证据和缺口

核心机制是：用目标轴和协变量轴解释原始不确定性的误差尺度，再用协变量轴检验原始不确定性还能否给误差排序，以此分配利用与探索槽位。最直接的可证伪比较是 A3 对 A2、A4 对 A1、A5 对 A3，以及 A5 对 A4。若全局校准达到同样的覆盖与发现速度，两轴校准的增量价值就没有得到支持。该判断来自项目规格与本地结果，未重新做查新。

- 最完整的统一历史结果是 [Ti-UTS / RF / 5 seeds](../../output/campaign/ti_uts_unified/strategy_comparison_rf_5seed/manifest.json) 的 250 次运行，最长 15 轮。旧门控和探索簇规则与当前实现不同。另有 Ti-UTS/RF+CatBoost 的单种子两轮检查，以及其余任务的 RF 单种子一轮检查。
- 历史 Ti-UTS 最高目标严重度三分箱中，A1/A2/A3/A5 覆盖分别为 50.4%/77.4%/99.7%/99.1%，A3/A5 的平均归一化区间宽度分别为 A1 的约 4.65/3.35 倍。A3 超出内部校准范围的被选记录只有 2 条，A5 只有 1 条。H1b 仍未达到；H1a 有方向性信号，5 个种子的配对 $p=0.0625$。H2/H3 在该子集没有经 BH 校正显著的支持对比。
- 仍缺四个强度任务、S1/S2/S3、20 配对种子和至少 RF/CatBoost 的完整 Phase A，GP 和 TabPFN 尚未接入该 CLI 的模型矩阵，PI 和悲观分位数尚未做正式对照。S2 当前还排除初始全局 top 5%，应保留历史切分标签并另做纯协变量切分对照。A6 当前以 `--policies ei_shift_weighted` 启用，未经完整配对评估。
- Phase B 的初始标签 OOD 记分卡、Kendall 排序和置换检验尚未完成；Phase C 的候选生成、物理筛选、预注册及实验不能用回放结果替代。两者均不属于 A0–A6 策略实现。

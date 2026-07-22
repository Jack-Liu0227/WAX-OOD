# alloy-wax

`alloy-wax` 将 Naumann、Kauffmann 与 Montavon 提出的 WaX（Wasserstein distances made explainable）方法封装为面向合金数据分析的 Python 库。它比较两个经验分布，并把 Wasserstein 距离归因到任意指定的数值特征、源/目标样本及样本对。U-WaX 进一步把距离分解到用户定义或自动学习的正交子空间。

库不假设特征一定是合金成分、工艺参数、组织或性能；调用者只需指定数值特征列。

## 安装

```powershell
python -m pip install -e ".[dev]"
```

运行测试：

```powershell
python -m pytest -q
```

## 双数据表分析

```python
import pandas as pd

from wax import OTConfig, PreprocessConfig, WaxPipeline

experimental = pd.DataFrame(
    {
        "Ni": [8.0, 10.0, 12.0],
        "Cr": [17.0, 18.0, 19.0],
        "solution_temp": [1050.0, 1080.0, 1100.0],
        "yield_strength": [780.0, 810.0, 835.0],
    },
    index=["exp-1", "exp-2", "exp-3"],
)

generated = pd.DataFrame(
    {
        "Ni": [11.0, 13.0, 15.0],
        "Cr": [16.0, 17.0, 18.0],
        "solution_temp": [1090.0, 1120.0, 1140.0],
        "yield_strength": [825.0, 850.0, 880.0],
    },
    index=["gen-1", "gen-2", "gen-3"],
)

features = ["Ni", "Cr", "solution_temp", "yield_strength"]

pipeline = WaxPipeline(
    preprocess=PreprocessConfig(scaler="standard", missing="raise"),
    ot=OTConfig(solver="exact", p=2, q=2),
)

result = pipeline.analyze(experimental, generated, feature_cols=features)

print(result.distance)
print(result.to_frame("features"))
print(result.to_frame("source"))

figure, axes = result.plot_feature_relevance()
figure.savefig("feature_relevance.png", dpi=200)
```

默认 scaler 在源数据和目标数据的合并样本上拟合，避免分别缩放破坏两组数据的相对位置。`direction` 表同时提供原始量纲和缩放空间中的均值差；它是方向诊断，不会被混入论文定义的非负 WaX relevance。

## 单表分组分析

```python
alloys = pd.concat(
    [
        experimental.assign(dataset="experimental"),
        generated.assign(dataset="generated"),
    ]
)

result = pipeline.analyze_groups(
    alloys,
    group_col="dataset",
    source_group="experimental",
    target_group="generated",
    feature_cols=features,
)
```

`source_weights`、`target_weights` 或 `weight_col` 可用于实验置信度、样本频率或代表性不同的场景。权重必须有限、非负，并会被归一化为总质量 1。

## Sinkhorn 与外部 coupling

精确 OT 是默认设置。Sinkhorn 的正则强度会影响结论，因此必须显式指定：

```python
sinkhorn_pipeline = WaxPipeline(
    ot=OTConfig(solver="sinkhorn", p=2, q=2, reg=0.1),
)
```

也可以给 `analyze(..., coupling=gamma)` 传入外部 coupling。若未指定样本权重，库会从 coupling 的行列边际推导权重；若已指定，则严格验证边际一致性。

## U-WaX

U-WaX 仅适用于 `p=q=2`。

按互不重叠的特征组解释：

```python
grouped = result.uwax(
    {
        "composition": ["Ni", "Cr"],
        "process": ["solution_temp"],
        "property": ["yield_strength"],
    }
)
print(grouped.subspace_relevance)
```

自动发现混合特征方向：

```python
learned = result.learn_subspaces(
    n_subspaces=2,
    subspace_dim=1,
    r=3,
)

print(learned.subspace_relevance)
print(learned.components["S1"])
figure, axes = learned.plot_projection("S1")
```

当 `r=2` 且只学习一个子空间时，库使用论文补充材料中的闭式特征分解；其他情况使用 Adam 更新和 QR 正交投影，并返回重启目标值与收敛历史。

## 缺失值与缩放

- `scaler`: `none`、`standard`、`robust`、`minmax`、`custom`。
- `missing`: `raise`、`drop`、`median`、`custom`。
- 默认对缺失值报错，避免静默修改科学数据。
- 类别特征必须由调用者预先数值化。
- 常量列会保留并发出警告，其缩放后贡献为零。

## 内存与数值行为

coupling、cost 和样本对 relevance 默认以完整 `float64` 稠密矩阵保存。流水线会在计算 OT 前估算峰值内存，默认预算为 1 GiB；超限时直接报错，不会静默采样、截断或切换算法。Exact OT 始终在 CPU 求解，Sinkhorn、WaX 反向传播和 U-WaX 可使用 CUDA。

## 方法来源

本项目是依据论文公式独立实现的 clean-room 软件，不复制论文中未提供独立软件许可证的参考代码。

- Philip Naumann, Jacob Kauffmann, Grégoire Montavon. “Wasserstein Distances Made Explainable: Insights Into Dataset Shifts and Transport Phenomena.” IEEE TPAMI, 2026. DOI: [10.1109/TPAMI.2026.3656947](https://doi.org/10.1109/TPAMI.2026.3656947)
- arXiv: [2505.06123](https://arxiv.org/abs/2505.06123)

## 许可证

MIT License。参见 `LICENSE`。


# Regression model adapters

`tabpfn.py` supports both `tabpfn_numeric` and `tabpfn_text` through `create_model`.
Numeric accepts numeric composition and processing features. Text accepts numeric
composition and explicit processing text columns; the campaign input builder excludes
numeric processing columns from that mode. Both use half the central 68% interval as
uncertainty. Enable the remote backend explicitly and provide credentials through
environment variables. See [the current workflow](../../docs/development/design_campaign.md).

RF retains population tree spread by default for historical compatibility. The design
protocol explicitly sets `tree_std_ddof: 1`.

The adapter has offline tests for both modes. Real remote inference requires the
optional client and credentials; passing the offline tests does not establish model
performance or absence of overlap in pretraining data.

## Existing adapter notes

﻿# 模型模块

`src/model/` 提供可单独训练、预测和保存的回归模型。数据集身份、特征列、目标列、训练/候选划分由调用方传入；此模块不推断合金种类，也不执行 OOD 划分。

## 本次实现与来源

| 旧项目内容 | 新位置 | 可用范围 |
|---|---|---|
| `BERT_ML/src/models/trainers/ml_trainer.py` 的数值回归器 | `numeric.py` | RF、ExtraTrees、GradientBoosting、Ridge、MLP；可选 XGBoost、LightGBM、CatBoost |
| `BERT_ML/src/pipelines` 的训练编排职责 | `pipeline.py` | 配置创建与训练接口；调用方显式提供当前可用样本，不自动分割数据、不运行 Optuna |
| `BERT_ML/src/TabPFN/model_factory.py` 的 API 2.5 工厂 | `tabpfn.py` | 可选 API 适配器，显式启用、显式环境变量认证；本次没有进行真实 API 训练 |
| `BERT_ML/src/LLMProp/model.py` 的 T5 回归网络 | `llmprop.py` | 保留 CLS/掩码均值池化和回归头；仅迁入网络结构，完整文本训练器尚未注册到统一工厂 |

没有引入旧项目的 `sys.path` 修改、硬编码数据路径、特征缓存或已有数据划分。BERT 元素/工艺嵌入、多模态特征组合、LLMProp 文本预处理需要各自明确的特征规范；本次数值模拟未使用这些流程。

## 接口

```python
from model import fit_model, load_model

specification = {
    "name": "rf",
    "parameters": {"n_estimators": 100, "min_samples_leaf": 4},
}
model = fit_model(
    specification, X_labelled, y_labelled,
    sample_ids=labelled_ids, seed=42,
)
prediction = model.predict_distribution(X_candidates)
mu = prediction.mean
sigma = prediction.require_std()
model.save("output/example_model/model.joblib")
restored = load_model("output/example_model/model.joblib")
```

`X_labelled` 和 `X_candidates` 必须是列顺序一致、值有限的 DataFrame。`y_labelled` 为与其逐行对应的一维数组；若使用 Series，其索引必须与特征索引一致。样本 ID 必须唯一。

`fit` 只接收训练样本。数值模型的 StandardScaler 仅拟合这些样本；每次 `fit` 都创建并训练新估计器。模型种子通过 `seed` 显式设置；适配器固定单 worker。

`save` 写入 `.joblib` 权重和 `.json` 侧记，包括特征顺序、训练 ID、输入/目标散列、模型参数、随机种子和基础依赖版本。`load_model` 校验文件散列与格式版本。任务名称与目标定义保留在活动的 `manifest.json` 和 `effective_config.json` 中，检查点索引见 `model_index.json`。

## 不确定性含义

- RF / ExtraTrees：各棵树预测的总体标准差，`ddof=0`。这是模型分散度，不自动等同于经过校准的预测标准差。
- XGBoost / LightGBM / CatBoost / GradientBoosting / Ridge / MLP：返回点预测，`std=None`。调用 `require_std()` 会明确报错；不会将其伪装成零不确定性。
- TabPFN API：预测均值与中央 68% 区间半宽 `(q84-q16)/2`。用于 EI 时的正态近似仍是额外假设。
- LLMProp：本次迁入的网络头没有不确定性接口，也不能直接用于当前 UCB/EI 活动。

数值模型使用基础环境。可选依赖组为 `models-boosting` 和 `models-tabpfn`。TabPFN 工厂名为 `tabpfn_api_2_5`，参数必须显式为 `{"allow_remote": true}`；密钥通过 `TABPFN_API_KEY` 或 `PRIORLABS_API_KEY` 提供，不写入配置。本次只测试了接口约束与区间换算，没有安装客户端、调用 API 或取得其性能结果。

## 验证

`python -m pytest -q tests/model tests/design_campaign` 包含无关的陶瓷特征/目标，用于确认模型层与活动引擎不依赖 Ti 数据列。测试覆盖保存重载、特征顺序、样本/目标对齐、训练集缩放、真实数值后端、T5 掩码池化、TabPFN 接口约束，以及隐藏标签对第一轮选择的不可见性。


## Few-Shot 回归模型

子包 src/model/few_shot/ 提供基于 LLM 上下文学习（Few-Shot In-Context Learning）的回归模型。其核心特性包括：
- **多相似度检索**：支持数值距离（欧氏、余弦、曼哈顿）、词法稀疏（TF-IDF）、PCA 降维欧氏空间、稠密向量语义以及混合加权相似度。
- **结构化强输出约束**：全面去除特定材料机理分析要求，仅保留纯 JSON Schema 强约束契约，输出合法的预测键值对。
- **领域与数据无关性**：通过 DataRoleSchema 显式解耦特征角色，无任何合金特定硬编码。
- **接口兼容**：完全符合 RegressionModel 抽象规范，支持 it、predict_distribution、save 和 load_model，并支持离线无网络 Mock 测试。

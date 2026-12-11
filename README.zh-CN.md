# WaX / U-WaX 中文说明

[English README](README.md)

WaX 是一个用于解释数据集分布变化�?Wasserstein 分析工具包。它接收�?个样本集合，计算最优传输距离，并将距离分解�?group、feature、sample
�?transport pair 层级。仓库同时包含回归、基于检索样本的 density
confidence、training-size OOD、数据处理和论文图复现工作流�?
## 仓库结构

| 路径 | 作用 |
| --- | --- |
| `src/wax/` | WaX/U-WaX 传输、归因和分解接口 |
| `src/regression.py` | 回归、cluster bootstrap、block/Shapley 分解 |
| `src/density_confidence.py` | 基于检索参考样本拟合的 density confidence |
| `src/training_size_ood/` | 确定性的训练规模 OOD 划分和结果汇�?|
| `scripts/data_processing/` | 数据读取、划分、表示、预测和汇�?|
| `scripts/analysis/` | 数据集相关分析和论文源表适配�?|
| `scripts/plotting/` | YAML 驱动�?PNG 绘图脚本 |
| `scripts/reproduce/` | 发布输入校验和论文复�?|
| `configs/` | 数据、WaX、论文和图片配置 |
| `Model_Results/summary/` | 当前使用的结果汇�?|
| `Model_Results/v1/` | 不可覆盖的发布输入和参考表 |
| retired asset area | 退役实现和历史研究资产 |

活动库不会加载退役代码。退役的 Wz/Z-space 内容保存�?retired Wz/Z-space area，用于审计和恢复�?
## 安装

请在仓库根目录执行：

```powershell
python -m pip install -e ".[dev]"

If this checkout is managed by `uv` (recommended), the pinned environment is
`uv.lock` + `.python-version` (Python 3.11; PyTorch resolves to the CUDA 13.0
build `torch==2.13.0+cu130` on Windows). Sync it and run through it instead:

```powershell
uv sync --extra dev --extra reproduction --extra hea-tools --extra ood-tools --extra models-tabpfn
uv run python -m pytest -q
```

Details: docs/usage/installation.md.
```

如果需�?OFM 或文本表示，安装材料表示依赖�?
```powershell
python -m pip install -e ".[dev,materials-representations]"
```

项目支持 Python 3.10 及以上版本。本工作区验证过�?LLM 环境是：

```text
C:\Users\HK\miniconda3\envs\llm\python.exe
```

该环境包�?`matminer`、`pymatgen`、`sentence-transformers` �?`transformers`�?
## 最�?WaX 示例

核心接口接收两个 DataFrame。请保留 source �?target 的样本身份，并显�?指定数值特征列�?
```python
import pandas as pd

from wax import OTConfig, PreprocessConfig, WaxPipeline

source = pd.DataFrame(
    {"geometry": [0.0, 1.0, 2.0], "process_rate": [1.0, 1.5, 2.0]},
    index=["source-0", "source-1", "source-2"],
)
target = pd.DataFrame(
    {"geometry": [1.0, 2.0, 3.0], "process_rate": [1.5, 2.0, 2.5]},
    index=["target-0", "target-1", "target-2"],
)

pipeline = WaxPipeline(
    preprocess=PreprocessConfig(scaler="standard", missing="raise", fit_scope="joint"),
    ot=OTConfig(solver="exact", p=1.0, q=2.0),
)
result = pipeline.analyze(source, target, feature_cols=["geometry", "process_rate"])
print(result.distance)
```

生成所有分解层级：

```python
tables = result.decompose(
    feature_groups={"geometry": ["geometry"], "process": ["process_rate"]}
)
print(tables.set_level)
print(tables.group_level)
print(tables.feature_level)
print(tables.sample_level)
print(tables.checks)
```

如果已经有命名的 source/target 子集对，使用
`pipeline.analyze_group_pairs(...)`。使�?`merge_group_results(...)` 生成
合并后的 group/set 表。完整示例见
[`docs/usage/library.md`](docs/usage/library.md)�?
## 核心模块

`src/wax/` 提供 `WaxPipeline`、`WaxResult`、`DecompositionTables`�?`UWaXResult`，以及预处理、传输、归因和子空间学习配置�?
其他可复用模块包括：

- `regression.py`：`design`、`fit`、`standardize`、`cluster_bootstrap`、`shapley`�?- `density_confidence.py`：只使用检索样本拟合的 `DensityConfidenceEstimator`�?- `training_size_ood/`：保留训练比例、样本身份、工件验证和退化比例定义，来源�?BERT_ML�?
## 当前数据配置

`configs/datasets.yaml` 当前包含 Ti、Al、Al2、HEA、Steel，以及三�?Matbench
输入�?
- `datasets/matbench_convert/matbench_steels.csv`�?- `datasets/matbench_convert/matbench_log_gvrh.csv`�?- `datasets/matbench_convert/matbench_log_kvrh.csv`�?
Matbench 配置只保留当前工作流使用的文件。除非数据确实属于目标分析，
不要向目录注册新的输入或 target�?
## 数据处理和分析命�?
先查看命令帮助：

```powershell
python -B -m scripts.data_processing.prepare --help
python -B -m scripts.data_processing.prepare splits --help
python -B -m scripts.analysis.run --help
python -B -m scripts.reproduce.paper --help
```

生成确定性的划分工件�?
```powershell
python -B -m scripts.data_processing.prepare splits `
  --dataset MatbenchLogGvrh `
  --target "log10(G_VRH)" `
  --strategy random_cv_baseline
```

新的结果请使用独立的 `--output-root`。活动工作流不能覆盖原始数据、模型�?`Model_Results/v1/` �?manuscript 输入�?
显式运行 WaX 分析时，先创�?YAML 规格�?
```yaml
task_id: toy-shift
dataset: toy-dataset
target: response
train: train.csv
test: test.csv
features:
  geometry: composition
  process_rate: process
```

然后执行�?
```powershell
python -B -m scripts.analysis.run `
  --spec path/to/spec.yaml `
  --settings configs/wax.yaml `
  --output Model_Results/analysis/toy-shift
```

## 论文图复�?
先校验不可变的发布输入：

```powershell
python -B -m scripts.reproduce.data --root Model_Results --verify
```

复现全部图片或指定子集：

```powershell
python -B -m scripts.reproduce.paper --config configs/paper.yaml
python -B -m scripts.reproduce.paper --figures Figure_2 Figure_3
```

正式图片只输�?600 dpi PNG，不输出 PDF、SVG、TIFF �?EPS�?
## 结果和归�?
```text
Model_Results/
├─ summary/       # CSV 结果汇�?├─ v1/            # 不可覆盖的发布输�?└─ releases/      # 本地 ZIP 输入，不�?Git 追踪
```

历史的数据准备、验证和坐标工件位于 retired model-results area。退役的
Wz/Z-space 代码、模型、缓存和测试位于 retired Wz/Z-space area，其中包含校验和清单�?
## 验证仓库

```powershell
python -m pytest -q
python -m ruff check src scripts tests
```

当前 LLM 环境报告 204 个测试通过。需要缺失历史验证工件的测试会跳过；
�?LLM 环境中，matminer 表示测试可以正常运行�?
## 更多文档

- [English library usage](docs/usage/library.md)
- [工作流命令](docs/development/workflows.md)
- [仓库结构](docs/development/repository_layout.md)
- [脚本说明](scripts/README.md)
- [配置说明](configs/README.md)

## 许可�?
项目使用 MIT License，详�?`LICENSE`�?
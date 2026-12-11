# WaX / U-WaX

[中文说明](README.zh-CN.md)

WaX is a Python toolkit for explainable Wasserstein analysis of dataset shifts.
It compares two sample sets, computes an optimal transport distance, and
decomposes that distance into groups, features, samples, and transport pairs.
The repository also contains regression, density-confidence, training-size OOD,
data-processing, and publication-reproduction workflows.

## Repository map

| Path | Purpose |
| --- | --- |
| `src/wax/` | Reusable WaX and U-WaX transport, attribution, and decomposition APIs |
| `src/regression.py` | Regression, cluster bootstrap, and block/Shapley decomposition |
| `src/density_confidence.py` | Density confidence fitted from retrieved reference samples |
| `src/training_size_ood/` | Deterministic training-size OOD split and aggregation primitives |
| `scripts/data_processing/` | Dataset loading, split generation, representations, predictions, and summaries |
| `scripts/analysis/` | Dataset-specific analysis and paper source-table adapters |
| `scripts/plotting/` | YAML-driven PNG renderers |
| `scripts/reproduce/` | Release verification and publication reproduction |
| `configs/` | Active dataset, WaX, paper, and figure configuration |
| `Model_Results/summary/` | Active compact result summaries |
| `Model_Results/v1/` | Immutable released inputs and reference tables |
| Retired asset area | Retired implementations and historical research assets |

The active library does not load retired code. Retired Wz/Z-space material is
kept in the retired asset area for audit and recovery.

## Install

Run the commands from the repository root. The development environment is
managed by `uv`: [`.python-version`](.python-version) pins Python 3.11, the
tracked [`uv.lock`](uv.lock) pins every resolved version, and PyTorch resolves
to the CUDA 13.0 build on Windows (see
[installation](docs/usage/installation.md)).

```powershell
uv sync --extra dev --extra reproduction --extra hea-tools --extra ood-tools --extra models-tabpfn
uv run python -m pytest -q
```

`pip` remains supported for downstream consumers:

```powershell
python -m pip install -e ".[dev]"
```

Install material-representation dependencies when you need OFM or text-based
representations:

```powershell
python -m pip install -e ".[dev,materials-representations]"
```

The project supports Python 3.10 and newer. The verified LLM environment in
this workspace is `C:\Users\HK\miniconda3\envs\llm\python.exe`. It provides
`matminer`, `pymatgen`, `sentence-transformers`, and `transformers`.

## Start with the library

The public interface receives two data frames. Keep the source and target rows
separate, then name the numeric feature columns explicitly.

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

Create all decomposition levels from the result:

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

Use `pipeline.analyze_group_pairs(...)` for named source and target subset
pairs. Use `merge_group_results(...)` to create a merged group/set table.
See [`docs/usage/library.md`](docs/usage/library.md) for the full API guide.

## Core modules

`src/wax/` provides `WaxPipeline`, `WaxResult`, `DecompositionTables`,
`UWaXResult`, and configuration objects for preprocessing, transport,
attribution, and subspace learning.

The top-level modules provide independent calculations:

- `regression.py` exposes `design`, `fit`, `standardize`, `cluster_bootstrap`, and `shapley`;
- `density_confidence.py` exposes `DensityConfidenceEstimator`, which fits only on retrieved samples;
- `training_size_ood/` preserves deterministic training-fraction schedules, sample identities, artifacts, and degradation ratios migrated from BERT_ML.

## Active datasets

`configs/datasets.yaml` contains Ti, Al, Al2, HEA, and Steel tasks, plus the
three active Matbench inputs:

- `datasets/matbench_convert/matbench_steels.csv`;
- `datasets/matbench_convert/matbench_log_gvrh.csv`;
- `datasets/matbench_convert/matbench_log_kvrh.csv`.

The Matbench catalog intentionally contains only the files used by the current
workflow. Do not add an input or target unless it belongs to the analysis.

## Run workflows

Inspect commands before starting a long job:

```powershell
python -B -m scripts.data_processing.prepare --help
python -B -m scripts.data_processing.prepare splits --help
python -B -m scripts.analysis.run --help
python -B -m scripts.reproduce.paper --help
```

Generate deterministic split bundles:

```powershell
python -B -m scripts.data_processing.prepare splits `
  --dataset MatbenchLogGvrh `
  --target "log10(G_VRH)" `
  --strategy random_cv_baseline
```

Use a separate `--output-root` for new artifacts. Active workflows must not
overwrite datasets, models, `Model_Results/v1/`, or manuscript inputs.

Run an explicit WaX analysis with a YAML specification:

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

```powershell
python -B -m scripts.analysis.run `
  --spec path/to/spec.yaml `
  --settings configs/wax.yaml `
  --output Model_Results/analysis/toy-shift
```

## Reproduce publication figures

Verify the immutable release input before reading it:

```powershell
python -B -m scripts.reproduce.data --root Model_Results --verify
```

Render all registered figures or select a subset:

```powershell
python -B -m scripts.reproduce.paper --config configs/paper.yaml
python -B -m scripts.reproduce.paper --figures Figure_2 Figure_3
```

Publication renderers write 600 dpi PNG files. They do not write PDF, SVG,
TIFF, or EPS figure exports.

## Results and retired assets

```text
Model_Results/
├─ summary/       # compact CSV summaries
├─ v1/            # immutable release inputs
└─ releases/      # local ZIP inputs, ignored by Git
```

Historical preparation, validation, and coordinate outputs are kept in the
retired model-results area. Retired Wz/Z-space code, models, caches, and tests
are kept in the retired Wz/Z-space area, which includes a checksum manifest.

## Verify the checkout

```powershell
python -m pytest -q
python -m ruff check src scripts tests
```

The LLM environment currently reports 204 passed tests. Tests that require
unavailable historical validation fixtures remain skipped. The matminer
representation tests pass in the LLM environment.

## Documentation

Start with the [usage documentation index](docs/usage/README.md) for feature-by-feature
open-source user guides, or browse the full [documentation index](docs/README.md).
Development, usage, theory and reference documents have separate categories.
`docs/reported/` contains manually maintained summaries with stable subject-based filenames;
workflow-generated reports remain in their scientific output directories.

- [Installation and environment setup](docs/usage/installation.md)
- [WaX and U-WaX analysis](docs/usage/wax_analysis.md)
- [Regression models and attribution](docs/usage/regression_models.md)
- [OOD splits, representations, and curation](docs/usage/ood_splits_and_representations.md)
- [Density confidence and OOD severity](docs/usage/confidence_and_severity.md)
- [Acquisition strategies and design campaigns](docs/usage/acquisition_strategies_and_campaigns.md),
  including grid/continuous/bidirectional Set-Ry comparisons, resumable updates and provenance checks
- [Attribution-guided reverse design](docs/usage/reverse_design.md)
- [Paper reproduction and plotting](docs/usage/paper_reproduction_and_plotting.md)
- [Workflow commands](docs/development/workflows.md)
- [Repository layout](docs/development/repository_layout.md)
- [Scripts reference](scripts/README.md)
- [Configuration reference](configs/README.md)

## License

This project is distributed under the MIT License. See `LICENSE`.

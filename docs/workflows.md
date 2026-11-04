# Workflow commands

Run workflow commands from the repository root. Use `--help` before starting a
long job. Workflows write to explicit output namespaces and keep source datasets
and immutable release inputs read-only.

## Check the environment

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m ruff check src scripts tests
```

Use the LLM environment for material representations:

```powershell
$llm = "C:\Users\HK\miniconda3\envs\llm\python.exe"
& $llm -m pytest -q tests/data_processing/test_representations.py
```

The verified LLM environment contains `matminer`, `pymatgen`,
`sentence-transformers`, and `transformers`.

## Prepare OOD splits

```powershell
python -B -m scripts.data_processing.prepare --help
python -B -m scripts.data_processing.prepare splits --help
```

Generate one strategy for one catalog entry:

```powershell
python -B -m scripts.data_processing.prepare splits `
  --dataset MatbenchLogGvrh `
  --target "log10(G_VRH)" `
  --strategy random_cv_baseline `
  --output-root Model_Results/analysis/ood_splits
```

Use `--mode pure`, `--mode hybrid`, or `--mode all` to select strategy groups.
Use `--representation` to select a configured representation. Use
`--embedding-model` to override a text model for one generation run.

The command reads `configs/datasets.yaml` and writes split bundles below the
requested output root. It does not write to source datasets, models,
`Model_Results/v1/`, or manuscript inputs.

## Build representation caches

Keep representation caches outside the immutable release tree:

```powershell
python -B -m scripts.data_processing.prepare representations `
  --input datasets/matbench_convert/matbench_log_gvrh.csv `
  --backend composition `
  --output-root Model_Results/analysis/representation_cache
```

The materials-representation extra or the LLM environment is required for OFM,
structure, and text backends.

## Summarize model results

```powershell
python -B -m scripts.data_processing.prepare model-results `
  --inputs Model_Results/v1 `
  --output-root Model_Results/summary
```

This command reads model-result tables. It does not retrain models or modify
`Model_Results/v1/`.

## Run an explicit WaX analysis

Create a directory containing a YAML specification and its train/test files.
The specification names the target and maps feature names to their roles.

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

Run the analysis:

```powershell
python -B -m scripts.analysis.run `
  --spec path/to/spec.yaml `
  --settings configs/wax.yaml `
  --output Model_Results/analysis/toy-shift
```

The workflow checks required columns, finite numeric values, unique sample IDs,
train/test disjointness, and output isolation. It writes a manifest, sample
contributions, feature contributions, preprocessing metadata, and a cache.

## Compute retrieved-sample confidence

Use `scripts.analysis.confidence.compute_retrieval_confidence` when retrieved
and test samples are already in DataFrames:

```python
from scripts.analysis.confidence import compute_retrieval_confidence

result = compute_retrieval_confidence(
    retrieved,
    test,
    feature_cols=["geometry", "process_rate"],
    sample_id="ID",
)
```

The estimator fits only on `retrieved`. The test frame receives density,
continuous confidence, and confidence tiers.

## Run training-size OOD

The reusable planning code lives in `src/training_size_ood/`. Use the scripts
side for model-specific training and result collection. Keep frozen test
partitions and training subset manifests with the output artifact.

The public package entry points include `TrainingSizeOODConfig`,
`build_fixed_split`, `build_training_subset_plan`, `materialize_training_split`,
`build_degradation_rows`, and `aggregate_experiment`. The migration source and
scope are recorded in `src/training_size_ood/PROVENANCE.md`.

## Verify and reproduce release inputs

Verify an existing local release input:

```powershell
python -B -m scripts.reproduce.data --root Model_Results --verify
```

Package the immutable `v1` input when you are the release maintainer:

```powershell
python -B -m scripts.reproduce.data --root Model_Results --package
```

The resulting ZIP files under `Model_Results/releases/` are local inputs and
are ignored by Git.

## Reproduce figures

Render the complete publication registry:

```powershell
python -B -m scripts.reproduce.paper --config configs/paper.yaml
```

Render a subset into a new output directory:

```powershell
python -B -m scripts.reproduce.paper `
  --config configs/paper.yaml `
  --figures Figure_2 Figure_3 `
  --output output/reproduction
```

The pipeline stages source tables, derives tables marked as `derived`, renders
at 600 dpi, validates PNG metadata, and rejects forbidden figure formats. Do
not point `--output` at datasets, models, `Model_Results/`, `src/`, `scripts/`,
`configs/`, or `manuscript/`.

## Inspect active results

```text
Model_Results/
├─ summary/
├─ v1/
└─ releases/       # local, ignored ZIP inputs
```

Historical planning, processed, and validation data is under
the retired model-results area. The retired Wz/Z-space subsystem is kept in the retired Wz/Z-space area.

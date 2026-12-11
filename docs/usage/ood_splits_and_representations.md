# OOD Splits, Material Representations, and Curation

Use `scripts.data_processing.prepare`, `scripts.data_processing.clean_campaign_datasets`, `scripts.data_processing.prepare_set_benchmarks`, and `src/training_size_ood/` to construct deterministic out-of-distribution (OOD) benchmarks, cache composition/OFM/text representations, prepare cleaned alloy and Matbench campaign datasets, and run training-size OOD sweeps. These workflows write strictly to explicit output roots and never alter `datasets/` raw files, `models/`, or `Model_Results/v1/`.

## Prerequisites and Installation

Install base dependencies plus optional extras as needed (see [Installation](installation.md)):

```powershell
python -m pip install -e ".[dev,ood-tools]"
python -m pip install -e ".[materials-representations]"   # required for OFM and text_embedding backends
```

For OFM, crystal-structure, or text-embedding representations, you can also run commands using the dedicated `llm` environment containing `pymatgen`, `matminer`, `sentence-transformers`, and `transformers`.

## Quickstart

Generate a deterministic `random_cv_baseline` split bundle for an active catalog entry in an isolated directory:

```powershell
python -B -m scripts.data_processing.prepare splits `
  --dataset MatbenchLogGvrh `
  --target "log10(G_VRH)" `
  --strategy random_cv_baseline `
  --output-root Model_Results/analysis/ood_splits
```

Build a composition representation cache from a CSV table:

```powershell
python -B -m scripts.data_processing.prepare representations `
  --input datasets/matbench_convert/matbench_log_gvrh.csv `
  --backend composition `
  --output-root Model_Results/analysis/representation_cache
```

## Concepts and Options

### OOD split strategies (`scripts.data_processing.splits`)

| Strategy key | Category | Partition logic |
| --- | --- | --- |
| `random_cv_baseline` | Pure (CV baseline) | Multi-fold random cross-validation covering every valid row once |
| `target_extrapolation` | Pure | Holds out extreme target tail (`test`) from in-range training rows |
| `loco` | Pure | Leave-one-cluster-out folds in feature/composition space |
| `sparse_x_single`, `sparse_x_cluster` | Pure | Holds out isolated points or clusters in covariate space `X` |
| `sparse_y_single`, `sparse_y_cluster` | Pure | Holds out isolated points or clusters in target space `Y` |
| `hybrid_extrapolation_random_cv`, `hybrid_extrapolation_loco`, `hybrid_extrapolation_sparse_x_single`, `hybrid_extrapolation_sparse_y_single`, `hybrid_extrapolation_sparse_x_cluster`, `hybrid_extrapolation_sparse_y_cluster` | Hybrid | Combines a fixed outer extrapolation test set (`test_extrapolation_high20`) with an inner OOD test set (`test_inner_ood`) |

### Representation backends (`--backend`)

- `composition`: numeric composition descriptors.
- `ofm`: Orbital Field Matrix features (requires `materials-representations` extra and `--structure-column`).
- `text_embedding`: transformer embeddings from `--text-column` using `--text-model` (default `sentence-transformers/all-MiniLM-L6-v2`).

### Training-size OOD (`src/training_size_ood/`)

Provides dataset-agnostic planning and aggregation primitives (`TrainingSizeOODConfig`, `build_fixed_split`, `build_training_subset_plan`, `materialize_training_split`, `build_degradation_rows`, `aggregate_experiment`) that freeze test partitions and sub-sample training sizes deterministically (default fractions in [configs/wax.yaml](../../configs/wax.yaml): `[0.2, 0.4, 0.6, 0.8, 1.0]`).

## API and CLI Reference

### `scripts.data_processing.prepare` subcommands

| Subcommand | Purpose | Key flags |
| --- | --- | --- |
| `splits` | Generate OOD split bundles from `configs/datasets.yaml` | `--config`, `--output-root`, `--mode {pure,hybrid,all,ood}` or `--strategy`, `--dataset`/`--alloy`, `--target`, `--representation`, `--embedding-model`, `--random-state`, `--skip-existing`, `--jobs` (default `10`) |
| `representations` | Cache feature matrices and projections | `--input`, `--backend {composition,ofm,text_embedding}`, `--structure-column`, `--text-column`, `--text-model`, `--seed`, `--output-root` |
| `model-results` | Collect four category CSV summaries from read-only inputs | `--inputs` (default `Model_Results/v1`), `--output-root` (default `Model_Results/summary`) |
| `structures` | Convert structure dictionaries in a CSV into a new CSV | `--input`, `--output`, `--column` (default `structure_as_dict`) |
| `diagnostics` | Plot target distributions for prepared splits (`600 dpi` PNG) | Forwarded to `scripts.plotting.split_diagnostics` |

### `src/training_size_ood/` Python API

```python
from training_size_ood import (
    TrainingSizeOODConfig,
    build_fixed_split,
    build_training_subset_plan,
    materialize_training_split,
    build_degradation_rows,
    aggregate_experiment,
)
```

### Campaign dataset preparation (`clean_campaign_datasets` & `prepare_set_benchmarks`)

```powershell
python -B -m scripts.data_processing.clean_campaign_datasets
python -B -m scripts.data_processing.prepare_set_benchmarks --matbench-all
```

## Inputs, Configuration, and Outputs

- **Dataset catalog**: [configs/datasets.yaml](../../configs/datasets.yaml) registers active alloy families and Matbench datasets (`matbench_steels.csv`, `matbench_log_gvrh.csv`, `matbench_log_kvrh.csv`).
- **Split validation invariants**: `validate_split_result` enforces non-empty train/test sets, exact column preservation, strict ID disjointness, and full row coverage across folds.
- **Prepared campaign outputs**: `clean_campaign_datasets` builds deduplicated alloy tables under `datasets/cleaned/`, and `prepare_set_benchmarks --matbench-all` prepares stratified OFM/composition CSVs under `datasets/prepared/campaign/` plus task configs under `configs/campaign/tasks/`.

## End-to-End Workflows

### Summarize released model results without altering `v1`

```powershell
python -B -m scripts.data_processing.prepare model-results `
  --inputs Model_Results/v1 `
  --output-root Model_Results/summary
```

## Troubleshooting

- **`ValueError: Output overlaps protected input/code`**: `prepare.py` blocks writing into `datasets/`, `models/`, `Model_Results/v1/`, `src/`, `scripts/`, `configs/`, `manuscript/`, `OOD/`, or `archive/`. Choose a dedicated directory such as `Model_Results/analysis/...`.
- **`ValueError: train and test IDs overlap`**: Ensure input tables carry unique `ID` values prior to splitting.
- **Missing `matminer` / `sentence-transformers` during `representations`**: Install `.[materials-representations]` or execute with the `llm` Python environment.
- **Comparing legacy `datasets/cleaned` vs `datasets/curated/alloys`**: Curated tasks use `duplicate_policy: forbid` and different sample identities—never mix legacy KMeans/Top/P80 pools with curated task bundles.

## Related Documentation

- [Usage index](README.md)
- [WaX and U-WaX analysis](wax_analysis.md)
- [Material data curation protocol](../development/material_data_curation.md)
- [Workflow commands](../development/workflows.md)

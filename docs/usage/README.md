# Usage guides

Welcome to the **WaX / U-WaX** user documentation. Each guide below covers one self-contained capability or strategy family—from installation and optimal-transport shift analysis to regression modeling, OOD split generation, uncertainty calibration, active-learning campaigns, reverse design, and publication reproduction.

## Choose a guide by goal

| Goal | Guide | Primary entry points |
| --- | --- | --- |
| Install core dependencies, optional model/representation extras, and verify setup | [Installation](installation.md) | `uv sync --extra dev`, `pip install -e ".[dev]"` |
| Measure dataset shift (`WaX` / `U-WaX`) and decompose distance into groups, features, samples, and pairs | [WaX and U-WaX analysis](wax_analysis.md) | `wax.WaxPipeline`, `python -B -m scripts.analysis.run` |
| Fit regression models, run cluster bootstrap/Shapley decomposition, or configure/benchmark Few-Shot and Ry-weighted ensembles | [Regression models and attribution](regression_models.md) | `regression.fit`, `model.fit_model`, `scripts.analysis.benchmark_ry_ensemble`, `scripts.benchmarks.model_comparison.runner` |
| Generate deterministic OOD splits, build material representations, curate datasets, or run training-size OOD | [OOD splits, representations, and curation](ood_splits_and_representations.md) | `python -B -m scripts.data_processing.prepare`, `training_size_ood` |
| Score retrieved-sample density confidence and compute two-axis OOD severity (`Rx`, `Ry`) | [Density confidence and OOD severity](confidence_and_severity.md) | `density_confidence.DensityConfidenceEstimator`, `scripts.analysis.confidence` |
| Compare acquisition strategies, preserve grid calibration, resume continuous and bidirectional Set-Ry with recorded solver recovery, validate merged results, and update manuscript evidence | [Acquisition strategies and design campaigns](acquisition_strategies_and_campaigns.md) | `campaign`, `scripts.campaign.run`, `scripts.reproduce.continue_campaign`, `scripts.campaign.compare_calibration` |
| Propose exploitation and active-probing candidates and audit wet-lab experimental feedback | [Attribution-guided reverse design](reverse_design.md) | `design.propose_design_batch`, `design.audit_experimental_results` |
| Verify release archives and reproduce 600 dpi publication figures | [Paper reproduction and plotting](paper_reproduction_and_plotting.md) | `python -B -m scripts.reproduce.data`, `python -B -m scripts.reproduce.paper` |

## Optional dependency groups

Install only the extras required by your workflow (defined in [pyproject.toml](../../pyproject.toml)):

| Extra | Needed for |
| --- | --- |
| `dev` | Test suite (`pytest`, `pytest-cov`) and linting (`ruff`) |
| `models-boosting` | `xgboost`, `lightgbm`, and `catboost` regression backends |
| `models-tabpfn` | Remote `tabpfn-client` adapters (`tabpfn_api_2_5`, `tabpfn_numeric`, `tabpfn_text`) |
| `materials-representations` | `pymatgen`, `matminer`, `sentence-transformers`, and `transformers` for OFM and text embeddings |
| `ood-tools` | `pyarrow` and `PyYAML` for OOD split bundle generation |
| `hea-tools` | `pymatgen` for HEA structure utilities |
| `reproduction` | `Pillow`, `python-docx`, and `PyYAML` for publication figure reproduction |
| `explorer` | `duckdb`, `fastapi`, and `uvicorn` |

## Compatibility hubs and runtime templates

- [Library usage hub](library.md) — backward-compatible entry point redirecting to [WaX and U-WaX analysis](wax_analysis.md) and the full guide catalog.
- [Campaign report template](campaign_report_template.md) — **reference template** for historical Chinese campaign report generation (not an end-user tutorial).

## Further reading

- [Set-Rx, Set-Ry, and Full Set-SA-BO explained](../theory/set_sa_bo_explained.docx) —
  an illustrated English Word explanation for readers new to calibration and batch selection.
- [Documentation index](../README.md) — repository-wide index across usage, development, theory, references, and reports.
- [Workflow commands](../development/workflows.md) — maintainer command cheat sheet and internal workspace rules.
- [Configuration reference](../../configs/README.md) — active YAML config files under `configs/`.

# Active configurations

- `datasets.yaml`: active dataset paths, targets, feature roles, representations,
  and split defaults. The active Matbench inputs are log-GVRH, log-KVRH, and
  Matbench steels.
- `wax.yaml`: preprocessing, transport, attribution, confidence, and analysis
  settings.
- `paper.yaml`: publication task registry, source-table contracts, and renderer
  registry.
- `figures/`: YAML presentation settings synchronized from the current
  `manuscript/paper/plot` sources by `figure_id`.
- `benchmarks/model_comparison/`: model-comparison benchmark configurations
  (`benchmark.yaml` / `models.yaml` for cleaned datasets, and
  `matbench_benchmark.yaml` / `matbench_models.yaml` for
  `output/benchmarks/matbench_set_ry_comparison`).

Dataset paths and task identities are supplied here or through explicit CLI
specifications. Core modules under `src/` do not load these files implicitly.

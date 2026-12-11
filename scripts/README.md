# Active workflows

Run modules from the repository root. Start with the [documentation index](../docs/README.md).
Document filenames must describe a stable subject without version labels, timestamps or
markers that conceal revision status. Generated scientific reports remain in their
configured output directories; manually maintained summaries belong in `docs/reported/`.

| Directory | Responsibility | Entry point |
| --- | --- | --- |
| `data_processing` | Dataset loading, OOD splits, representations, predictions, and summaries | `python -B -m scripts.data_processing.prepare --help` |
| `analysis` | Paper 1 WaX workflows, severity tables, regression adapters, standalone Ry benchmark (`benchmark_ry_ensemble`, `report_ry_ensemble`), and paper source tables | `python -B -m scripts.analysis.run --help` |
| `benchmarks` | Multi-model ID/OOD comparison benchmarks (`model_comparison`, including `matbench_set_ry_comparison`) | `python -B -m scripts.benchmarks.model_comparison.runner --help` |
| `plotting` | Paper 1 YAML-driven publication and diagnostic PNG renderers plus `plot_ry_ensemble` comparison plots | called by `reproduce.paper` / `report_ry_ensemble` |
| `campaign` | Paper 2 Set-SA-BO runner, fixed-pool diagnostics, bundle validation, iteration residual-width plots, figures, and manuscript export | `python -B -m scripts.campaign.run --help` |
| `reproduce` | Paper 1 reproduction & Paper 2 campaign continuation/merge/manuscript updater | `python -B -m scripts.reproduce.paper --help` / `python -B -m scripts.reproduce.update_campaign --help` |
| `_shared` | Input contracts, specifications, hashing, and atomic writes | imported by workflows |

Reusable calculations stay in `src/`. Scripts supply dataset paths, task
registries, paper table contracts, and output locations.

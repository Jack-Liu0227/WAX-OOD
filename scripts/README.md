# Active workflows

Run modules from the repository root.

| Directory | Responsibility | Entry point |
| --- | --- | --- |
| `data_processing` | Dataset loading, OOD splits, representations, predictions, and summaries | `python -B -m scripts.data_processing.prepare --help` |
| `analysis` | WaX workflows, severity tables, regression adapters, and paper source tables | `python -B -m scripts.analysis.run --help` |
| `plotting` | YAML-driven publication and diagnostic PNG renderers | called by the workflow |
| `reproduce` | Release-input verification and paper reproduction | `python -B -m scripts.reproduce.paper --help` |
| `_shared` | Input contracts, specifications, hashing, and atomic writes | imported by workflows |

Reusable calculations stay in `src/`. Scripts supply dataset paths, task
registries, paper table contracts, and output locations.

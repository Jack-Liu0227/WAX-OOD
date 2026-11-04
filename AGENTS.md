# Repository Instructions

## Project Scope

- This repository is a Python 3.10+ research codebase for explainable Wasserstein
  (WaX/U-WaX) analysis of alloy and materials dataset shifts, OOD severity mapping,
  and publication-result reproduction.
- Preserve scientific meaning and reproducibility. Do not silently change sample
  identities, train/evaluation boundaries, preprocessing fit scopes, random seeds,
  feature roles, task ordering, or metric definitions.
- Treat source datasets, imported result bundles, trained model artifacts, and
  manuscript/source-paper files as user data. Never delete or overwrite them unless
  the task explicitly requires it.

## Repository Layout

- `src/wax/`: reusable WaX, U-WaX, transport, preprocessing, decomposition, and plot APIs.
- `scripts/data_processing/`: input preparation, OOD strategies, representations,
  coordinates, prediction alignment, and model-result summaries.
- `scripts/analysis/`: scientific calculations and paper adapters.
- `scripts/plotting/`: PNG renderers; `scripts/reproduce/`: release and reproduction CLIs.
- `scripts/_shared/`: validated input specifications, contracts, and atomic I/O.
- `configs/datasets.yaml`, `wax.yaml`, `paper.yaml`, and `figures/`: active settings.
- `tests/`: core, data-processing, analysis, and reproduction tests.
- `Model_Results/v1/`: immutable released inputs; put new prepared inputs and summaries
  elsewhere under `Model_Results/`. Fixed paper outputs go to `output/reproduction/`.
- Retired implementation area: retired code and restore manifests. Active workflows
  must never load or execute retired implementations.
- `datasets/`, `models/`, and result/output directories: research inputs and generated
  artifacts. Avoid broad rewrites or cleanup in these directories.

## Dataset-Agnostic Analysis Modules

- Reusable packages under `src/` must not hard-code alloy families, dataset
  paths, task IDs, target names, feature names, treatment names, or
  dataset-specific thresholds.
- Dataset- and task-specific choices must be supplied through versioned configs,
  manifests, registries, or CLI arguments.
- Core workflows must load feature roles, targets, sample identities, treatment
  encodings, and output namespaces from validated specifications.
- A new reusable analysis package must include a synthetic test using unrelated
  dataset, task, target, and feature names to demonstrate that its behavior is
  not tied to the dataset used for its first production run.

## Environment And Commands

- Run commands from the repository root.
- Install the base development environment with:

  ```powershell
  python -m pip install -e ".[dev]"
  ```

- Install only the optional dependency groups needed by the workflow, such as
  `ood-tools`, `hea-tools`, `materials-representations`, `explorer`, or
  `reproduction`.
- Invoke workflow entry points as modules so package imports remain stable, for
  example:

  ```powershell
  python -B -m scripts.data_processing.prepare --help
  python -B -m scripts.analysis.run --help
  python -B -m scripts.reproduce.paper --config configs/paper.yaml
  ```

## Coding Conventions

- Follow the existing typed, modular Python style and the Ruff configuration in
  `pyproject.toml` (`py310`, 100-character line length).
- Prefer `pathlib.Path`, dataclasses, explicit type hints, deterministic ordering,
  and atomic writes for generated tables, manifests, checkpoints, and metadata.
- Keep public scientific APIs and output schemas backward compatible unless the task
  explicitly calls for a versioned change. When cache or artifact contents change,
  update the corresponding schema/cache version and validate identifying metadata.
- Validate required columns, finite numeric inputs, sample IDs, feature order, and
  train/test role separation at workflow boundaries. Raise informative errors instead
  of silently dropping or coercing scientific data.
- Fit preprocessors only on the scope specified by the workflow. Do not introduce
  target leakage into acquisition policies or OOD evaluation.
- Preserve reproducibility metadata: configs, seeds, environment information, source
  CSV/JSON tables, manifests, and plotting scripts should remain available alongside
  derived outputs.
- Do not add generated caches, temporary files, or large output directories to Git
  unless they are explicitly required deliverables.

## Figure Output Policy

- Export and retain generated figures as PNG only.
- Do not create or keep PDF, SVG, TIFF/TIF, EPS, or other figure exports. If a plotting
  API accepts a format list, restrict it to `("png",)` or the equivalent CLI choice.
- Use 600 dpi for publication and report figures. A lower resolution is allowed only
  for an explicitly requested preview or diagnostic image.
- Give generated figure paths a `.png` suffix explicitly; do not rely on a backend's
  default format.
- Keep the source-data CSV/JSON files, configs, and plotting scripts needed to audit
  and reproduce every PNG.
- This policy applies to generated figures only. Do not delete source papers,
  manuscript PDFs, reference documents, or other input files merely because their
  extension is not PNG.

## Testing And Verification

- Run the narrowest relevant tests while iterating, then run the full suite for shared
  library, workflow, schema, or cross-module changes:

  ```powershell
  python -m pytest -q
  python -m ruff check .
  ```

- Use the existing `golden` and `slow` pytest markers deliberately; report when they
  were skipped because required reference artifacts or compute resources were absent.
- For figure changes, verify that expected PNG files are produced, are non-empty, and
  that the output directory contains no generated PDF, SVG, TIFF/TIF, or EPS files.
- For workflow changes, also validate the relevant CLI with a small/example config
  before launching expensive full experiments.

## Change Discipline

- Keep edits scoped to the requested workflow and follow existing module boundaries.
- Preserve user changes in a dirty worktree and do not revert unrelated files.
- Update tests when changing scientific calculations, cache identity, schemas,
  configuration parsing, artifact naming, or command-line behavior.
- In summaries, state the commands run, tests passed or skipped, and any outputs that
  were not regenerated.

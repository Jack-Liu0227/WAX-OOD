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

## Documentation Management

- Use `.claude/skills/manage-docs/` whenever creating, splitting, updating, naming, moving,
  archiving, or auditing project documentation. Read its `SKILL.md`,
  `references/classification_matrix.md`, and `references/usage_doc_standard.md` before writing
  or reorganizing documents.
- Keep the master index at `docs/README.md` and the open-source user guide index at
  `docs/usage/README.md`. Classify general documents as:
  - `docs/usage/`: open-source external user documentation—**strictly separated by feature or
    strategy family** (one independent module, CLI, or strategy family per file; never combine
    unrelated features into one guide, and never leave end-user usage docs solely inside
    `docs/development/` or `src/*/README.md`);
  - `docs/development/`: contributor architecture, implementation plans, internal scientific
    protocols, workflows, and data-curation procedures;
  - `docs/theory/`: mathematical foundations, scientific methods, and conceptual explanations;
  - `docs/other/`: terminology and reference translations;
  - `docs/reported/`: manually maintained summary reports.
- Every feature guide under `docs/usage/` (excluding `docs/usage/README.md`, compatibility hubs,
  and explicitly marked runtime templates such as `docs/usage/campaign_report_template.md`) must
  meet the open-source documentation standard in
  `.claude/skills/manage-docs/references/usage_doc_standard.md`: scope summary, prerequisites and
  optional extras, minimal runnable Quickstart, concepts/strategy comparison, verified API/CLI
  reference, inputs/configuration/outputs schema, end-to-end workflows, troubleshooting, and
  cross-links. Verify every cited module path, symbol, CLI flag, and config key against the
  actual codebase.
- Code-documentation synchronization: when adding or modifying a user-facing `src/` package,
  `scripts/` CLI entry point, strategy family, model backend, or public configuration schema,
  create or update the corresponding `docs/usage/<feature>.md` and update `docs/usage/README.md`
  and `docs/README.md` in the same change.
- Use stable, descriptive document filenames. Do not include version prefixes, revision
  numbers, draft/final/latest/updated-style labels, or timestamps used to distinguish
  revisions or reporting periods. Do not evade this rule by inserting markers into filenames;
  stable scientific and task identities such as `original8` and `nine_strategies` remain
  semantic names, not document versions. Git retains revision history; record document
  status, evidence dates and supersession in the body or index.
- Update a report of the same topic in place; never create dated or versioned copies.
  Keep generated reports and their tables, figures, and provenance in their scientific
  result directories, such as `output/` and `Model_Results/`; do not move them into
  `docs/reported/` or `docs/usage/`.
- Move only documents explicitly marked obsolete or superseded, or verified duplicates,
  to `docs/archive/`. Preserve their contents and keep this directory out of Git. Never
  infer archival status from age or untracked status alone. Archived documents are local
  history, not active navigation.
- Keep root `README.md`, `README.zh-CN.md`, and `AGENTS.md` at the root. Keep module-local
  guides, methods, and provenance beside their owning code unless their relocation is
  explicitly required; link them from the documentation index as appropriate. Keep a
  Skill's own `SKILL.md` and resources inside that Skill.
- When moving or splitting documentation, update relative Markdown links and anchors, active
  runtime and provenance path dependencies, navigation, and affected tests together. Do not
  rewrite historical result archives or restore user-deleted files just to repair old links.
- Preserve existing edits, encoding, scientific claims, and historical report evidence.
  Documentation cleanup excludes datasets, models, result/output trees, manuscript/source
  papers, and retired implementations; their artifact names are not document names.
- Validate all documentation changes before finishing by running:

  ```powershell
  python -B .claude/skills/manage-docs/scripts/validate_docs.py --repo-root .
  ```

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
- The development environment is managed by `uv` (`>=0.10`). `.python-version` pins
  the interpreter (`3.11`); the tracked `uv.lock` pins every resolved version.
  PyTorch resolves from the CUDA 13.0 index on Windows and from the default index
  elsewhere, and `[tool.uv] constraint-dependencies` keeps both builds on
  `torch==2.13.0` so CPU and GPU runs stay comparable.
- Create or refresh the development environment. This extra set is the minimum
  needed to collect and run the whole test suite:

  ```powershell
  uv sync --extra dev --extra reproduction --extra hea-tools --extra ood-tools --extra models-tabpfn
  ```

- Add further workflow extras on demand, such as `models-boosting`,
  `materials-representations`, or `explorer`:

  ```powershell
  uv sync --extra dev --extra materials-representations
  ```

- Run every command through the locked environment instead of activating it:

  ```powershell
  uv run python -B -m scripts.data_processing.prepare --help
  uv run python -B -m scripts.analysis.run --help
  uv run python -B -m scripts.reproduce.paper --config configs/paper.yaml
  ```

- After changing dependencies or extras in `pyproject.toml`, run `uv lock` and
  commit `uv.lock` in the same change. Do not run `uv lock --upgrade` for
  unrelated work; upstream version jumps change scientific results.
- `pip` stays supported for downstream users (`python -m pip install -e ".[dev]"`),
  but never `pip install` into the `uv`-managed `.venv`: the environment would
  drift from `uv.lock`.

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
- Update the corresponding `docs/usage/<feature>.md`, `docs/usage/README.md`, and
  `docs/README.md` when adding or changing user-facing APIs, CLI flags, configuration
  schemas, model backends, or acquisition/OOD strategies.
- In summaries, state the commands run, tests passed or skipped, documentation
  validation status, and any outputs that were not regenerated.

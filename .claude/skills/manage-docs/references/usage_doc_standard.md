# Open-source usage documentation standard

Every file under `docs/usage/` (except the index `docs/usage/README.md`, the compatibility hub
`docs/usage/library.md`, and explicitly marked runtime templates such as
`docs/usage/campaign_report_template.md`) is an **external user guide** for one self-contained
feature or strategy family.

Write every feature guide so a new open-source user who did not write the codebase can install
the required dependencies, understand when to use the feature, run a working minimal example,
inspect inputs and outputs, and diagnose common errors without reading internal implementation
details.

## 1. Functional separation and granularity

Follow a strict **one-feature / one-strategy-family per file** rule:

- **Create a dedicated `docs/usage/<feature>.md`** when introducing:
  - a new importable package or top-level module under `src/` with a distinct user workflow;
  - a new CLI entry point under `scripts/` for end users;
  - a new family of strategies, models, or analysis methods that requires its own prerequisites,
    configuration schema, or input/output contract.
- **Update an existing `docs/usage/<feature>.md` in place** when adding parameters, options,
  model backends, or strategy variants that share the same entry point, prerequisites, and
  input/output contract.
- **Never** combine unrelated workflows (such as WaX transport analysis, regression fitting,
  OOD split generation, and active-learning campaigns) into one monolithic manual.
- **Never** leave end-user instructions solely inside `docs/development/` or `src/*/README.md`.
  Keep architectural internals and research protocols in `docs/development/`, and link them from
  the corresponding `docs/usage/<feature>.md`.

## 2. Required sections for every feature guide

Use clear, consistent English section headings so both users and automated validators can scan
every guide reliably. Every feature guide in `docs/usage/` MUST include these sections:

1. **Title (`# <Feature Name>`) and scope paragraph**:
   State in 2-4 sentences what the feature does, when to use it, and explicit non-goals or
   scientific boundaries (for example, attribution is not causality; do not fit preprocessors on
   evaluation data).
2. **`## Prerequisites and Installation`**:
   - Minimum Python version (`>=3.10`).
   - Exact `pip install -e ".[...]"` command referencing real extras from `pyproject.toml`.
   - Required environment variables (for example API keys) without hardcoding secret values.
3. **`## Quickstart`**:
   - A self-contained minimal example (Python snippet or CLI invocation) runnable from the
     repository root using synthetic data or existing sample inputs.
   - Must execute or illustrate a complete input-to-output cycle in roughly 10-25 lines.
4. **`## Concepts and Options`** (or `## Strategy and Method Comparison` when comparing methods):
   - Explain key modes, strategies, or model families in a structured Markdown table: key name,
     algorithmic rule / behavior, required inputs, uncertainty/output semantics, and trade-offs.
5. **`## API and CLI Reference`**:
   - Exact import paths, class/function signatures, or CLI flags verified against current code.
   - Parameter tables listing option name, type/choices, default, and validation constraints.
6. **`## Inputs, Configuration, and Outputs`**:
   - Required columns, sample ID uniqueness rules, finite-numeric checks, and YAML schema.
   - Output directory tree and column/file descriptions (CSV, JSON, SQLite, 600 dpi PNG).
7. **`## End-to-End Workflows`**:
   - Practical multi-step recipes (for example training/saving/reloading, subset validation before
     full matrix runs, or chaining preparation with analysis).
8. **`## Troubleshooting`**:
   - Concrete failure modes, validation errors raised at workflow boundaries, missing optional
     packages, and how to resolve them.
9. **`## Related Documentation`**:
   - Relative Markdown links to `docs/usage/README.md`, relevant `docs/theory/` foundations,
     `docs/development/` protocols, and owning `src/` or `scripts/` directories.

## 3. Accuracy and reproducibility rules

- **Ground every symbol and path**: Every module name, class/function name, CLI flag, config
  key, and default value written in a guide MUST match the current source files. Never invent
  flags or copy stale parameter names from archived notes.
- **Keep commands copy-pasteable**: Run CLI examples from the repository root using
  `python -B -m <package.module>` and PowerShell-compatible line continuations (or POSIX-clean
  single-line alternatives where helpful).
- **Protect user data and immutable bundles**: Never instruct users to write outputs into
  `datasets/`, `models/`, `Model_Results/v1/`, `src/`, `scripts/`, `configs/`, or `manuscript/`.
  Always direct outputs to explicit isolated paths under `output/` or `Model_Results/analysis/`.
- **Respect figure policy**: Any plotting workflow documented in `docs/usage/` must specify
  PNG-only exports at 600 dpi unless explicitly describing a diagnostic preview.
- **Avoid version labels in filenames**: Follow the repository rule—use stable subject names
  such as `regression_models.md` rather than `regression_v2.md` or `guide_2026.md`.

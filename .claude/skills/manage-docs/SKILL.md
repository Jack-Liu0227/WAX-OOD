---
name: manage-docs
description: Organize, author, split, rename, link, archive, and audit WAX documentation—especially open-source feature-separated usage manuals in docs/usage/, development guides, theory documents, and maintained reports. Use whenever creating, updating, moving, consolidating, classifying, or validating project documentation, or when code changes add or alter user-facing features, strategies, CLIs, or APIs.
---

# Manage documentation

Follow the repository `AGENTS.md` documentation policy and the detailed standards in
[classification_matrix.md](references/classification_matrix.md) and
[usage_doc_standard.md](references/usage_doc_standard.md). Use this workflow for project
documentation—never for renaming scientific data, configurations, outputs, manuscripts, or
retired assets.

## 1. Classify and split by function

1. Read `AGENTS.md`, `docs/README.md`, and `docs/usage/README.md` before creating or moving any
   document. Inspect `git status` and preserve every existing edit and user-deleted path.
2. Classify every document using [classification_matrix.md](references/classification_matrix.md):
   - `docs/usage/`: open-source external user guides—**strictly one feature or strategy family per
     file** (`installation.md`, `wax_analysis.md`, `regression_models.md`,
     `ood_splits_and_representations.md`, `confidence_and_severity.md`,
     `acquisition_strategies_and_campaigns.md`, `reverse_design.md`,
     `paper_reproduction_and_plotting.md`), indexed by `docs/usage/README.md`;
   - `docs/development/`: contributor architecture, internal scientific protocols, workflows, and
     curation procedures;
   - `docs/theory/`: mathematical derivations, optimal transport formulations, and strategy rationale;
   - `docs/other/`: terminology and reference translations;
   - `docs/reported/`: manually maintained summary reports updated in place;
   - module-local `README.md` / `PROVENANCE.md`: concise ownership notes linking back to `docs/usage/`;
   - `docs/archive/`: explicitly obsolete, superseded, or verified duplicate documents kept out of Git.
3. Enforce functional separation in `docs/usage/`:
   - Create a dedicated `docs/usage/<feature>.md` whenever adding a new user-facing package, CLI
     entry point, or strategy family with distinct prerequisites, configuration schemas, or I/O contracts.
   - Update the matching `docs/usage/<feature>.md` in place when extending an existing feature with
     new parameters, model backends, or strategy variants.
   - Never mix multiple unrelated features into a single manual, and never bury end-user usage
     guides solely inside `docs/development/` or `src/*/README.md`.
   - Keep runtime input templates (such as `docs/usage/campaign_report_template.md`) clearly marked
     as runtime templates in navigation indexes rather than user manuals.
4. Keep generated scientific reports, result tables, figures, and provenance in their result
   directories (`output/`, `Model_Results/`). Never move them into `docs/reported/` or `docs/usage/`.
5. Archive only on explicit textual evidence or verified duplication. Untracked, old, or unlinked
   documents are not automatically obsolete.

## 2. Author open-source usage guides

When creating or updating any feature guide under `docs/usage/`, follow
[usage_doc_standard.md](references/usage_doc_standard.md):

1. Include all required sections: Title + scope paragraph, `## Prerequisites and Installation`,
   `## Quickstart`, `## Concepts and Options` (or `## Strategy and Method Comparison`),
   `## API and CLI Reference`, `## Inputs, Configuration, and Outputs`,
   `## End-to-End Workflows`, `## Troubleshooting`, and `## Related Documentation`.
2. Verify every import path, class/function name, CLI flag, config file path, and default value
   against the current source files before writing.
3. Provide self-contained Quickstarts runnable from the repository root using synthetic inputs or
   existing repository fixtures, directing all outputs to isolated paths outside protected
   directories (`datasets/`, `models/`, `Model_Results/v1/`, `src/`, `scripts/`, `configs/`,
   `manuscript/`).
4. Synchronize `docs/usage/README.md`, `docs/README.md`, and root `README.md` navigation whenever a
   usage document is added, split, or renamed.

## 3. Name and move safely

1. Choose a stable semantic filename based on the subject. Prohibit `v1`, `version2`, `rev1`,
   `draft1`, `final`, `latest`, `updated`, equivalent localized labels, and timestamps used as
   revisions or reporting-period identifiers. Scientific quantities and task identities (such as
   `original8`, `nine_strategies`, `s20`) remain valid subject names.
2. Record a source-to-destination mapping before moving files. Check every target first; never
   merge or overwrite an existing target implicitly.
3. Use `git mv` for tracked files and explicit single-file moves for untracked files. Preserve
   bytes on non-UTF-8 files; only decode and edit an encoding that has been verified.
4. Update relative Markdown links, heading anchors, and active Python/YAML/TOML/test path
   references together when moving or splitting documents. Do not rewrite historical result
   archives merely because they contain old documentation paths.

## 4. Validate and report

Run the read-only validator from the repository root after every documentation change:

```powershell
python -B .claude/skills/manage-docs/scripts/validate_docs.py --repo-root .
```

The [validator](scripts/validate_docs.py) verifies:
- stable subject-based filenames and absence of legacy `doc/` / `theory/` roots;
- local Markdown links and heading anchors across managed documentation;
- `docs/usage/README.md` and `docs/README.md` index coverage for all `docs/usage/` feature guides;
- open-source section completeness, code-example presence, and `scripts.*` CLI module existence
  inside `docs/usage/` feature guides.

Run `python -m pytest -q tests/documentation/test_documentation.py` and any workflow tests
affected by path updates. Report created/updated/moved files, validation output, and test results.

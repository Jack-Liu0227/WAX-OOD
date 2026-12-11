# Documentation classification matrix

Use this matrix before creating or moving any Markdown document in the repository.

| Target location | Intended audience | Belongs here | Does NOT belong here |
| --- | --- | --- | --- |
| `docs/usage/` | External open-source users and downstream researchers | Feature-specific installation, Quickstarts, API/CLI references, strategy selection tables, config/IO schemas, troubleshooting, `docs/usage/README.md` | Internal code architecture, historical migration plans, experiment execution status logs |
| `docs/usage/campaign_report_template.md` | Runtime report generator (`scripts/analysis/campaign_report.py`) | Runtime template consumed by automated report builders (mark clearly as a runtime template in indexes) | General user guides or editing instructions |
| `docs/development/` | Contributors and maintainers | Repository layout, internal protocols, data curation audit procedures, execution specifications, architectural ADRs/workflows | Primary end-user tutorials that belong in `docs/usage/` |
| `docs/theory/` | Scientists and reviewers | Mathematical formulations, optimal transport derivations, calibration equations, strategy rationale | CLI flags, package installation instructions |
| `docs/other/` | Readers needing reference material | Glossaries, alloy-design terminology, reference translations | Executable workflows or API guides |
| `docs/reported/` | Maintainers tracking human-curated summaries | Manually maintained cross-study synthesis updated in place | Machine-generated tables/reports under `output/` or `Model_Results/` |
| `src/*/README.md`, `scripts/README.md`, `configs/README.md` | Developers browsing source directories | Brief module ownership, local invariants, provenance (`PROVENANCE.md`), and links to `docs/usage/` | Standalone user manuals duplicated out of `docs/usage/` |
| `docs/archive/` | Local audit history (git-ignored) | Documents explicitly marked obsolete/superseded or verified duplicates | Active navigation, unlinked drafts guessed to be old |
| Repository root (`README.md`, `README.zh-CN.md`, `AGENTS.md`) | First-time visitors and coding agents | High-level project overview, entry navigation to `docs/usage/README.md` and `docs/README.md`, agent system rules | Detailed per-strategy tutorials or long CLI parameter tables |

## Decision checklist for new documentation

1. **Is this explaining *how an external user runs a feature, model, or strategy*?**
   Put it in `docs/usage/<feature>.md`, add it to `docs/usage/README.md` and `docs/README.md`,
   and format it according to [usage_doc_standard.md](usage_doc_standard.md).
2. **Is this explaining *how the repo enforces internal scientific rules, protocols, or curation*?**
   Put it in `docs/development/<topic>.md` and link it from `docs/README.md`.
3. **Is this deriving *equations or scientific rationale*?**
   Put it in `docs/theory/<topic>.md` and link it from both `docs/README.md` and the relevant
   `docs/usage/<feature>.md`.
4. **Is this a *runtime report output* produced by a script?**
   Keep it inside `output/` or `Model_Results/` alongside its source CSV/JSON manifest; never move
   it into `docs/reported/` or `docs/usage/`.

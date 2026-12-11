# Documentation index

These documents describe the active project. Development docs, usage docs, theory,
reference material and maintained summaries are organized independently.

| Category | Purpose |
| --- | --- |
| `development` | Architecture, protocols, workflows, implementation and data curation |
| `usage` | Installation, API/CLI instructions and runtime templates |
| `theory` | Mathematical/scientific foundations |
| `other` | Terminology, translations and references |
| `reported` | Manually maintained summary reports |

Use stable subject-based filenames. Never encode version numbers, draft/final/latest
labels, revision dates or periodic timestamps in document filenames. Git preserves history;
do not simulate it by appending markers to names.

## Development

- [Repository layout](development/repository_layout.md) — active modules and ownership.
- [Workflow commands](development/workflows.md) — analysis, preparation, reproduction, and curation.
- [Design campaign protocol](development/design_campaign.md) — current simulated-design protocol.
- [Design campaign splits and acquisition](development/design_campaign_splits_and_acquisition.md) —
  the S2/S3 splits and a worked acquisition example.
- [Material data curation](development/material_data_curation.md) — evidence and
  single-record curation decisions.
- [Set-SA-BO execution](development/set_sa_bo_execution.md) — current
  fifteen-task, four-scenario, eleven-strategy execution and provenance specification.
- [Proposed SA-BO protocol](development/sa_bo_proposed_protocol_en.md) — a proposal,
  distinct from the current execution specification.

## Usage

- [Usage documentation index](usage/README.md) — goal-oriented entry point and
  optional-dependency selector for all open-source user guides.
- [Installation and environment setup](usage/installation.md) — base install, optional
  extras, credential variables, and checkout verification.
- [WaX and U-WaX analysis](usage/wax_analysis.md) — public `wax` OT pipeline,
  four-level decomposition, subspace attribution, and explicit YAML CLI.
- [Regression models and attribution](usage/regression_models.md) — least-squares
  and FWL regression (`regression/`), Shapley attribution, unified regressors (`model/`),
  Few-Shot LLM, and `Ry`-weighted ensemble benchmarking.
- [OOD splits, material representations, and curation](usage/ood_splits_and_representations.md) —
  pure/hybrid OOD split strategies, OFM/text representation caching, single-record alloy
  curation, and training-size OOD.
- [Density confidence and OOD severity](usage/confidence_and_severity.md) — reference-only
  density confidence scoring and two-axis severity (`Rx`, `Ry`).
- [Acquisition strategies and design campaigns](usage/acquisition_strategies_and_campaigns.md) —
  baselines, `Regime-aware`, SA-BO, Set-SA-BO, resumable calibration updates,
  recorded solver recovery,
  complete-bundle validation, paired comparison, and retained manuscript updates.
- [Attribution-guided reverse design](usage/reverse_design.md) — exploitation/probing
  batch generation (`design`) and wet-lab hypothesis auditing.
- [Paper reproduction and publication plotting](usage/paper_reproduction_and_plotting.md) —
  release archive verification and 600 dpi PNG reproduction.
- [Library usage hub](usage/library.md) — backward-compatible entry page redirecting to
  the feature-separated guides above.
- [Campaign report template](usage/campaign_report_template.md) — runtime input for
  Chinese campaign-report generation, not an end-user usage guide.

## Theory

- [Set-Rx, Set-Ry, and Full Set-SA-BO explained](theory/set_sa_bo_explained.docx) —
  a concise 3-page English implementation guide with editable equations, three 600 dpi
  PNG figures, module mapping, and a worked candidate-selection example.
- [Set SA-BO strategies](theory/set_sa_bo_nine_strategies.md) — the scientific
  rationale and relationships of the eleven acquisition strategies, including preserved
  grid calibration, continuous directional calibration, and signed bidirectional calibration
  ([editable English translation](theory/set_sa_bo_nine_strategies_en.md)
  and [illustrated Word document](theory/set_sa_bo_nine_strategies_en.docx)).

## Other references

- [Alloy design terminology](other/alloy_design_terminology.md) — shared vocabulary.
- [Design documents in Chinese](other/design_documents_zh.md) — reference translation;
  the original documents remain source inputs.

## Maintained reports

- [WaX results review](reported/wax_results_review.md) — a manually maintained
  summary with source-table links. Update this report in place as evidence changes,
  recording evidence dates and scope in its body rather than creating dated copies.

Generated reports, result tables, figures, and provenance remain under `output/`,
`Model_Results/`, or their explicitly configured result directories. They are scientific
artifacts, not manually maintained documents in `docs/reported/`.

## Implementation-local documents

- [Reusable modules](../src/README.md)
- [Campaign implementation](../src/campaign/README.md)
- [SA-BO method definitions](../src/campaign/SA_BO_METHODS.md)
- [Model adapters](../src/model/README.md)
- [Training-size OOD provenance](../src/training_size_ood/PROVENANCE.md)
- [Script reference](../scripts/README.md)
- [Configuration reference](../configs/README.md)

`docs/archive/` contains local, superseded material retained byte-for-byte outside Git.
It is not active documentation or required navigation.

# Reusable WaX modules

The `src/` directory contains the reusable, dataset-agnostic calculation
modules:

- `wax/`: optimal transport, preprocessing, attribution, U-WaX, and set/group/
  feature/sample decomposition;
- `regression/`: FWL orthogonalization, least-squares/weighted regression, cluster
  bootstrap, partial response curves, and exact block/nested Shapley decomposition;
- `density_confidence.py`: reference-only density confidence for retrieved and
  test samples;
- `training_size_ood/`: deterministic training-size split planning, artifact
  validation, and aggregation migrated from BERT_ML.

Use the [usage documentation index](../docs/usage/README.md) (starting with
[WaX and U-WaX analysis](../docs/usage/wax_analysis.md)) for public examples.
Dataset preparation, paper-specific tables, and PNG rendering are implemented
under `scripts/`.

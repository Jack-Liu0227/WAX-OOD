# Reusable WaX modules

The `src/` directory contains the reusable, dataset-agnostic calculation
modules:

- `wax/`: optimal transport, preprocessing, attribution, U-WaX, and set/group/
  feature/sample decomposition;
- `regression.py`: regression, bootstrap, and exact block/Shapley decomposition;
- `density_confidence.py`: reference-only density confidence for retrieved and
  test samples;
- `training_size_ood/`: deterministic training-size split planning, artifact
  validation, and aggregation migrated from BERT_ML.

Use [`docs/library_usage.md`](../docs/library_usage.md) for the public examples.
Dataset preparation, paper-specific tables, and PNG rendering are implemented
under `scripts/`.

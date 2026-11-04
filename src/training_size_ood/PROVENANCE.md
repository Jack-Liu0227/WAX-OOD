# Provenance

The split-planning and aggregation implementation in this package was migrated
from `D:/XJTU/ImportantFile/auto-design-alloy/BERT_ML/src/training_size_ood`.

The migrated code preserves the source training-fraction schedule, deterministic
subset seeds, sample-identity hashing, fixed test partitions, artifact checks,
and degradation-ratio definitions. External BERT_ML model stacks are not
imported at package import time; model-specific execution belongs to workflow
adapters under `scripts/`.

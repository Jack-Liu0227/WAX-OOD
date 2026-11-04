"""Training-size OOD planning and aggregation migrated from BERT_ML.

The package contains the deterministic split, identity, artifact, and
aggregation primitives. Model-specific runners remain workflow adapters under
``scripts`` so importing this package does not require external model stacks.
"""

from .aggregation import aggregate_experiment, collect_run_results, degradation_ratio_summary
from .core import (
    FAILURE_AXIS_LOCO,
    FAILURE_AXIS_TOP20,
    FixedTrainingSizeSplit,
    PreparedSplit,
    TrainingSizeOODConfig,
    TrainingSubsetPlan,
    build_degradation_rows,
    build_fixed_split,
    build_training_subset_plan,
    iter_training_run_keys,
    materialize_training_split,
    select_farthest_loco_fold,
)

__all__ = [
    "FAILURE_AXIS_LOCO",
    "FAILURE_AXIS_TOP20",
    "FixedTrainingSizeSplit",
    "PreparedSplit",
    "TrainingSizeOODConfig",
    "TrainingSubsetPlan",
    "aggregate_experiment",
    "build_degradation_rows",
    "build_fixed_split",
    "build_training_subset_plan",
    "collect_run_results",
    "degradation_ratio_summary",
    "iter_training_run_keys",
    "materialize_training_split",
    "select_farthest_loco_fold",
]

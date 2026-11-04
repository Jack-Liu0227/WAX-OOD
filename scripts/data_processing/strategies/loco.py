from __future__ import annotations

from typing import Any

import pandas as pd

from scripts.data_processing.strategies.common import (
    PreparedFold,
    StrengthOODProcessorBase,
    prepare_loco_folds,
)


class StrengthLocoDataProcessor(StrengthOODProcessorBase):
    split_strategy = "loco"

    def prepare(self, df: pd.DataFrame, target_col: str, **kwargs: Any) -> list[PreparedFold]:
        return prepare_loco_folds(
            df=df,
            target_col=target_col,
            cluster_count=int(kwargs.get("loco_cluster_count", 5)),
            random_state=self.random_state,
            processing_cols=kwargs.get("processing_cols", self.processing_cols),
        )

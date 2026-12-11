"""Batch evaluation pipeline for end-to-end few-shot experiment execution."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .config import FewShotConfig
from .regressor import FewShotRegressor


class FewShotPipeline:
    """End-to-end pipeline for batch dataset evaluation and metrics logging."""

    def __init__(
        self,
        config: FewShotConfig | Mapping[str, Any] | None = None,
        seed: int = 42,
    ) -> None:
        if isinstance(config, FewShotConfig):
            self.config = config
            self.config_dict = {}
        else:
            self.config_dict = dict(config or {})
            self.config = FewShotConfig.from_dict(self.config_dict)
        self.seed = seed

    def run(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_column: str,
        sample_id_column: str | None = None,
        output_dir: str | Path | None = None,
    ) -> pd.DataFrame:
        if target_column not in train_df.columns or target_column not in test_df.columns:
            raise ValueError(f"Target column '{target_column}' must be present in both datasets")

        train_ids = (
            train_df[sample_id_column].astype(str).tolist()
            if sample_id_column and sample_id_column in train_df.columns
            else [f"train_{i}" for i in range(len(train_df))]
        )
        test_ids = (
            test_df[sample_id_column].astype(str).tolist()
            if sample_id_column and sample_id_column in test_df.columns
            else [f"test_{i}" for i in range(len(test_df))]
        )

        feature_cols = [
            c for c in train_df.columns if c != target_column and c != sample_id_column
        ]
        x_train = train_df[feature_cols]
        y_train = pd.Series(train_df[target_column].to_numpy(dtype=float), name=target_column)

        x_test = test_df[feature_cols]
        y_test = test_df[target_column].to_numpy(dtype=float)

        regressor = FewShotRegressor(
            name="few_shot",
            parameters=self.config_dict or {
                "similarity": {
                    "space": self.config.similarity.space,
                    "metric": self.config.similarity.metric,
                    "top_k": self.config.similarity.top_k,
                },
                "llm": {
                    "provider": self.config.llm.provider,
                    "model": self.config.llm.model,
                    "mock": self.config.llm.mock,
                    "concurrency": self.config.llm.concurrency,
                },
            },
            seed=self.seed,
        )
        regressor.fit(x_train, y_train, sample_ids=train_ids)
        predictions = regressor.predict(x_test)

        results_df = pd.DataFrame({
            "sample_id": test_ids,
            "actual": y_test,
            "predicted": predictions,
            "error": predictions - y_test,
            "abs_error": np.abs(predictions - y_test),
        })

        if output_dir:
            out = Path(output_dir)
            out.mkdir(parents=True, exist_ok=True)
            results_df.to_csv(out / "predictions.csv", index=False)

            metrics = {
                "n_samples": len(test_df),
                "mae": float(mean_absolute_error(y_test, predictions)),
                "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
                "r2": float(r2_score(y_test, predictions)) if len(test_df) > 1 else None,
            }
            (out / "summary.json").write_text(
                json.dumps(metrics, indent=2) + "\n",
                encoding="utf-8",
            )

        return results_df

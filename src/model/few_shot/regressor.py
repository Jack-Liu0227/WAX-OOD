"""FewShotRegressor adapter integrating in-context learning into WAX model ecosystem."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..base import Prediction, RegressionModel
from .caller.base import BaseCaller
from .caller.http_caller import HTTPCaller
from .caller.mock_caller import MockCaller
from .config import FewShotConfig
from .data.schema import DataRoleSchema
from .data.text_encoder import TextEncoder
from .parsing.parser import ResultParser
from .prior.adapter import LocalModelPrior
from .prior.base import BasePriorEstimator
from .prompting.builder import PromptBuilder
from .retrieval.retriever import SampleRetriever
from .tracking.attempt_logger import AttemptLogger
from .tracking.response_saver import ResponseSaver


class FewShotRegressor(RegressionModel):
    """In-context few-shot regressor with multi-similarity retrieval and structured contracts."""

    numeric = False

    def __init__(self, name: str, parameters: dict[str, Any], seed: int) -> None:
        super().__init__(name, parameters, seed)
        self.config = FewShotConfig.from_dict(parameters)
        self.target_name = "target"
        self.schema: DataRoleSchema | None = None
        self.retriever: SampleRetriever | None = None
        self.prior: BasePriorEstimator | None = None
        self.caller: BaseCaller | None = None
        self.prompt_builder: PromptBuilder | None = None
        self.parser: ResultParser | None = None
        self.support_texts: list[str] = []
        self.support_targets: np.ndarray | None = None
        self.support_df: pd.DataFrame | None = None
        self.support_ids: list[str] = []

    def _get_caller(self) -> BaseCaller:
        if self.config.llm.mock:
            return MockCaller()
        return HTTPCaller(self.config.llm)

    def fit(
        self,
        x: pd.DataFrame,
        y: np.ndarray,
        *,
        sample_ids: list[str],
    ) -> FewShotRegressor:
        self._training(x, y, sample_ids)
        if self.parameters.get("target_name"):
            self.target_name = str(self.parameters["target_name"])
        elif isinstance(y, pd.Series) and y.name:
            self.target_name = str(y.name)
        else:
            self.target_name = "target"

        self.support_df = x.copy()
        self.support_ids = [str(sid) for sid in sample_ids]
        self.support_targets = np.asarray(y, dtype=float).reshape(-1)

        self.schema = DataRoleSchema.create(
            x,
            target_columns=[self.target_name],
            composition_columns=self.config.data_roles.composition_columns,
            text_columns=self.config.data_roles.text_columns,
            feature_columns=self.config.data_roles.feature_columns or tuple(x.columns),
        )

        encoder = TextEncoder()
        self.support_texts = encoder.encode_dataframe(x, self.schema)

        self.retriever = SampleRetriever(self.config.similarity)
        self.retriever.fit(x, self.support_texts, self.support_ids)

        if self.config.prior.enabled:
            self.prior = LocalModelPrior(
                self.config.prior.model_name,
                self.config.prior.parameters,
            )
            self.prior.fit(
                x,
                self.support_targets,
                [self.target_name],
                self.support_ids,
                seed=self.seed,
            )

        self.caller = self._get_caller()
        self.prompt_builder = PromptBuilder(self.config.prompt)
        self.parser = ResultParser([self.target_name])
        return self

    def _predict_single(
        self,
        idx: int,
        row: pd.Series,
        query_text: str,
        prior_guess: float | None,
        response_saver: ResponseSaver | None,
        attempt_logger: AttemptLogger | None,
    ) -> float:
        assert self.retriever is not None
        assert self.support_targets is not None
        assert self.prompt_builder is not None
        assert self.caller is not None
        assert self.parser is not None

        retrieved = self.retriever.retrieve(row, query_text, top_k=self.config.similarity.top_k)

        reference_samples = []
        retrieved_values = []
        trace_neighbors = []

        for r in retrieved:
            val = float(self.support_targets[r.index])
            retrieved_values.append(val)
            reference_samples.append(
                {
                    "sample_text": self.support_texts[r.index],
                    "similarity": r.score,
                    "properties": {self.target_name: val},
                }
            )
            trace_neighbors.append(
                {"sample_id": r.sample_id, "score": r.score, "value": val}
            )

        fallback_val = (
            float(np.mean(retrieved_values))
            if retrieved_values
            else float(np.mean(self.support_targets))
        )

        initial_guesses = {self.target_name: prior_guess} if prior_guess is not None else None
        system_inst = self.prompt_builder.build_system_instruction()
        user_prompt = self.prompt_builder.build_user_prompt(
            test_sample=query_text,
            reference_samples=reference_samples,
            target_columns=[self.target_name],
            initial_guesses=initial_guesses,
        )

        call_res = self.caller.call(
            prompt=user_prompt,
            system_prompt=system_inst,
            target_columns=[self.target_name],
        )

        parsed = self.parser.parse(call_res.content)
        pred_val = parsed.get(self.target_name)
        final_val = float(pred_val) if pred_val is not None and np.isfinite(pred_val) else fallback_val

        if response_saver:
            response_saver.save_sample_trace(
                sample_id=str(idx),
                prompt=user_prompt,
                response=call_res.content,
                neighbors=trace_neighbors,
            )
        if attempt_logger:
            attempt_logger.log_attempts(
                sample_id=str(idx),
                attempts=call_res.attempts,
                extra={"predicted": final_val, "fallback": pred_val is None},
            )

        return final_val

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        self._inputs(x)
        if self.schema is None or self.retriever is None:
            raise RuntimeError("Model must be fitted before calling predict_distribution")

        encoder = TextEncoder()
        test_texts = encoder.encode_dataframe(x, self.schema)

        prior_estimates = None
        if self.prior:
            est_dict = self.prior.estimate(x)
            prior_estimates = est_dict.get(self.target_name)

        response_saver = None
        attempt_logger = None
        if self.config.tracking.enabled and self.config.tracking.output_dir:
            out_dir = Path(self.config.tracking.output_dir)
            response_saver = ResponseSaver(out_dir)
            attempt_logger = AttemptLogger(out_dir / "attempts.jsonl")

        tasks = []
        for i in range(len(x)):
            row = x.iloc[i]
            text = test_texts[i]
            guess = float(prior_estimates[i]) if prior_estimates is not None else None
            tasks.append((i, row, text, guess))

        max_workers = min(self.config.llm.concurrency, len(tasks)) if tasks else 1
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(
                    self._predict_single,
                    idx,
                    row,
                    text,
                    guess,
                    response_saver,
                    attempt_logger,
                )
                for idx, row, text, guess in tasks
            ]
            predictions = [f.result() for f in futures]

        mean_array = np.asarray(predictions, dtype=float)
        return Prediction(
            mean=mean_array,
            std=None,
            uncertainty_kind="point_prediction",
        )

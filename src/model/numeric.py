"""Numeric estimators adapted from BERT_ML's MLTrainer, without its split logic."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .base import Prediction, RegressionModel

NUMERIC_MODELS = (
    "rf",
    "extra_trees",
    "gradient_boosting",
    "ridge",
    "mlp",
    "xgboost",
    "lightgbm",
    "catboost",
    "catboost_ensemble",
    "gp",
)


class NumericRegressor(RegressionModel):
    def _estimator(self):
        parameters = dict(self.parameters)
        if self.name == "rf":
            ddof = parameters.pop("tree_std_ddof", 0)
            if ddof not in (0, 1) or ddof >= parameters.get("n_estimators", 100):
                raise ValueError("RF tree_std_ddof must be 0 or 1 and below n_estimators")
        forbidden = {"random_state", "random_seed", "seed", "n_jobs", "thread_count"}
        if forbidden.intersection(parameters):
            raise ValueError("Specify seed through the model API; model execution uses one worker")
        if self.name == "gp":
            if "kernel" in parameters:
                raise ValueError("GP uses the registered Matérn 5/2 + white-noise kernel")
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(nu=2.5)
            kernel += WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-8, 1e1))
            parameters.setdefault("normalize_y", True)
            return GaussianProcessRegressor(kernel=kernel, random_state=self.seed, **parameters)
        constructors = {
            "rf": RandomForestRegressor,
            "extra_trees": ExtraTreesRegressor,
            "gradient_boosting": GradientBoostingRegressor,
            "ridge": Ridge,
            "mlp": MLPRegressor,
        }
        if self.name in constructors:
            extra = {"n_jobs": 1} if self.name in {"rf", "extra_trees"} else {}
            return constructors[self.name](**parameters, random_state=self.seed, **extra)
        try:
            if self.name == "xgboost":
                from xgboost import XGBRegressor

                return XGBRegressor(**parameters, random_state=self.seed, n_jobs=1)
            if self.name == "lightgbm":
                from lightgbm import LGBMRegressor

                parameters.setdefault("verbosity", -1)
                return LGBMRegressor(**parameters, random_state=self.seed, n_jobs=1)
            if self.name == "catboost":
                from catboost import CatBoostRegressor

                parameters.setdefault("verbose", False)
                parameters.setdefault("allow_writing_files", False)
                return CatBoostRegressor(**parameters, random_seed=self.seed, thread_count=1)
        except ImportError as error:
            raise ImportError(
                f"Install the optional models-boosting dependencies for {self.name}"
            ) from error
        raise ValueError(f"Unknown numeric model: {self.name}")

    def fit(self, x: pd.DataFrame, y: np.ndarray, *, sample_ids: list[str]) -> NumericRegressor:
        values = self._training(x, y, sample_ids)
        self.scaler = StandardScaler().fit(values)
        if self.name == "catboost_ensemble":
            parameters = dict(self.parameters)
            members = parameters.pop("members", 5)
            if not isinstance(members, int) or isinstance(members, bool) or members < 2:
                raise ValueError("CatBoost ensemble requires at least two members")
            self.estimators = []
            for member in range(members):
                adapter = NumericRegressor("catboost", parameters, self.seed + member)
                estimator = adapter._estimator()
                estimator.fit(self.scaler.transform(values), np.asarray(y, dtype=float))
                self.estimators.append(estimator)
            return self
        self.estimator = self._estimator()
        self.estimator.fit(self.scaler.transform(values), np.asarray(y, dtype=float))
        return self

    def predict_distribution(self, x: pd.DataFrame) -> Prediction:
        values = self.scaler.transform(self._inputs(x))
        if self.name == "gp":
            mean, std = self.estimator.predict(values, return_std=True)
            return Prediction(mean, std, "gp_posterior_predictive_std_with_white_noise")
        if self.name == "catboost_ensemble":
            predictions = np.stack([estimator.predict(values) for estimator in self.estimators])
            return Prediction(predictions.mean(axis=0), predictions.std(axis=0, ddof=0),
                              "seed_ensemble_population_std_not_calibrated")
        if self.name in {"rf", "extra_trees"}:
            trees = np.stack([tree.predict(values) for tree in self.estimator.estimators_])
            ddof = self.parameters.get("tree_std_ddof", 0) if self.name == "rf" else 0
            kind = "sample" if ddof else "population"
            return Prediction(
                trees.mean(axis=0),
                trees.std(axis=0, ddof=ddof),
                f"tree_prediction_{kind}_std_not_calibrated",
            )
        return Prediction(
            np.asarray(self.estimator.predict(values)).reshape(-1), None, "unavailable"
        )

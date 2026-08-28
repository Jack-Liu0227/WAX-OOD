from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from severity_map.feature_audit import export_feature_audit
from severity_map.representation_model_evaluation import (
    EvaluationFold,
    NestedEvaluationSettings,
    evaluate_nested_model_folds,
    paired_prediction_statistics,
    validate_paired_predictions,
)


def _folds() -> list[EvaluationFold]:
    rows = pd.DataFrame(
        {
            "plot_key": [f"p{index}" for index in range(12)],
            "rainfall": np.linspace(0, 11, 12),
            "canopy": np.cos(np.linspace(0, 2, 12)),
            "harvest": np.linspace(1, 23, 12),
        }
    )
    folds: list[EvaluationFold] = []
    for representation, multiplier in (("weather_grid", 1.0), ("leaf_spectra", 2.0)):
        frame = rows.copy()
        frame["canopy"] *= multiplier
        for fold_index in range(3):
            test = np.arange(len(frame)) % 3 == fold_index
            folds.append(
                EvaluationFold(
                    task_id="orchard_harvest",
                    protocol="RandomCV",
                    fold=f"block_{fold_index}",
                    representation_id=representation,
                    target_column="harvest",
                    id_column="plot_key",
                    feature_columns=("rainfall", "canopy"),
                    train=frame.loc[~test].reset_index(drop=True),
                    test=frame.loc[test].reset_index(drop=True),
                )
            )
        high = np.arange(len(frame)) >= 9
        folds.append(
            EvaluationFold(
                task_id="orchard_harvest",
                protocol="Extrapolation",
                fold="upper_tail",
                representation_id=representation,
                target_column="harvest",
                id_column="plot_key",
                feature_columns=("rainfall", "canopy"),
                train=frame.loc[~high].reset_index(drop=True),
                test=frame.loc[high].reset_index(drop=True),
            )
        )
    return folds


def test_nested_train_only_pairing_metrics_and_test_audit(tmp_path: Path) -> None:
    observed: list[tuple[int, int]] = []

    def builder(params: dict[str, int], seed: int, threads: int) -> LinearRegression:
        observed.append((seed, threads))
        return LinearRegression(fit_intercept=bool(params["fit_intercept"]))

    result = evaluate_nested_model_folds(
        _folds(),
        builder,
        NestedEvaluationSettings(
            candidates=({"fit_intercept": 0}, {"fit_intercept": 1}),
            inner_splits=2,
            tuning_seed=17,
            model_seed=71,
            thread_count=1,
            save_models=False,
        ),
    )
    assert len(result.fold_metrics) == 8
    assert set(result.task_metrics["protocol"]) == {"RandomCV", "Extrapolation"}
    assert result.task_metrics["pooled_nrmse"].notna().all()
    paired = validate_paired_predictions(result.predictions, ("weather_grid", "leaf_spectra"))
    statistics = paired_prediction_statistics(paired, replicates=50, seed=9)
    assert set(statistics["metric"]) == {"mae", "rmse", "nrmse", "r2"}
    assert set(statistics["protocol"]) == {"RandomCV", "Extrapolation"}
    final_seed_rows = result.fold_metrics.groupby(
        ["task_id", "protocol", "fold"]
    )["model_seed"].nunique()
    assert final_seed_rows.eq(1).all()

    canonical = {}
    for representation in ("weather_grid", "leaf_spectra"):
        fold = next(item for item in _folds() if item.representation_id == representation)
        full = pd.concat([fold.train, fold.test], ignore_index=True)
        canonical[representation] = full[["plot_key", *fold.feature_columns]].rename(
            columns={"plot_key": "sample_id"}
        ).drop_duplicates("sample_id").sort_values("sample_id").reset_index(drop=True)
    membership = pd.DataFrame(
        [
            {
                "task_id": fold.task_id,
                "protocol": fold.protocol,
                "fold": fold.fold,
                "representation_id": fold.representation_id,
                "sample_id": str(sample_id),
                "role": role,
            }
            for fold in _folds()
            for role, frame in (("train", fold.train), ("test", fold.test))
            for sample_id in frame[fold.id_column]
        ]
    )
    target = pd.DataFrame(
        {"sample_id": canonical["weather_grid"]["sample_id"], "harvest": np.linspace(1, 23, 12)}
    )
    catalog = pd.DataFrame(
        [
            {"representation_id": rep, "feature_index": index, "feature_name": name}
            for rep, frame in canonical.items()
            for index, name in enumerate(frame.columns[1:])
        ]
    )
    model_manifest = result.fold_metrics[
        ["task_id", "protocol", "fold", "representation_id", "model_seed"]
    ]
    audit = export_feature_audit(
        canonical_matrices=canonical,
        transformed_tests=result.transformed_tests,
        target_table=target,
        fold_membership=membership,
        feature_catalog=catalog,
        model_manifest=model_manifest,
        output_dir=tmp_path,
    )
    assert set(audit.index["artifact_type"]) == {
        "canonical_raw_matrix",
        "model_input_test",
    }
    assert not audit.index["artifact_type"].str.contains("train").any()
    assert audit.manifest_path.is_file()

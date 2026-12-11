"""Synthetic tests for FewShotRegressor ensuring dataset-agnostic behavior and contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model import UncertaintyUnavailableError, fit_model, load_model
from model.few_shot import FewShotPipeline, FewShotRegressor
from model.few_shot.parsing import ResultParser
from model.few_shot.prompting import PromptBuilder, build_prediction_json_schema
from model.few_shot.retrieval import SampleRetriever
from model.few_shot.retrieval.spaces import (
    HybridSimilaritySpace,
    NumericSimilaritySpace,
    ReducedSimilaritySpace,
    SparseSimilaritySpace,
)


@pytest.fixture
def synthetic_semiconductor_data():
    """Unrelated synthetic semiconductor dataset with continuous, text, and target properties."""
    rng = np.random.RandomState(42)
    n_samples = 25
    x = pd.DataFrame({
        "sintering_temp": rng.uniform(800.0, 1400.0, size=n_samples),
        "doping_concentration": rng.uniform(0.01, 0.5, size=n_samples),
        "calcination_hours": rng.uniform(2.0, 12.0, size=n_samples),
        "dopant_element": ["Ga", "In", "As", "P", "Sb"] * 5,
        "processing_atmosphere": ["Argon annealing", "Vacuum sintering", "Air quench"] * 8 + ["Argon annealing"],
    })
    # Target: dielectric constant
    y = (
        10.0
        + 0.01 * x["sintering_temp"]
        + 25.0 * x["doping_concentration"]
        - 0.5 * x["calcination_hours"]
    ).to_numpy()
    sample_ids = [f"wafer-{i:03d}" for i in range(n_samples)]
    return x, y, sample_ids


def test_similarity_spaces_on_synthetic_data(synthetic_semiconductor_data):
    x, _, sample_ids = synthetic_semiconductor_data
    texts = [f"Dopant: {d}, Atmosphere: {a}" for d, a in zip(x["dopant_element"], x["processing_atmosphere"])]

    # 1. Numeric space
    num_space = NumericSimilaritySpace(metric="euclidean")
    num_space.fit(x, texts, sample_ids)
    num_sims = num_space.compute_similarity(x.iloc[0], texts[0])
    assert len(num_sims) == len(x)
    assert np.all(num_sims >= 0.0)
    assert np.argmax(num_sims) == 0  # Self-similarity is highest

    # 2. Sparse lexical space
    sparse_space = SparseSimilaritySpace()
    sparse_space.fit(x, texts, sample_ids)
    sparse_sims = sparse_space.compute_similarity(x.iloc[0], texts[0])
    assert len(sparse_sims) == len(x)
    assert np.all(sparse_sims >= 0.0)
    assert np.argmax(sparse_sims) == 0

    # 3. PCA reduced space
    pca_space = ReducedSimilaritySpace(n_components=2)
    pca_space.fit(x, texts, sample_ids)
    pca_sims = pca_space.compute_similarity(x.iloc[0], texts[0])
    assert len(pca_sims) == len(x)
    assert np.all(pca_sims >= 0.0)

    # 4. Hybrid combination
    hybrid_space = HybridSimilaritySpace(
        spaces={"numeric": num_space, "sparse": sparse_space},
        weights={"numeric": 0.7, "sparse": 0.3},
    )
    hybrid_sims = hybrid_space.compute_similarity(x.iloc[0], texts[0])
    assert len(hybrid_sims) == len(x)
    assert np.all(hybrid_sims >= 0.0)


def test_sample_retriever_ranking(synthetic_semiconductor_data):
    x, _, sample_ids = synthetic_semiconductor_data
    texts = [f"Dopant: {d}" for d in x["dopant_element"]]
    retriever = SampleRetriever()
    retriever.fit(x, texts, sample_ids)

    results = retriever.retrieve(x.iloc[2], texts[2], top_k=5)
    assert len(results) == 5
    assert results[0].index == 2
    assert results[0].sample_id == sample_ids[2]
    # Sorted descending by score
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_prompt_and_schema_builder():
    schema = build_prediction_json_schema(["dielectric_constant", "loss_tangent"])
    assert schema["type"] == "json_schema"
    target_props = schema["json_schema"]["schema"]["properties"]["predictions"]["properties"]
    assert "dielectric_constant" in target_props
    assert "loss_tangent" in target_props

    builder = PromptBuilder()
    user_prompt = builder.build_user_prompt(
        test_sample="Features: sintering_temp: 1100, doping_concentration: 0.05",
        reference_samples=[
            {
                "sample_text": "Features: sintering_temp: 1050, doping_concentration: 0.04",
                "similarity": 0.95,
                "properties": {"dielectric_constant": 16.2},
            }
        ],
        target_columns=["dielectric_constant"],
        initial_guesses={"dielectric_constant": 16.0},
    )
    assert "Reference Cases" in user_prompt
    assert "Baseline Prior Estimates" in user_prompt
    assert '"dielectric_constant": <number>' in user_prompt
    assert "16.2" in user_prompt


def test_result_parser_robustness():
    parser = ResultParser(["dielectric_constant", "loss_tangent"])

    # Pure JSON
    res1 = parser.parse('{"predictions": {"dielectric_constant": 15.3, "loss_tangent": 0.02}}')
    assert res1 == {"dielectric_constant": 15.3, "loss_tangent": 0.02}

    # Markdown code fence with extra explanation
    res2 = parser.parse(
        "Here is the prediction based on the reference cases:\n"
        "```json\n"
        '{\n  "predictions": {\n    "dielectric_constant": 18.7,\n    "loss_tangent": 0.05\n  }\n}\n'
        "```\n"
        "Hope this helps."
    )
    assert res2 == {"dielectric_constant": 18.7, "loss_tangent": 0.05}

    # Regex fallback when JSON is malformed
    res3 = parser.parse('Prediction result: dielectric_constant: 21.4, loss_tangent: 0.08.')
    assert res3 == {"dielectric_constant": 21.4, "loss_tangent": 0.08}


def test_few_shot_regressor_roundtrip_and_persistence(synthetic_semiconductor_data, tmp_path):
    x, y, sample_ids = synthetic_semiconductor_data
    spec = {
        "name": "few_shot",
        "parameters": {
            "similarity": {"space": "numeric", "metric": "euclidean", "top_k": 3},
            "llm": {"mock": True, "concurrency": 2},
            "prior": {"enabled": True, "model_name": "ridge"},
            "data_roles": {
                "text_columns": ["processing_atmosphere"],
                "composition_columns": ["dopant_element"],
            },
        },
    }

    model = fit_model(spec, x, y, sample_ids=sample_ids, seed=42)
    assert isinstance(model, FewShotRegressor)

    prediction = model.predict_distribution(x)
    assert prediction.mean.shape == (len(x),)
    assert np.isfinite(prediction.mean).all()
    assert prediction.std is None
    with pytest.raises(UncertaintyUnavailableError):
        prediction.require_std()

    # Persistence roundtrip
    checkpoint_path = tmp_path / "few_shot_model.joblib"
    model.save(checkpoint_path)
    restored = load_model(checkpoint_path)
    assert isinstance(restored, FewShotRegressor)
    assert restored.feature_names == tuple(x.columns)
    assert restored.training_metadata["sample_ids"] == sample_ids

    restored_preds = restored.predict(x)
    np.testing.assert_allclose(prediction.mean, restored_preds)

    # Tamper check
    checkpoint_path.write_bytes(checkpoint_path.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        load_model(checkpoint_path)


@pytest.mark.parametrize("space", ["numeric", "sparse", "reduced", "hybrid"])
def test_few_shot_spaces_end_to_end(synthetic_semiconductor_data, space):
    x, y, sample_ids = synthetic_semiconductor_data
    spec = {
        "name": "few_shot",
        "parameters": {
            "similarity": {"space": space, "top_k": 2},
            "llm": {"mock": True},
        },
    }
    model = fit_model(spec, x, y, sample_ids=sample_ids, seed=1)
    preds = model.predict(x[:4])
    assert len(preds) == 4
    assert np.isfinite(preds).all()


def test_few_shot_pipeline_batch_run(synthetic_semiconductor_data, tmp_path):
    x, y, sample_ids = synthetic_semiconductor_data
    df = x.assign(dielectric_constant=y, sample_id=sample_ids)
    train_df = df.iloc[:18].copy()
    test_df = df.iloc[18:].copy()

    pipeline = FewShotPipeline(
        config={
            "similarity": {"space": "numeric", "top_k": 3},
            "llm": {"mock": True},
        },
        seed=123,
    )
    results = pipeline.run(
        train_df=train_df,
        test_df=test_df,
        target_column="dielectric_constant",
        sample_id_column="sample_id",
        output_dir=tmp_path / "experiment_run",
    )
    assert len(results) == len(test_df)
    assert "predicted" in results.columns
    assert "abs_error" in results.columns
    assert (tmp_path / "experiment_run" / "predictions.csv").is_file()
    assert (tmp_path / "experiment_run" / "summary.json").is_file()

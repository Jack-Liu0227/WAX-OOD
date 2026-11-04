import numpy as np
import pandas as pd

from wax import AttributionConfig, OTConfig, PreprocessConfig, UWaXConfig, WaxPipeline, WaxResult


def make_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    source = pd.DataFrame({"Ni": [0.0, 2.0], "Cr": [0.0, 0.0]}, index=["exp-1", "exp-2"])
    target = pd.DataFrame({"Ni": [1.0, 3.0], "Cr": [1.0, 0.0]}, index=["gen-1", "gen-2"])
    return (source, target)


def make_pipeline() -> WaxPipeline:
    return WaxPipeline(
        preprocess=PreprocessConfig(scaler="none"),
        ot=OTConfig(solver="exact", p=2.0, q=2.0),
        attribution=AttributionConfig(),
        uwax=UWaXConfig(restarts=1, max_iter=50),
        device="cpu",
    )


def test_pipeline_analyze_returns_labeled_conservative_result() -> None:
    source, target = make_frames()
    result = make_pipeline().analyze(source, target, feature_cols=["Ni", "Cr"])
    assert isinstance(result, WaxResult)
    assert result.feature_relevance.index.tolist() == ["Ni", "Cr"]
    assert result.source_relevance.index.tolist() == ["exp-1", "exp-2"]
    assert result.target_relevance.index.tolist() == ["gen-1", "gen-2"]
    np.testing.assert_allclose(result.pair_relevance.sum(), result.distance)
    np.testing.assert_allclose(result.feature_relevance.sum(), result.distance)
    np.testing.assert_allclose(result.direction.loc["Ni", "delta"], 1.0)
    assert result.metadata["ot"]["solver"] == "exact"
    feature_frame = result.to_frame("features")
    assert feature_frame.index.tolist() == ["Ni", "Cr"]
    compact = result.to_dict()
    assert "coupling" not in compact
    assert compact["feature_relevance"]["Ni"] == result.feature_relevance["Ni"]


def test_group_entrypoint_matches_two_frame_entrypoint() -> None:
    source, target = make_frames()
    combined = pd.concat([source.assign(domain="experimental"), target.assign(domain="generated")])
    pipeline = make_pipeline()
    direct = pipeline.analyze(source, target, feature_cols=["Ni", "Cr"])
    grouped = pipeline.analyze_groups(
        combined,
        group_col="domain",
        source_group="experimental",
        target_group="generated",
        feature_cols=["Ni", "Cr"],
    )
    np.testing.assert_allclose(grouped.distance, direct.distance)
    np.testing.assert_allclose(grouped.coupling, direct.coupling)
    np.testing.assert_allclose(grouped.feature_relevance, direct.feature_relevance)


def test_external_coupling_can_define_weights_when_weights_are_omitted() -> None:
    source, target = make_frames()
    coupling = np.array([[0.75, 0.0], [0.0, 0.25]])
    result = make_pipeline().analyze(source, target, feature_cols=["Ni", "Cr"], coupling=coupling)
    np.testing.assert_allclose(result.source_weights, [0.75, 0.25])
    np.testing.assert_allclose(result.target_weights, [0.75, 0.25])
    np.testing.assert_allclose(result.coupling, coupling)

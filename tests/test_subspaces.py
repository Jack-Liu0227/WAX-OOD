import numpy as np
import pandas as pd
import pytest

from wax import AttributionConfig, OTConfig, PreprocessConfig, UWaXConfig, WaxPipeline
from wax.subspaces import _projected_components


def pipeline(*, p: float = 2.0, q: float = 2.0, max_iter: int = 100) -> WaxPipeline:
    return WaxPipeline(
        preprocess=PreprocessConfig(scaler="none"),
        ot=OTConfig(p=p, q=q),
        attribution=AttributionConfig(),
        uwax=UWaXConfig(restarts=1, max_iter=max_iter, patience=10, random_state=7),
        device="cpu",
    )


def test_feature_group_uwax_conserves_distance_at_every_level() -> None:
    source = pd.DataFrame({"Ni": [0.0, 2.0], "Cr": [0.0, 0.0]})
    target = pd.DataFrame({"Ni": [1.0, 3.0], "Cr": [1.0, 0.0]})
    result = pipeline().analyze(source, target, feature_cols=["Ni", "Cr"])
    uwax = result.uwax({"composition": ["Ni"], "minor": ["Cr"]})
    np.testing.assert_allclose(uwax.subspace_relevance.sum(), result.distance, rtol=1e-09)
    for name, pair in uwax.pair_relevance.items():
        np.testing.assert_allclose(pair.sum(), uwax.subspace_relevance[name], atol=1e-10)
        np.testing.assert_allclose(
            uwax.feature_relevance[name].sum(), uwax.subspace_relevance[name], atol=1e-10
        )
    np.testing.assert_allclose(uwax.orthogonality_error, 0.0, atol=1e-12)


def test_feature_groups_reject_overlap_and_uwax_rejects_non_w2_models() -> None:
    source = pd.DataFrame({"Ni": [0.0, 2.0], "Cr": [0.0, 0.0]})
    target = pd.DataFrame({"Ni": [1.0, 3.0], "Cr": [1.0, 0.0]})
    result = pipeline().analyze(source, target, feature_cols=["Ni", "Cr"])
    with pytest.raises(ValueError, match="overlap"):
        result.uwax({"a": ["Ni"], "b": ["Ni", "Cr"]})
    non_w2 = pipeline(p=1.0, q=2.0).analyze(source, target, feature_cols=["Ni", "Cr"])
    with pytest.raises(ValueError, match="p=q=2"):
        non_w2.uwax({"composition": ["Ni", "Cr"]})


def test_closed_form_uwax_finds_the_dominant_transport_direction() -> None:
    source = pd.DataFrame({"x": [0.0, 0.0], "y": [0.0, 0.0]})
    target = pd.DataFrame({"x": [2.0, 4.0], "y": [0.0, 0.0]})
    with pytest.warns(UserWarning, match="constant features"):
        result = pipeline().analyze(source, target, feature_cols=["x", "y"])
    learned = result.learn_subspaces(n_subspaces=1, subspace_dim=1, r=2.0)
    component = learned.components["S1"][:, 0]
    np.testing.assert_allclose(abs(component[0]), 1.0, atol=1e-08)
    np.testing.assert_allclose(component[1], 0.0, atol=1e-08)
    np.testing.assert_allclose(learned.subspace_relevance.sum(), result.distance, atol=1e-09)
    np.testing.assert_allclose(learned.orthogonality_error, 0.0, atol=1e-10)
    assert learned.metadata["method"] == "closed_form"


def test_closed_form_direction_matches_projected_optimization_for_r2_c1() -> None:
    source = pd.DataFrame({"x": [0.0, 0.0], "y": [0.0, 0.0]})
    target = pd.DataFrame({"x": [2.0, 4.0], "y": [0.0, 0.0]})
    with pytest.warns(UserWarning, match="constant features"):
        result = pipeline(max_iter=500).analyze(source, target, feature_cols=["x", "y"])
    closed = result.learn_subspaces(n_subspaces=1, subspace_dim=1, r=2.0)
    numerical, _ = _projected_components(result, [1], result._uwax_config, r=2.0)
    np.testing.assert_allclose(
        abs(float(closed.components["S1"][:, 0] @ numerical["S1"][:, 0])), 1.0, atol=0.001
    )


def test_projected_uwax_returns_orthogonal_reproducible_subspaces() -> None:
    source = pd.DataFrame({"f1": [0.0, 1.0, 2.0], "f2": [0.0, 0.2, 0.1], "f3": [0.0, 1.0, 0.0]})
    target = pd.DataFrame({"f1": [1.0, 2.5, 3.0], "f2": [0.5, 0.1, 0.4], "f3": [0.2, 1.5, 0.3]})
    result = pipeline(max_iter=50).analyze(source, target, feature_cols=["f1", "f2", "f3"])
    first = result.learn_subspaces(n_subspaces=2, subspace_dim=1, r=3.0)
    second = result.learn_subspaces(n_subspaces=2, subspace_dim=1, r=3.0)
    stacked_first = np.column_stack([first.components["S1"], first.components["S2"]])
    stacked_second = np.column_stack([second.components["S1"], second.components["S2"]])
    np.testing.assert_allclose(stacked_first.T @ stacked_first, np.eye(2), atol=1e-08)
    np.testing.assert_allclose(np.abs(stacked_first), np.abs(stacked_second), atol=1e-08)
    np.testing.assert_allclose(first.subspace_relevance.sum(), result.distance, atol=1e-08)
    assert first.subspace_relevance["S1"] >= first.subspace_relevance["S2"]
    assert first.metadata["method"] == "projected_adam"

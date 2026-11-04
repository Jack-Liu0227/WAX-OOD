import numpy as np
import pandas as pd
import pytest
import torch

from wax import OTConfig, PreprocessConfig, UWaXConfig, WaxPipeline
from wax.ot import solve_transport

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


def test_sinkhorn_cpu_and_gpu_agree() -> None:
    source = np.array([[0.0], [2.0]])
    target = np.array([[1.0], [3.0]])
    weights = np.array([0.5, 0.5])
    config = OTConfig(solver="sinkhorn", reg=0.5, tol=1e-08)
    cpu = solve_transport(source, target, weights, weights, config, device="cpu")
    gpu = solve_transport(source, target, weights, weights, config, device="cuda")
    np.testing.assert_allclose(gpu.distance, cpu.distance, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(gpu.coupling, cpu.coupling, rtol=1e-07, atol=1e-09)


def test_wax_and_general_uwax_run_on_gpu_and_preserve_invariants() -> None:
    source = pd.DataFrame({"f1": [0.0, 1.0, 2.0], "f2": [0.0, 0.2, 0.1], "f3": [0.0, 1.0, 0.0]})
    target = pd.DataFrame({"f1": [1.0, 2.5, 3.0], "f2": [0.5, 0.1, 0.4], "f3": [0.2, 1.5, 0.3]})
    common = {
        "preprocess": PreprocessConfig(scaler="none"),
        "ot": OTConfig(),
        "uwax": UWaXConfig(restarts=1, max_iter=30, patience=8, random_state=3),
    }
    cpu = WaxPipeline(**common, device="cpu").analyze(
        source, target, feature_cols=["f1", "f2", "f3"]
    )
    gpu = WaxPipeline(**common, device="cuda").analyze(
        source, target, feature_cols=["f1", "f2", "f3"]
    )
    np.testing.assert_allclose(gpu.distance, cpu.distance, rtol=1e-10)
    np.testing.assert_allclose(gpu.feature_relevance, cpu.feature_relevance, rtol=1e-08, atol=1e-10)
    learned = gpu.learn_subspaces(n_subspaces=2, subspace_dim=1, r=3.0)
    np.testing.assert_allclose(learned.subspace_relevance.sum(), gpu.distance, atol=1e-08)
    assert learned.orthogonality_error < 1e-08
    assert learned.metadata["device"].startswith("cuda")

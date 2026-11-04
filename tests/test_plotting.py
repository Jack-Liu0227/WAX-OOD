import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from wax import OTConfig, PreprocessConfig, UWaXConfig, WaxPipeline


def test_all_plotting_entrypoints_return_matplotlib_objects() -> None:
    source = pd.DataFrame({"Ni": [0.0, 2.0], "Cr": [0.0, 0.0]}, index=["s1", "s2"])
    target = pd.DataFrame({"Ni": [1.0, 3.0], "Cr": [1.0, 0.0]}, index=["t1", "t2"])
    result = WaxPipeline(
        preprocess=PreprocessConfig(scaler="none"),
        ot=OTConfig(),
        uwax=UWaXConfig(restarts=1, max_iter=20),
        device="cpu",
    ).analyze(source, target, feature_cols=["Ni", "Cr"])
    uwax = result.uwax({"composition": ["Ni"], "minor": ["Cr"]})
    outputs = [
        result.plot_feature_relevance(),
        result.plot_sample_relevance(side="source"),
        result.plot_pair_relevance(),
        uwax.plot_subspace_relevance(),
        uwax.plot_projection("composition"),
    ]
    for figure, axes in outputs:
        assert isinstance(figure, plt.Figure)
        assert axes.figure is figure
        plt.close(figure)

import runpy
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from matplotlib.figure import Figure
from matplotlib.text import Text

ROOT = Path(__file__).resolve().parents[1]
PLOT_DIR = ROOT / "manuscript" / "paper" / "plot"
FIGURES = ["Figure_2", "Figure_3", "Figure_5", "Figure_6", "Figure_7"] + [
    f"Figure_S{i}" for i in range(2, 22)
]


def source_directory(figure_id: str) -> Path:
    direct = PLOT_DIR / figure_id
    if direct.is_dir() and (direct / f"{figure_id}.yaml").is_file():
        return direct
    for directory in sorted(PLOT_DIR.glob("Figure_*")):
        for config_path in directory.glob("*.yaml"):
            try:
                config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
            except (OSError, yaml.YAMLError):
                continue
            if config.get("figure_id") == figure_id:
                return directory
    pytest.skip(f"updated manuscript source does not publish an independent {figure_id} bundle")


@pytest.fixture(autouse=True)
def isolated_plot_style():
    with mpl.rc_context():
        yield


def test_aggregate_entrypoint_uses_current_source_numbering() -> None:
    namespace = runpy.run_path(str(PLOT_DIR / "reproduce_all.py"))
    assert namespace["FIGURES"] == FIGURES


@pytest.mark.parametrize("figure_id", FIGURES)
def test_each_figure_has_independent_yaml_and_local_data(figure_id: str) -> None:
    directory = source_directory(figure_id)
    config = yaml.safe_load((directory / f"{figure_id}.yaml").read_text(encoding="utf-8"))
    assert config.get("figure_id", config.get("figure")) == figure_id
    family = config["font"]["family"] if "font" in config else config["typography"]["font_family"]
    assert family in (["Times New Roman"], "Times New Roman")
    for key, relative in config.get("data", {}).items():
        if key in {"mae_column", "n_column"}:
            continue
        source = (directory / relative).resolve()
        assert source.is_file(), source
        assert directory.resolve() in source.parents
    manifest = yaml.safe_load((directory / "source_manifest.yaml").read_text(encoding="utf-8"))
    inputs = manifest.get("source_data")
    if inputs is None:
        inputs = [{"path": f"source_data/{name}"} for name in manifest["files"]]
    assert inputs
    for item in inputs:
        source = (directory / item["path"]).resolve()
        assert source.is_file(), source
        assert directory.resolve() in source.parents


def test_no_shared_plot_support_directory() -> None:
    assert not (PLOT_DIR / "_support").exists()


@pytest.mark.parametrize(("figure_id", "module_suffix"), [("Figure_2", "2"), ("Figure_S2", "S2")])
def test_occupancy_marker_step_is_yaml_controlled(figure_id: str, module_suffix: str) -> None:
    """The plotted marker spacing comes from YAML and never truncates the sweep curves."""
    directory = source_directory(figure_id)
    namespace = runpy.run_path(
        str(directory / f"plot_figure_{module_suffix}.py"),
        run_name=f"{figure_id}_occupancy_step_test",
    )
    config = namespace["load_config"](directory / f"{figure_id}.yaml")
    step = float(config["plot"]["occupancy"]["point_step"])
    assert step == pytest.approx(0.05)
    q = np.round(np.arange(0.4, 0.951, 0.01), 10)
    mask = namespace["_occupancy_point_mask"](q, step)
    assert q[mask].size == 12
    np.testing.assert_allclose(q[mask], np.round(np.arange(0.4, 0.951, 0.05), 10))
    with pytest.raises(ValueError, match="point_step"):
        namespace["_occupancy_point_mask"](q, 0.0)


def test_figure_2b_curve_and_markers_use_the_configured_quantile_sweep() -> None:
    directory = PLOT_DIR / "Figure_2"
    namespace = runpy.run_path(
        str(directory / "plot_figure_2.py"), run_name="Figure_2_occupancy_step_render_test"
    )
    config = namespace["load_config"](directory / "Figure_2.yaml")
    figure = namespace["build_figure"](config)
    try:
        source = namespace["_occupancy_frame"](config)
        expected_q = np.arange(0.5, 0.951, 0.05)
        np.testing.assert_allclose(source["q"], expected_q)
        axis = figure.axes[1]
        markers = axis.collections[1].get_offsets()
        np.testing.assert_allclose(markers[:, 0], expected_q)
        np.testing.assert_allclose(markers[:, 1], source["observed_count"])
        curve = next(
            line
            for line in axis.lines
            if len(line.get_xdata()) == 500
            and line.get_color() == config["plot"]["occupancy"]["observed_color"]
        )
        curve_q, curve_y = (curve.get_xdata(), curve.get_ydata())
        assert len(source) == len(markers) == 10
        np.testing.assert_allclose(
            np.interp(expected_q, curve_q, curve_y), source["observed_count"], atol=0.002
        )
        assert (source["observed_minus_expected"] > 0).sum() == 1
    finally:
        plt.close(figure)


def test_figure_2b_rejects_a_source_sweep_with_different_spacing() -> None:
    directory = PLOT_DIR / "Figure_2"
    namespace = runpy.run_path(str(directory / "plot_figure_2.py"))
    config = namespace["load_config"](directory / "Figure_2.yaml")
    config["data"]["panel_b"] = "source_data/Figure_2b.csv"
    with pytest.raises(ValueError, match="configured occupancy sweep"):
        namespace["build_figure"](config)
    plt.close("all")


@pytest.mark.parametrize("figure_id", FIGURES)
def test_rendered_text_uses_bundle_typography(
    figure_id: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = source_directory(figure_id)
    suffix = figure_id.removeprefix("Figure_")
    namespace = runpy.run_path(
        str(directory / f"plot_figure_{suffix}.py"), run_name=f"{figure_id}_font_test"
    )
    config = yaml.safe_load((directory / f"{figure_id}.yaml").read_text(encoding="utf-8"))
    output = tmp_path / f"{figure_id}.png"
    saved_figures = []
    original_savefig = Figure.savefig

    def savefig(figure, filename, *args, **kwargs):
        saved_figures.append(figure)
        return original_savefig(figure, filename, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", savefig)
    namespace["render"](output=output, dpi=600)
    assert output.is_file() and output.stat().st_size > 0
    assert saved_figures
    figure = saved_figures[0]
    try:
        texts = figure.findobj(Text)
        assert texts
        assert {tuple(text.get_fontfamily()) for text in texts} == {("Times New Roman",)}
        font = config.get("font", config.get("typography"))
        base_size = font.get("base_size", font.get("size"))
        assert mpl.rcParams["font.size"] == pytest.approx(base_size)
        assert all(np.isfinite(text.get_fontsize()) and text.get_fontsize() > 0 for text in texts)
        if figure_id == "Figure_3":
            config_heatmap = config["plot"]["heatmap"]
            annotation_texts = [
                text
                for axis in figure.axes
                if axis.images
                for text in axis.texts
                if text.get_text().replace(".", "", 1).isdigit()
            ]
            assert annotation_texts
            assert {round(text.get_fontsize(), 2) for text in annotation_texts} == {
                float(config_heatmap["annotation_fontsize"])
            }
            assert {text.get_fontweight() for text in annotation_texts} == {
                config_heatmap["annotation_fontweight"]
            }
        if figure_id == "Figure_2":
            assert all(axis.get_title() == "" for axis in figure.axes)
            expected_legends = config["legends"]["figure_bottom"]
            assert len(figure.legends) == len(expected_legends)
            for legend, key in zip(figure.legends, ("task", "protocol"), strict=True):
                specification = expected_legends[key]
                assert legend.get_title().get_fontsize() == specification["title_fontsize"]
                assert all(
                    text.get_fontsize() == specification["fontsize"] for text in legend.get_texts()
                )
    finally:
        plt.close(figure)

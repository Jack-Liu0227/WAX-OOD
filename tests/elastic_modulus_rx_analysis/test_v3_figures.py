from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
from PIL import Image, ImageStat

from scripts.elastic_modulus_rx_analysis.config import load_config
from scripts.elastic_modulus_rx_analysis.workflow import run_analysis, smoke_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_v3_formal_figures_are_png_600dpi_nonblank_and_source_backed(tmp_path: Path) -> None:
    config = load_config(PROJECT_ROOT / "configs" / "elastic_modulus_rx_analysis.yaml")
    config = smoke_config(replace(config, output_dir=tmp_path / "elastic_modulus_rx_analysis"))
    output = run_analysis(config, smoke=True)
    expected = []
    for profile in ("ofm", "composition"):
        expected.extend(
            [
                output / profile / "figures" / "rx_ry_all_protocols_raw.png",
                output / profile / "figures" / "rx_ry_core_protocols_raw.png",
                output / profile / "figures" / "matbench_loco_folds_raw.png",
                output / profile / "figures" / "rx_vs_random_cv_r2.png",
                output / profile / "figures" / "rx_vs_random_cv_nrmse.png",
            ]
        )
        assert len(pd.read_csv(output / profile / "csv" / "fold_rx_ry.csv")) == 240
        assert len(pd.read_csv(output / profile / "csv" / "matbench_loco_folds.csv")) == 100
    expected.extend(
        [
            output / "comparison" / "figures" / "extra_rx_representation_comparison_raw.png",
            output / "comparison" / "figures" / "paired_model_metric_differences_raw.png",
            output / "comparison" / "figures" / "loco_rx_distribution_by_representation_raw.png",
            output / "comparison" / "figures" / "high_k_high_g_element_frequency.png",
            output / "comparison" / "figures" / "high_k_high_g_chemical_systems.png",
            output / "comparison" / "figures" / "high_k_high_g_diversity_vs_database.png",
        ]
    )
    assert len(expected) == 16
    assert set(output.rglob("*.png")) == set(expected)
    for path in expected:
        assert path.stat().st_size > 0
        with Image.open(path) as image:
            assert image.format == "PNG"
            assert all(abs(value - 600) < 1 for value in image.info["dpi"])
            assert ImageStat.Stat(image.convert("L")).var[0] > 1e-6
    assert (output / "comparison" / "chemistry" / "element_frequency.csv").is_file()
    assert (output / "comparison" / "chemistry" / "chemical_system_frequency.csv").is_file()
    assert (output / "comparison" / "chemistry" / "diversity_vs_database.csv").is_file()

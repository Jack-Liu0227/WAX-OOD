"""Synthetic tests for standalone manuscript bundle packaging and v12 -> v13 manuscript update."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest
import yaml
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from PIL import Image

from scripts._shared.io import sha256
from scripts.campaign._manuscript_plot_templates import GENERIC_TABLE_SCRIPT
from scripts.campaign.manuscript_package_io import package_figure_bundle, package_table_bundle
from scripts.reproduce.update_v12_manuscript import update_v12_to_v13


def _make_dummy_png(path: Path, *, dpi: int = 150, color: tuple[int, int, int] = (32, 96, 160)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 48), color=color)
    img.save(path, format="PNG", dpi=(dpi, dpi))


_SYNTH_FIG_SCRIPT = """from __future__ import annotations
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

FIGURE_DIR = Path(__file__).resolve().parent

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=FIGURE_DIR / "Figure_Synth.yaml")
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    df = pd.read_csv(FIGURE_DIR / cfg["source_csv"])
    repro = FIGURE_DIR / "reproduced"
    repro.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.0, 2.0), dpi=args.dpi)
    ax.plot(df["x"], df["y"])
    out_png = repro / cfg["filename"]
    fig.savefig(out_png, dpi=args.dpi, format="png")
    plt.close(fig)

if __name__ == "__main__":
    main()
"""


def test_package_figure_and_table_bundles_run_standalone(tmp_path: Path) -> None:
    fig_dir = tmp_path / "Figure" / "Figure_Synth"
    raw_src = tmp_path / "raw_metric.csv"
    src_df = pd.DataFrame({"x": [0.0, 1.0, 2.0], "y": [0.2, 0.5, 0.9]})
    src_df.to_csv(raw_src, index=False)

    res_fig = package_figure_bundle(
        fig_dir,
        figure_id="Figure_Synth",
        yaml_config={
            "figure_id": "Figure_Synth",
            "source_csv": "source_data/synth.csv",
            "filename": "Figure_Synth.png",
        },
        script_source=_SYNTH_FIG_SCRIPT,
        readme_text="# Figure_Synth",
        caption_text="Synthetic figure | Example caption.",
        source_tables={"synth.csv": src_df},
        workbook_sheets={"SynthData": src_df},
        upstream_paths=[raw_src],
        dpi=600,
    )
    fig_png = fig_dir / res_fig["figure"]
    assert fig_png.exists() and fig_png.suffix == ".png" and fig_png.stat().st_size > 0
    with Image.open(fig_png) as im:
        assert round(im.info.get("dpi", (0, 0))[0]) == 600
    assert not list(fig_dir.rglob("*.pdf"))
    assert not list(fig_dir.rglob("*.svg"))

    tbl_dir = tmp_path / "Table" / "Table_Synth"
    tbl_df = pd.DataFrame({"Metric": ["alpha", "beta"], "Score": [0.123, 0.456]})
    res_tbl = package_table_bundle(
        tbl_dir,
        table_id="Table_Synth",
        yaml_config={
            "table_id": "Table_Synth",
            "data": {"raw_table": "source_data/raw.csv"},
            "sheet_name": "Table_Synth",
            "assertions": {"exact_rows": 2},
        },
        script_source=GENERIC_TABLE_SCRIPT.format(table_id="Table_Synth"),
        readme_text="# Table_Synth",
        markdown_text="| Metric | Score |\n|---|---|\n| alpha | 0.123 |",
        raw_tables={"raw.csv": tbl_df},
        workbook_sheets={"Table_Synth": tbl_df},
        upstream_paths=[raw_src],
    )
    assert (tbl_dir / res_tbl["table_csv"]).exists()
    assert (tbl_dir / res_tbl["table_xlsx"]).exists()
    with zipfile.ZipFile(tbl_dir / res_tbl["table_xlsx"], "r") as zf:
        assert "xl/worksheets/sheet1.xml" in zf.namelist()

    clean_env = dict(os.environ)
    clean_env["PYTHONPATH"] = ""
    elsewhere = tmp_path / "external_cwd"
    elsewhere.mkdir()
    subprocess.run(
        [sys.executable, "-B", str(fig_dir / "plot_figure_synth.py"), "--dpi", "600"],
        cwd=elsewhere,
        env=clean_env,
        check=True,
    )
    subprocess.run(
        [sys.executable, "-B", str(tbl_dir / "build_table_synth.py")],
        cwd=elsewhere,
        env=clean_env,
        check=True,
    )
    assert (fig_dir / "reproduced" / "Figure_Synth.png").exists()
    assert (tbl_dir / "reproduced" / "Table_Synth.csv").exists()
    assert (tbl_dir / "reproduced" / "Table_Synth.xlsx").exists()

    prov = json.loads((fig_dir / "source_data" / "provenance.json").read_text(encoding="utf-8"))
    manifest = yaml.safe_load((fig_dir / "source_manifest.yaml").read_text(encoding="utf-8"))
    assert prov["bundle_id"] == "Figure_Synth"
    assert manifest["figure_id"] == "Figure_Synth"
    assert manifest["active_render"]["figure_sha256"] == sha256(fig_png)


def _build_synthetic_v12_and_assets(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    assets = tmp_path / "manuscript_SA_BO"
    campaign = tmp_path / "strategy_comparison"
    campaign.mkdir(parents=True, exist_ok=True)
    fp = "synthetic-fingerprint-1234"
    (campaign / "manifest.json").write_text(
        json.dumps({"fingerprint": fp, "finished_runs": 420}), encoding="utf-8"
    )
    assets.mkdir(parents=True, exist_ok=True)
    (assets / "bundle_index.json").write_text(
        json.dumps({"campaign_fingerprint": fp}), encoding="utf-8"
    )

    t5 = pd.DataFrame(
        [
            {
                "Strategy": "Standard BO",
                "ID AUC": 0.2500,
                "OOD AUC": 0.1950,
                "CatBoost OOD AUC": 0.2050,
                "RF OOD AUC": 0.1850,
                "OOD Top-5% Recall (%)": 38.00,
                "90% Coverage (%)": 40.0,
                "Bins in 85-95% (/90)": 7,
                "Width / d_y": 1.90,
                "Wins vs BO-EI (/120)": 0,
                "OOD Wins vs BO-EI (/90)": 0,
            },
            {
                "Strategy": "Full Set-Level SA-BO",
                "ID AUC": 0.2810,
                "OOD AUC": 0.2120,
                "CatBoost OOD AUC": 0.2320,
                "RF OOD AUC": 0.1920,
                "OOD Top-5% Recall (%)": 42.50,
                "90% Coverage (%)": 92.5,
                "Bins in 85-95% (/90)": 36,
                "Width / d_y": 88.00,
                "Wins vs BO-EI (/120)": 80,
                "OOD Wins vs BO-EI (/90)": 58,
            },
        ]
    )
    t6 = pd.DataFrame(
        [
            {
                "Model": model,
                "Strategy": strat,
                "OOD Discovery AUC": val,
                "MAE Reduction (%)": mae,
                "90% Coverage (%)": 92.0,
                "Width / d_y": wid,
                "Winkler / d_y": 30.0,
                "Paired Contrast": "Reference" if "grid" in strat else "vs Prior",
                "Mean OOD Gain": gain,
                "BH Wins (/45)": 0,
                "BH Losses (/45)": 0,
            }
            for model, rows in (
                (
                    "CatBoost ensemble",
                    [
                        ("Set Ry (grid CV)", 0.2200, -28.0, 42.0, 0.0),
                        ("Set Ry calibration", 0.2210, -27.5, 170.0, 0.0010),
                        ("Set Ry bidirectional", 0.2205, -24.5, 65.0, -0.0005),
                    ],
                ),
                (
                    "Random forest",
                    [
                        ("Set Ry (grid CV)", 0.1800, -0.4, 10.0, 0.0),
                        ("Set Ry calibration", 0.1810, -0.3, 10.8, 0.0010),
                        ("Set Ry bidirectional", 0.1820, 1.9, 14.0, 0.0010),
                    ],
                ),
            )
            for strat, val, mae, wid, gain in rows
        ]
    )
    t7 = pd.DataFrame(
        [
            {
                "Task": "Synth-Task-A",
                "Domain": "Toy",
                "Representation": "Comp",
                "Samples": 100,
                "Features": 8,
                "Top-5% Count": 5,
                "Cases": 4,
                "S1": 1,
                "S2": 1,
                "S3": 1,
                "Random": 1,
                "Budget": 20,
                "Campaign Runs": 420,
            }
        ]
    )
    ts14 = pd.DataFrame(
        [
            {
                "Task": "Synth-Task-A",
                "Model": "CatBoost",
                "Strategy": "Set Ry calibration",
                "OOD AUC": 0.3500,
                "OOD Top-5% Recall (%)": 70.0,
                "90% Coverage (%)": 92.0,
                "Width / d_y": 8.0,
            }
        ]
    )
    for rel, df in (
        ("Table/Table_5/Table_5.csv", t5),
        ("Table/Table_6/Table_6.csv", t6),
        ("Table/Table_7/Table_7.csv", t7),
        ("TableS/Table_S14/Table_S14.csv", ts14),
    ):
        p = assets / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)

    figures = [
        ("Figure/Figure_6", "Fig. 6 | Synthetic figure 6 caption.", (10, 20, 30)),
        ("FigureS/Figure_S3", "Supplementary Fig. S3 | Synthetic.", (40, 50, 60)),
        ("FigureS/Figure_S4", "Supplementary Fig. S4 | Synthetic.", (70, 80, 90)),
        ("FigureS/Figure_S5", "Supplementary Fig. S5 | Synthetic.", (100, 110, 120)),
        ("FigureS/Figure_S6", "Supplementary Fig. S6 | Synthetic.", (130, 140, 150)),
        ("FigureS/Figure_S7", "Supplementary Fig. S7 | Synthetic.", (160, 170, 180)),
    ]
    for rel, cap, color in figures:
        d = assets / rel
        _make_dummy_png(d / f"{d.name}.png", color=color)
        (d / "caption.md").write_text(cap, encoding="utf-8")

    src_docx = tmp_path / "draft_v12.docx"
    out_docx = tmp_path / "draft_v13.docx"
    doc = Document()
    doc.add_paragraph("V9 review key — black: retained v8")
    p_fld = doc.add_paragraph("Header page ")
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    p_fld._p.append(fld)
    retained_png = tmp_path / "retained_fig1.png"
    _make_dummy_png(retained_png, color=(200, 10, 10))
    doc.add_paragraph().add_run().add_picture(str(retained_png), width=Inches(1.0))

    doc.add_paragraph("Bayesian optimization (BO) relies on surrogate predictions.")
    doc.add_paragraph("We ask three linked questions: ...")
    doc.add_paragraph("2.5 Planned independent confirmation", style="Heading 2")
    doc.add_paragraph("The configuration was developed using Ti-UTS, Al-UTS and Ti-El.")
    doc.add_paragraph("[Fig. 6 — planned] Waiting for data.")
    doc.add_paragraph("The ablation separates statistical reliability from decision utility.")
    doc.add_paragraph("Scenarios and campaign design")
    doc.add_paragraph("At each round, 13 internal rehearsals are performed.")
    doc.add_paragraph("[Repository for the campaign code, pending]")
    tbl = doc.add_table(rows=3, cols=4)
    for row_i, vals in enumerate(
        [
            ("Item", "Content", "Status", "Needs"),
            ("Fig. 6", "Confirmation", "To run", "E7, E8"),
            ("SI", "Existing S1-S14 notes", "In hand", "Done v12"),
        ]
    ):
        for col_i, val in enumerate(vals):
            tbl.rows[row_i].cells[col_i].text = val
    doc.add_paragraph("Optional analysis, moved to Appendix B task N3:")
    doc.add_paragraph("Editorial note (v8). Synthetic working notes.")
    doc.save(src_docx)
    return src_docx, out_docx, assets, campaign


def test_update_v12_to_v13_preserves_fields_and_source_docx(tmp_path: Path) -> None:
    src_docx, out_docx, assets, campaign = _build_synthetic_v12_and_assets(tmp_path)
    src_digest = sha256(src_docx)

    summary = update_v12_to_v13(
        source_docx=src_docx,
        output_docx=out_docx,
        assets_dir=assets,
        campaign_dir=campaign,
        render=False,
    )
    assert sha256(src_docx) == src_digest
    assert Path(summary["backup"]).exists()
    assert out_docx.exists()
    assert summary["field_count_before"] == 1
    assert summary["field_count_after"] == 1
    assert summary["retained_media_count"] == 1
    assert summary["total_media_after"] == 7
    assert summary["status"] == "complete"

    updated = Document(out_docx)
    texts = [p.text for p in updated.paragraphs]
    assert any("Table 5 | Expanded 15-task benchmark summary" in t for t in texts)
    assert any("Table 6 | Comparison of preserved grid CV" in t for t in texts)
    assert any("Table 7 | Expanded 15-task benchmark matrix specification" in t for t in texts)
    assert any("2.6 Planned independent confirmation (E8)" in t for t in texts)
    assert any("Supplementary Table S14 |" in t for t in texts)
    app_tbl = next(t for t in updated.tables if t.rows[0].cells[0].text.strip() == "Item")
    assert app_tbl.rows[1].cells[2].text.strip() == "Done v13"

    # Fingerprint mismatch fails loudly without writing output.
    (campaign / "manifest.json").write_text(
        json.dumps({"fingerprint": "other-fp", "finished_runs": 420}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="fingerprint differs"):
        update_v12_to_v13(
            source_docx=src_docx,
            output_docx=tmp_path / "should_not_exist.docx",
            assets_dir=assets,
            campaign_dir=campaign,
            render=False,
        )

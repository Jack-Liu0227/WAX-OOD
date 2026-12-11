"""Update SA-BO-Paper-draft-v12.docx into v13 using verified manuscript_SA_BO bundles."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

from scripts._shared.io import atomic_json, sha256
from scripts.reproduce.update_campaign_manuscript import field_snapshot, render_word

DEFAULT_SOURCE_DOCX = Path(
    r"D:\XJTU\已完成论文数据汇总\Nature Materials\SA-BO\SA-BO-Paper-draft-v12.docx"
)
DEFAULT_OUTPUT_DOCX = Path(
    r"D:\XJTU\已完成论文数据汇总\Nature Materials\SA-BO\SA-BO-Paper-draft-v13.docx"
)
DEFAULT_ASSETS = Path("output/campaign/manuscript_SA_BO")
DEFAULT_CAMPAIGN = Path("output/campaign/strategy_comparison")


def _set_cell_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side, sz, color in (
        ("top", "8", "44546A"),
        ("bottom", "8", "44546A"),
        ("insideH", "4", "D0D7DE"),
        ("left", "0", "FFFFFF"),
        ("right", "0", "FFFFFF"),
        ("insideV", "0", "FFFFFF"),
    ):
        el = OxmlElement(f"w:{side}")
        if sz == "0":
            el.set(qn("w:val"), "none")
        else:
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), sz)
            el.set(qn("w:space"), "0")
            el.set(qn("w:color"), color)
        borders.append(el)
    tbl_pr.append(borders)


def _shade_cell(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tc_pr.append(shd)


def _insert_para_before(
    anchor: Any,
    text: str,
    *,
    style: str | None = None,
    size_pt: float = 10.5,
    bold: bool = False,
    keep_together: bool = False,
    keep_with_next: bool = False,
) -> Any:
    para = anchor.insert_paragraph_before("")
    if style:
        para.style = style
    para.paragraph_format.keep_together = keep_together
    para.paragraph_format.keep_with_next = keep_with_next
    if text:
        run = para.add_run(text)
        run.font.name = "Times New Roman"
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    return para


def _set_cell_width_in(cell: Any, width_in: float) -> None:
    cell.width = Inches(width_in)
    tc_pr = cell._tc.get_or_add_tcPr()
    for existing in tc_pr.findall(qn("w:tcW")):
        tc_pr.remove(existing)
    tc_w = OxmlElement("w:tcW")
    tc_w.set(qn("w:w"), str(round(width_in * 1440)))
    tc_w.set(qn("w:type"), "dxa")
    tc_pr.append(tc_w)


def _replace_cell_text(cell: Any, text: str, size_pt: float = 9.0) -> None:
    for para in cell.paragraphs[1:]:
        para._p.getparent().remove(para._p)
    p = cell.paragraphs[0]
    for run in p.runs:
        run.text = ""
        run.font.highlight_color = None
    run = p.runs[0] if p.runs else p.add_run("")
    run.text = text
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.font.highlight_color = None
    run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)


def _insert_table_before(
    document: Any,
    anchor: Any,
    df: pd.DataFrame,
    *,
    font_size_pt: float = 8.5,
    keep_together: bool = False,
    col_widths_in: tuple[float, ...] | None = None,
) -> Any:
    headers = [str(c) for c in df.columns]
    table = document.add_table(rows=1, cols=len(headers))
    _set_cell_borders(table)
    if col_widths_in is not None:
        if len(col_widths_in) != len(headers):
            raise ValueError(f"Expected {len(headers)} column widths, got {len(col_widths_in)}")
        table.autofit = False
        tbl_pr = table._tbl.tblPr
        tbl_w = OxmlElement("w:tblW")
        tbl_w.set(qn("w:w"), str(round(sum(col_widths_in) * 1440)))
        tbl_w.set(qn("w:type"), "dxa")
        tbl_pr.append(tbl_w)
        tbl_layout = OxmlElement("w:tblLayout")
        tbl_layout.set(qn("w:type"), "fixed")
        tbl_pr.append(tbl_layout)
        cell_mar = OxmlElement("w:tblCellMar")
        for side, w_dxa in (("left", "45"), ("right", "45"), ("top", "20"), ("bottom", "20")):
            mar = OxmlElement(f"w:{side}")
            mar.set(qn("w:w"), w_dxa)
            mar.set(qn("w:type"), "dxa")
            cell_mar.append(mar)
        tbl_pr.append(cell_mar)
        for grid_col, w_in in zip(table._tbl.tblGrid.findall(qn("w:gridCol")), col_widths_in, strict=True):
            grid_col.set(qn("w:w"), str(round(w_in * 1440)))
    else:
        table.autofit = True
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(repeat)

    for idx, heading in enumerate(headers):
        cell = table.rows[0].cells[idx]
        if col_widths_in is not None:
            _set_cell_width_in(cell, col_widths_in[idx])
        _shade_cell(cell, "E8EEF5")
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        run = p.add_run(heading)
        run.font.name = "Times New Roman"
        run.font.size = Pt(font_size_pt)
        run.font.bold = True
        run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    for row_idx, row in enumerate(df.itertuples(index=False, name=None), start=1):
        tr = table.add_row()
        no_split = OxmlElement("w:cantSplit")
        tr._tr.get_or_add_trPr().append(no_split)
        for col_idx, val in enumerate(row):
            cell = tr.cells[col_idx]
            if col_widths_in is not None:
                _set_cell_width_in(cell, col_widths_in[col_idx])
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5)
            p.paragraph_format.space_after = Pt(1.5)
            if keep_together and row_idx < len(df):
                p.paragraph_format.keep_with_next = True
            run = p.add_run("" if pd.isna(val) else str(val))
            run.font.name = "Times New Roman"
            run.font.size = Pt(font_size_pt)
            run.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    anchor._p.addprevious(table._tbl)
    return table


def _insert_picture_before(anchor: Any, image_path: Path, *, width_in: float = 6.3) -> Any:
    para = anchor.insert_paragraph_before("")
    para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para.paragraph_format.space_before = Pt(4)
    para.paragraph_format.space_after = Pt(2)
    para.paragraph_format.keep_with_next = True
    para.add_run().add_picture(str(image_path), width=Inches(width_in))
    return para


def _find_one(document: Any, prefix: str) -> Any:
    matches = [p for p in document.paragraphs if p.text.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 paragraph starting with {prefix!r}, found {len(matches)}")
    return matches[0]


def _render_pages_png_only(docx_path: Path, rendered_dir: Path) -> dict[str, Any]:
    if rendered_dir.exists():
        shutil.rmtree(rendered_dir)
    rendered_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        layout = render_word(docx_path, Path(tmp))
        pages = []
        for idx, src_png in enumerate(layout["pages"], start=1):
            dst = rendered_dir / f"page-{idx}.png"
            shutil.copy2(src_png, dst)
            pages.append(dst.as_posix())
        return {
            "renderer": layout["renderer"],
            "word_fields": layout["word_fields"],
            "page_count": len(pages),
            "pages": pages,
            "visual_review": "pending",
        }


def update_v12_to_v13(
    *,
    source_docx: Path = DEFAULT_SOURCE_DOCX,
    output_docx: Path = DEFAULT_OUTPUT_DOCX,
    assets_dir: Path = DEFAULT_ASSETS,
    campaign_dir: Path = DEFAULT_CAMPAIGN,
    render: bool = True,
) -> dict[str, Any]:
    bundle_index = json.loads((assets_dir / "bundle_index.json").read_text(encoding="utf-8"))
    manifest = json.loads((campaign_dir / "manifest.json").read_text(encoding="utf-8"))
    if bundle_index["campaign_fingerprint"] != manifest["fingerprint"]:
        raise ValueError("manuscript_SA_BO fingerprint differs from strategy_comparison/manifest.json")

    t5 = pd.read_csv(assets_dir / "Table/Table_5/Table_5.csv")
    t6 = pd.read_csv(assets_dir / "Table/Table_6/Table_6.csv")
    t7 = pd.read_csv(assets_dir / "Table/Table_7/Table_7.csv")
    ts14 = pd.read_csv(assets_dir / "TableS/Table_S14/Table_S14.csv")

    t5_idx = t5.set_index("Strategy")
    t6_idx = t6.set_index(["Model", "Strategy"])
    cb_grid = t6_idx.loc[("CatBoost ensemble", "Set Ry (grid CV)")]
    cb_cont = t6_idx.loc[("CatBoost ensemble", "Set Ry calibration")]
    cb_bidir = t6_idx.loc[("CatBoost ensemble", "Set Ry bidirectional")]
    rf_grid = t6_idx.loc[("Random forest", "Set Ry (grid CV)")]
    rf_cont = t6_idx.loc[("Random forest", "Set Ry calibration")]
    rf_bidir = t6_idx.loc[("Random forest", "Set Ry bidirectional")]
    sa_bo_row = t5_idx.loc["Full Set-Level SA-BO"]
    ei_row = t5_idx.loc["Standard BO"]

    backup_dir = assets_dir / "manuscript_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup_path = backup_dir / f"{source_docx.stem}_{stamp}.docx"
    shutil.copy2(source_docx, backup_path)

    before_snap = field_snapshot(source_docx)
    doc = Document(source_docx)

    # 1. Review key
    p_key = _find_one(doc, "V9 review key")
    r_key = p_key.add_run(
        "  |  v13 additions (black Times New Roman): expanded 15-task (45,320-run) benchmark and "
        "continuous/bidirectional Set Ry results from output/campaign/manuscript_SA_BO"
    )
    r_key.font.size = Pt(9.0)
    r_key.font.bold = True

    # 2. Abstract
    p_abs = _find_one(doc, "Bayesian optimization (BO) relies on surrogate predictions")
    r_abs = p_abs.add_run(
        f" In a separate expanded retrospective benchmark of {manifest['finished_runs']:,} campaigns "
        f"across {len(t7)} tasks (the six alloy tasks plus nine Matbench benchmarks), Full Set-Level SA-BO "
        f"achieved mean OOD discovery AUC {sa_bo_row['OOD AUC']:.3f} versus {ei_row['OOD AUC']:.3f} for "
        f"standard BO-EI (winning {int(sa_bo_row['Wins vs BO-EI (/120)'])}/120 cells) with "
        f"{sa_bo_row['90% Coverage (%)']:.1f}% empirical coverage. Comparing preserved seven-point grid CV, "
        "continuous out-of-fold Huber scale fitting, and signed bidirectional isotonic bias across the same "
        f"15 tasks yielded OOD AUCs of {cb_grid['OOD Discovery AUC']:.3f}, {cb_cont['OOD Discovery AUC']:.3f}, "
        f"and {cb_bidir['OOD Discovery AUC']:.3f} with CatBoost and {rf_grid['OOD Discovery AUC']:.3f}, "
        f"{rf_cont['OOD Discovery AUC']:.3f}, and {rf_bidir['OOD Discovery AUC']:.3f} with the random forest; "
        "signed bidirectional calibration reduced post-selection prediction error relative to one-sided fits "
        f"(MAE reduction {rf_bidir['MAE Reduction (%)']:+.2f}% vs {rf_cont['MAE Reduction (%)']:+.2f}% for RF; "
        f"{cb_bidir['MAE Reduction (%)']:+.2f}% vs {cb_cont['MAE Reduction (%)']:+.2f}% for CatBoost) and "
        f"narrowed CatBoost intervals ({cb_bidir['Width / d_y']:.1f} vs {cb_cont['Width / d_y']:.1f} d_y)."
    )
    r_abs.font.name = "Times New Roman"
    r_abs.font.size = Pt(10.5)

    # 3. Introduction Q4
    p_q4 = _find_one(doc, "We ask three linked questions:")
    r_q4 = p_q4.add_run(
        " In addition, Section 2.5 evaluates a 15-task retrospective benchmark extension across six alloy "
        "and nine Matbench datasets comparing grid CV, continuous out-of-fold Huber, and signed "
        "bidirectional Set Ry calibration (45,320 campaigns), prior to external HEA confirmation (Section 2.6)."
    )
    r_q4.font.name = "Times New Roman"
    r_q4.font.size = Pt(10.5)

    # 4. Section 2.5 Expanded 15-task benchmark + Section 2.6 Planned confirmation (E8)
    p_s25 = _find_one(doc, "2.5 Planned independent confirmation")
    p_s25.runs[0].text = "2.5 Expanded 15-task benchmark and continuous/bidirectional Set Ry"
    for extra_run in p_s25.runs[1:]:
        extra_run.text = ""
    p_s25_body = _find_one(doc, "The configuration was developed using Ti-UTS, Al-UTS and Ti-El")
    p_fig6_plan = _find_one(doc, "[Fig. 6 — planned]")

    _insert_para_before(
        p_s25_body,
        f"To test generality beyond the six alloy tasks and compare calibration variants under matched pools, "
        f"we executed an expanded retrospective benchmark across {len(t7)} tasks (6 alloy tasks and 9 Matbench "
        f"OFM/composition tasks; {int(t7['Cases'].sum())} task/scenario cases, 20 shared starting sets, 2 surrogates, "
        f"and 11 selection strategies = {manifest['finished_runs']:,} campaigns; Table 7). Historical grid CV "
        "(Set Ry (grid CV)) and seven unaffected baselines are preserved in the merged bundle, while continuous "
        "out-of-fold Huber scale fitting (Set Ry calibration), signed bidirectional isotonic bias (Set Ry bidirectional), "
        "and Full Set-Level SA-BO were recalculated across all 103 cases (12,360 runs, with one recorded solver-budget "
        "retry at max_nfev = 2,000; Table S18). Added Matbench tasks are retrospective cross-domain extensions rather "
        "than untouched prospective confirmation.",
    )
    _insert_para_before(
        p_s25_body,
        f"Across all 15 tasks (Table 5; Fig. 6a,d), Full Set-Level SA-BO achieved the highest mean OOD discovery AUC "
        f"({sa_bo_row['OOD AUC']:.4f} vs {ei_row['OOD AUC']:.4f} for Standard BO-EI, winning {int(sa_bo_row['Wins vs BO-EI (/120)'])}/120 "
        f"cells overall and {int(sa_bo_row['OOD Wins vs BO-EI (/90)'])}/90 OOD cells) while keeping empirical 90% coverage "
        f"at {sa_bo_row['90% Coverage (%)']:.1f}% (vs {ei_row['90% Coverage (%)']:.1f}% raw). Gains were largest on alloy "
        "tasks (Ti-El, Ti-UTS, Al-UTS) and Matbench dielectric/perovskites, whereas Matbench Steel-YS remained challenging "
        "due to wide interval scaling (Fig. 6d; Figs. S3–S6). Replacing seven-point Winkler grid CV with continuous "
        "out-of-fold Huber scale fitting left OOD discovery statistically unchanged (mean paired gain "
        f"{cb_cont['Mean OOD Gain']:+.4f} for CatBoost and {rf_cont['Mean OOD Gain']:+.4f} for RF, with 0 Benjamini–Hochberg "
        "adjusted wins or losses across 45 task/scenario cells for either surrogate; Table 6; Fig. 6b). Signed bidirectional "
        "isotonic correction lowered over-predictions as well as raising under-predictions, improving within-strategy prediction "
        f"MAE reduction on both surrogates ({rf_bidir['MAE Reduction (%)']:+.2f}% vs {rf_cont['MAE Reduction (%)']:+.2f}% for RF; "
        f"{cb_bidir['MAE Reduction (%)']:+.2f}% vs {cb_cont['MAE Reduction (%)']:+.2f}% for CatBoost) and reducing mean "
        f"CatBoost interval width from {cb_cont['Width / d_y']:.2f} to {cb_bidir['Width / d_y']:.2f} d_y (Table 6; Fig. 6c).",
    )
    _insert_table_before(
        doc,
        p_s25_body,
        t5,
        font_size_pt=7.0,
        keep_together=True,
        col_widths_in=(1.18, 0.45, 0.45, 0.62, 0.46, 0.56, 0.58, 0.56, 0.49, 0.54, 0.56),
    )
    _insert_para_before(
        p_s25_body,
        "Table 5 | Expanded 15-task benchmark summary across 11 strategies (45,320 campaigns). "
        "ID AUC averages Random splits; OOD AUC and OOD Top-5% Recall average S1–S3 cells equally within each of 20 seeds. "
        "Empirical 90% coverage, bins in the 85–95% band (/90 task × model × realized-r_y tertiles), and Width / d_y come from "
        "frontier_coverage.csv. Source: output/campaign/manuscript_SA_BO/Table/Table_5.",
        size_pt=9.0,
        keep_together=True,
    )
    _insert_table_before(
        doc,
        p_s25_body,
        t6,
        font_size_pt=7.0,
        keep_together=True,
        col_widths_in=(0.62, 0.90, 0.64, 0.62, 0.60, 0.48, 0.54, 0.68, 0.53, 0.40, 0.44),
    )
    _insert_para_before(
        p_s25_body,
        "Table 6 | Comparison of preserved grid CV, continuous out-of-fold Huber, and signed bidirectional Set-Ry calibration "
        "across 15 tasks (20 paired seeds). MAE reduction (%) and coverage compare corrected vs raw predictions on each strategy's "
        "own selected samples. Paired Wilcoxon tests with Benjamini–Hochberg adjustment cover 45 OOD task/scenario cells per contrast. "
        "Source: output/campaign/manuscript_SA_BO/Table/Table_6.",
        size_pt=9.0,
        keep_together=True,
    )
    fig6_cap = (assets_dir / "Figure/Figure_6/caption.md").read_text(encoding="utf-8").replace("**", "")
    _insert_picture_before(p_s25_body, assets_dir / "Figure/Figure_6/Figure_6.png", width_in=5.55)
    _insert_para_before(p_s25_body, fig6_cap, size_pt=9.0, keep_together=True)

    # Demote planned confirmation to 2.6
    _insert_para_before(p_s25_body, "2.6 Planned independent confirmation (E8)", style=p_s25.style.name, size_pt=12.0, bold=True)
    p_fig6_plan.runs[0].text = (
        "[Fig. 7 — planned] Independent HEA confirmation of the frozen E7 configuration (awaiting external HEA dataset; "
        "retained from v12 Section 2.5)."
    )
    for r in p_fig6_plan.runs[1:]:
        r.text = ""

    # 5. Discussion updates
    p_disc = _find_one(doc, "The ablation separates statistical reliability from decision utility.")
    r_disc = p_disc.add_run(
        " On the expanded 15-task benchmark (Section 2.5), continuous OOF Huber slope fitting matched seven-point grid CV "
        "in discovery across all 45 OOD task/scenario cells for both surrogates, while signed bidirectional isotonic bias "
        "improved post-selection MAE reduction and reduced CatBoost interval inflation without reversing the overall trade-off "
        "between wide reporting ranges and acquisition utility."
    )
    r_disc.font.name = "Times New Roman"
    r_disc.font.size = Pt(10.5)

    # 6. Methods updates
    p_scen = _find_one(doc, "Scenarios and campaign design")
    _insert_table_before(
        doc,
        p_scen,
        t7,
        font_size_pt=7.0,
        keep_together=True,
        col_widths_in=(1.30, 0.60, 0.80, 0.48, 0.48, 0.46, 0.36, 0.21, 0.21, 0.21, 0.44, 0.38, 0.52),
    )
    _insert_para_before(
        p_scen,
        "Table 7 | Expanded 15-task benchmark matrix specification (45,320 runs across 103 cases, 20 paired seeds, 2 models, and 11 strategies). "
        "Source: output/campaign/manuscript_SA_BO/Table/Table_7.",
        size_pt=9.0,
        keep_together=True,
    )

    p_meth_cal = _find_one(doc, "At each round, 13 internal rehearsals are performed")
    r_cal = p_meth_cal.add_run(
        " In the expanded 15-task comparison (Section 2.5), continuous Set Ry calibration replaces the discrete seven-point "
        "lambda grid with bounded log-scale Huber nonlinear least squares fitted to three-fold out-of-fold corrected residuals, "
        "log(max(|y - mu_c,OOF|, epsilon)/sigma_bar) = a_scale + log(1 + lambda |r|), with 0 <= lambda <= 10 and weak shrinkage 10^-4. "
        "Bidirectional calibration (Set Ry bidirectional) replaces r+ with the signed coordinate r_signed = (mu - median(y_L))/d_y for "
        "fitting a nondecreasing signed isotonic bias correction, while retaining |r_signed| in the nonnegative scale term. "
        "In one scale fit (Matbench-expt-gap-Comp, catboost_ensemble, S2_cluster_2, seed 8, set_ry_bidir), the initial solver "
        "exhausted 200 evaluations and succeeded on retry from the identical initial point with max_nfev = 2,000 (Table S18)."
    )
    r_cal.font.name = "Times New Roman"
    r_cal.font.size = Pt(10.5)

    p_avail = _find_one(doc, "[Repository for the campaign code,")
    p_avail.runs[0].text = (
        f"Campaign source bundle: output/campaign/strategy_comparison (fingerprint {manifest['fingerprint']}, "
        f"{manifest['finished_runs']:,} runs, merged SHA-256 verified); self-contained manuscript Figure/FigureS/Table/TableS "
        "packages with standalone YAML configs, Python renderers/builders, SHA-256 manifests, and Excel workbooks: "
        "output/campaign/manuscript_SA_BO. Public archival repository identifiers remain to be added upon submission."
    )
    p_avail.runs[0].font.highlight_color = None
    p_avail.runs[0].font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    p_avail.runs[0].font.name = "Times New Roman"
    for r in p_avail.runs[1:]:
        r.text = ""

    # 7. Supplementary Information additions (before Appendix D / P187)
    p_si_anchor = _find_one(doc, "Optional analysis, moved to Appendix B task N3:")
    _insert_para_before(
        p_si_anchor,
        "Supplementary Figures S3–S7 and Tables S14–S18 (Expanded 15-task Set-SA-BO benchmark)",
        style="Heading 3",
        size_pt=11.0,
        bold=True,
        keep_with_next=True,
    )
    for fid in ("Figure_S3", "Figure_S4", "Figure_S5", "Figure_S6", "Figure_S7"):
        cap = (assets_dir / f"FigureS/{fid}/caption.md").read_text(encoding="utf-8").replace("**", "")
        _insert_picture_before(p_si_anchor, assets_dir / f"FigureS/{fid}/{fid}.png", width_in=6.25)
        _insert_para_before(p_si_anchor, cap, size_pt=9.0, keep_together=True)

    # Compact 6-alloy bridge table S14 directly in Word (mean across 6 alloy tasks by model/strategy + pointer to full 84-row file)
    ts14_summary = (
        ts14.groupby(["Model", "Strategy"], sort=False, as_index=False)[
            ["OOD AUC", "OOD Top-5% Recall (%)", "90% Coverage (%)", "Width / d_y"]
        ]
        .mean()
        .round({"OOD AUC": 4, "OOD Top-5% Recall (%)": 2, "90% Coverage (%)": 1, "Width / d_y": 2})
    )
    _insert_table_before(
        doc,
        p_si_anchor,
        ts14_summary,
        font_size_pt=8.0,
        keep_together=True,
        col_widths_in=(0.95, 1.85, 0.80, 1.00, 0.90, 0.75),
    )
    _insert_para_before(
        p_si_anchor,
        "Supplementary Table S14 | Six original alloy tasks (Ti-UTS, Steel-UTS, Al-UTS, Ti-El, Steel-El, Matbench Steel-YS): "
        "mean OOD performance and calibration comparison across key strategies under the unified 45,320-run matrix. "
        "Full 84-row task-resolved table: output/campaign/manuscript_SA_BO/TableS/Table_S14/Table_S14.xlsx.",
        size_pt=9.0,
        keep_together=True,
    )
    _insert_para_before(
        p_si_anchor,
        "Supplementary Tables S15–S18 (machine-readable source workbooks in output/campaign/manuscript_SA_BO/TableS/): "
        "Table S15 (1,320 cells: 15 tasks × 4 scenarios × 2 models × 11 strategies Discovery AUC & Top-5% Recall); "
        "Table S16 (450 paired OOD statistical contrasts with 10,000-bootstrap 95% CIs, Wilcoxon p, and BH q-values); "
        "Table S17 (990 task × model × strategy × realized-r_y tertile coverage, normalized width, and beyond-calibration counts); "
        "Table S18 (90 OOF Huber slope lambda summaries, internal-split exclusion counts, skill-monitor advantage, and 1 recovered solver event).",
        size_pt=9.0,
        keep_together=True,
    )

    # 8. Appendix A register alignment & Appendix D note
    for tbl in doc.tables:
        if tbl.rows and tbl.rows[0].cells[0].text.strip() == "Item":
            for row in tbl.rows[1:]:
                item_label = row.cells[0].text.strip()
                if item_label == "Fig. 6":
                    _replace_cell_text(row.cells[1], "Expanded 15-task benchmark & continuous/bidirectional Set Ry", 9.0)
                    _replace_cell_text(row.cells[2], "Done v13", 9.0)
                    _replace_cell_text(row.cells[3], "E7, E8 confirmation moved to planned Fig. 7 (Section 2.6)", 9.0)
                elif item_label == "SI":
                    _replace_cell_text(
                        row.cells[1],
                        row.cells[1].text.strip() + "; Figs. S3–S7 and Tables S14–S18 added in v13",
                        9.0,
                    )
                    _replace_cell_text(row.cells[3], "Done v13", 9.0)
            break

    # 8. Appendix D note
    p_ed = _find_one(doc, "Editorial note (v8).")
    r_ed = p_ed.add_run(
        " Editorial note (v13, 11 Dec 2026): updated from output/campaign/manuscript_SA_BO (45,320 runs across 15 tasks "
        "and 11 strategies, preserving Phase A 6-task and E4/E5/E10 3-task records unchanged). Added Table 5, Table 6, "
        "Table 7, Fig. 6, Supplementary Figs. S3–S7, and Supplementary Tables S14–S18; demoted planned HEA E8 placeholder "
        "to Section 2.6 / planned Fig. 7."
    )
    r_ed.font.size = Pt(9.0)

    output_docx.parent.mkdir(parents=True, exist_ok=True)
    tmp_docx = output_docx.with_name(output_docx.stem + ".tmp.docx")
    doc.save(tmp_docx)
    after_snap = field_snapshot(tmp_docx)
    if before_snap["field_instructions"] != after_snap["field_instructions"]:
        raise ValueError("Word field instructions changed during v12 -> v13 update")
    for name, digest in before_snap["media_sha256"].items():
        if after_snap["media_sha256"].get(name) != digest:
            raise ValueError(f"Retained media changed unexpectedly: {name}")
    os.replace(tmp_docx, output_docx)

    layout = _render_pages_png_only(output_docx, assets_dir / "manuscript_render") if render else {}
    update_manifest = {
        "schema_version": 1,
        "status": "rendered_pending_visual_review" if render else "complete",
        "source_manuscript": str(source_docx),
        "source_sha256": sha256(source_docx),
        "backup": str(backup_path),
        "output_manuscript": str(output_docx),
        "output_sha256": sha256(output_docx),
        "campaign_fingerprint": manifest["fingerprint"],
        "field_count_before": before_snap["field_count"],
        "field_count_after": after_snap["field_count"],
        "retained_media_count": len(before_snap["media_sha256"]),
        "total_media_after": len(after_snap["media_sha256"]),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "layout": layout,
    }
    manifest_out = assets_dir / "manuscript_update_manifest.json"
    atomic_json(manifest_out, update_manifest)
    return update_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE_DOCX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DOCX)
    parser.add_argument("--assets", type=Path, default=DEFAULT_ASSETS)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--no-render", action="store_true")
    args = parser.parse_args()
    summary = update_v12_to_v13(
        source_docx=args.source,
        output_docx=args.output,
        assets_dir=args.assets,
        campaign_dir=args.campaign,
        render=not args.no_render,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

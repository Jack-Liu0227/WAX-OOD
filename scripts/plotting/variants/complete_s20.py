from __future__ import annotations

import csv
import re
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from matplotlib.gridspec import GridSpec

mpl.use("Agg")
OUT_DIR = Path(__file__).resolve().parent
FIG_DIR = OUT_DIR.parent
PROJECT_DIR = FIG_DIR.parent
DOCX_PATH = FIG_DIR / "source_data" / "Supplementary_Table_S7_with_PanelD.docx"
SOURCE_DIR = FIG_DIR / "source_data"
PAGE_SIZE = (16.0, 11.3)
INK = "#152235"
NAVY = "#1F4E79"
ORANGE = "#D95F02"
GREEN = "#2CA02C"
PURPLE = "#6A3D9A"
PALE = "#EDF2F7"
MID = "#6B7280"
GRID = "#D9E0E8"
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.2,
        "axes.unicode_minus": False,
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read_docx_notes() -> list[tuple[str, str]]:
    if not DOCX_PATH.exists():
        raise FileNotFoundError(f"Supplementary Table S7 not found: {DOCX_PATH}")
    doc = Document(str(DOCX_PATH))
    headings = {
        1: "Overview",
        8: "Model",
        9: "Random-split reference",
        10: "Prediction",
        11: "Intervals",
        12: "Distinct covariate coordinates",
        13: "Added specifications",
        14: "† Log-scaled model limitation",
        15: "‡ Outcome-scaled fit",
        16: "Excluded environments",
        17: "Observed ratios (Panel C)",
        19: "Protocol-stratified analysis",
        28: "Protocol labels",
        29: "D1 Protocol fixed effects",
        30: "D2 Severity and protocol overlap",
        31: "D3 Leave-one-protocol-out",
        32: "D4 Rank correlations",
    }
    selected = []
    for index, paragraph in enumerate(doc.paragraphs):
        text = " ".join(paragraph.text.split())
        if text and index in headings:
            selected.append((headings[index], text))
    return selected


def csv_table(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


def fmt(value: object, digits: int = 3) -> str:
    if value is None or value == "":
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(number):
        return "—"
    text = f"{number:.{digits}f}"
    return text.replace("-", "−")


def ci(value: object, low: object, high: object, digits: int = 3) -> str:
    if value in (None, ""):
        return "—"
    try:
        value_num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(value_num):
        return "—"
    if low in (None, "") or high in (None, ""):
        return fmt(value, digits)
    try:
        if not np.isfinite(float(low)) or not np.isfinite(float(high)):
            return fmt(value, digits)
    except (TypeError, ValueError):
        return fmt(value, digits)
    return f"{fmt(value, digits)} ({fmt(low, digits)} to {fmt(high, digits)})"


def spec_label(raw: str) -> str:
    labels = {
        "Main linear (all environments)": "All environments, linear severities (main)",
        "Exclude Rx > 15": "Exclude 6 environments with Rx > 15",
        "Exclude Rx > 15 or Ry > 25": "Exclude 10 environments with Rx > 15 or Ry > 25",
        "Log-scaled severities": "All environments, log-scaled severities",
        "Random-CV records added": "Random-CV records added (120 environments)",
        "Outcome / own Random-CV error": "Outcome = multiple of own Random-CV error",
    }
    return labels.get(raw, raw)


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.text(
        0, 1.05, letter, transform=ax.transAxes, fontsize=15, weight="bold", color=INK, va="bottom"
    )
    title_x = 0.065 if len(letter) > 1 else 0.045
    ax.text(
        title_x,
        1.05,
        title,
        transform=ax.transAxes,
        fontsize=10.2,
        weight="bold",
        color=INK,
        va="bottom",
    )


def draw_table(
    ax: plt.Axes,
    rows: list[list[str]],
    widths: list[float] | None = None,
    fontsize: float = 7.5,
    row_scale: float = 1.16,
    header_fontsize: float | None = None,
    header_color: str = NAVY,
    highlight_rows: set[int] | None = None,
) -> None:
    ax.axis("off")
    if not rows:
        return
    header_fontsize = header_fontsize or fontsize
    if widths is None:
        widths = [1 / len(rows[0])] * len(rows[0])
    table = ax.table(
        cellText=rows[1:],
        colLabels=rows[0],
        cellLoc="left",
        colLoc="left",
        colWidths=widths,
        bbox=[0, 0, 1, 1],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, row_scale)
    highlight_rows = highlight_rows or set()
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.45)
        cell.PAD = 0.045
        if r == 0:
            cell.set_facecolor(header_color)
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
            cell.get_text().set_fontsize(header_fontsize)
        else:
            cell.set_facecolor(PALE if r % 2 == 0 else "white")
            if r in highlight_rows:
                cell.set_facecolor("#FFF1E7")
            cell.get_text().set_color(INK)
    for r in range(1, len(rows)):
        table[r, 0].get_text().set_weight("semibold")


def make_page_abc() -> plt.Figure:
    a_rows = csv_table(SOURCE_DIR / "Figure_S20_complete_panelA.csv")
    b_rows = csv_table(SOURCE_DIR / "Figure_S20_complete_panelB.csv")
    c_rows = csv_table(SOURCE_DIR / "Figure_S20_complete_panelC.csv")
    a_names = [spec_label(row[0]) for row in a_rows[1:]]
    a_display = [
        [
            name,
            f"{row[1]} ({row[2]})",
            fmt(row[3]),
            ci(row[4], row[5], row[6]),
            ci(row[7], row[8], row[9]),
            ci(row[10], row[11], row[12]),
        ]
        for name, row in zip(a_names, a_rows[1:])
    ]
    b_display = []
    for row in b_rows[1:]:
        name = spec_label(row[0])
        ref = ci(row[1], row[2], row[3])
        cov = ci(row[4], row[5], row[6])
        target = ci(row[7], row[8], row[9])
        both = ci(row[10], row[11], row[12])
        high = ci(row[13], row[14], row[15])
        if row[0] == "Log-scaled severities":
            ref += "†"
            cov = target = both = high = "not defined†"
        elif row[0] == "Outcome / own Random-CV error":
            ref += "‡"
        b_display.append([name, ref, cov, target, both, high])
    c_display = []
    for row in c_rows[1:]:
        if row[0] == "Random-CV NRMSE (task-balanced)":
            obs = ci(row[2], row[3], row[4])
            model = ci(row[5], row[6], row[7])
            label = "Random-CV NRMSE, task-balanced mean"
            n_label = "40 folds (480 records)"
        elif row[0] == "Top fifth target severity ratio":
            obs = ci(row[2], row[3], row[4])
            model = ci(row[5], row[6], row[7])
            label = "Top fifth of target severity (Ry ≥ 11.83)"
            n_label = "16 (192 records)"
        elif row[0] == "Top fifth covariate severity ratio":
            obs = ci(row[2], row[3], row[4])
            model = ci(row[5], row[6], row[7])
            label = "Top fifth of covariate severity (Rx ≥ 5.45)"
            n_label = "16 (192 records)"
        else:
            obs = ci(row[2], row[3], row[4])
            model = "—"
            label = row[0]
            n_label = f"{row[1]} ({int(row[1]) * 12} records)"
        c_display.append([label, n_label, obs, model])
    c_display.extend(
        [
            [
                "Observed ratio vs target severity (Spearman)",
                "80 (960 records)",
                "ρ = 0.69; P < 0.001",
                "—",
            ],
            [
                "Observed ratio vs covariate severity (Spearman)",
                "80 (960 records)",
                "ρ = −0.10; P = 0.36",
                "—",
            ],
        ]
    )
    fig = plt.figure(figsize=PAGE_SIZE, facecolor="white")
    fig.text(
        0.035,
        0.968,
        "Supplementary Table S7 | Complete graphical companion",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.942,
        "Panels A–C: standardized coefficients, model-based predictions, and the observed Random-CV comparison",
        fontsize=9.2,
        color=MID,
    )
    gs = GridSpec(
        3,
        1,
        figure=fig,
        left=0.035,
        right=0.965,
        top=0.91,
        bottom=0.045,
        height_ratios=[2.05, 1.8, 2.6],
        hspace=0.4,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(3)]
    panel_title(axes[0], "A", "Standardized coefficients across all specifications")
    draw_table(
        axes[0],
        [
            [
                "Specification",
                "Environments (records)",
                "R²",
                "Covariate severity, βx",
                "Target severity, βy",
                "Interaction, βxy",
            ],
            *a_display,
        ],
        widths=[0.28, 0.12, 0.055, 0.18, 0.18, 0.185],
        fontsize=7.05,
        row_scale=1.15,
    )
    panel_title(axes[1], "B", "Predicted NRMSE and ratios to the random-split reference")
    draw_table(
        axes[1],
        [
            [
                "Specification",
                "At (Rx,Ry)=(1,1)",
                "Covariate only\n(5.45,1)",
                "Target only\n(1,11.83)",
                "Both\n(5.45,11.83)",
                "Target only\n(1,22.9)",
            ],
            *b_display,
        ],
        widths=[0.25, 0.15, 0.15, 0.15, 0.15, 0.15],
        fontsize=6.75,
        row_scale=1.08,
        header_fontsize=6.8,
    )
    panel_title(
        axes[2],
        "C",
        "Observed Random-CV errors and protocol-wise error ratios (medians, IQRs/ranges)",
    )
    draw_table(
        axes[2],
        [
            ["Comparison", "Environments / folds", "Observed result", "Model-based, main model"],
            *c_display,
        ],
        widths=[0.46, 0.13, 0.23, 0.18],
        fontsize=7.0,
        row_scale=1.05,
    )
    return fig


def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(SOURCE_DIR / name).fillna("")


def make_page_d() -> plt.Figure:
    coeff = load_csv("Figure_S20a_coefficients_and_contrasts.csv")
    variance = load_csv("Figure_S20b_variance_decomposition.csv")
    loo = load_csv("Figure_S20c_leave_one_out.csv")
    corr = load_csv("Figure_S20d_within_protocol_correlations.csv")
    for df in (coeff, variance, loo, corr):
        for col in ("estimate", "ci95_low", "ci95_high", "p_value"):
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    fig = plt.figure(figsize=PAGE_SIZE, facecolor="white")
    fig.text(
        0.035,
        0.968,
        "Supplementary Table S7 | Protocol-stratified analysis",
        fontsize=17,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.035,
        0.942,
        "Panels D1–D4: protocol fixed effects, severity explained by protocol, leave-one-protocol-out, and rank correlations",
        fontsize=9.2,
        color=MID,
    )
    gs = GridSpec(
        2,
        2,
        figure=fig,
        left=0.045,
        right=0.965,
        top=0.895,
        bottom=0.065,
        wspace=0.25,
        hspace=0.38,
        height_ratios=[0.92, 1.08],
    )
    ax_d1 = fig.add_subplot(gs[0, 0])
    ax_d2 = fig.add_subplot(gs[0, 1])
    ax_d3 = fig.add_subplot(gs[1, 0])
    ax_d4 = fig.add_subplot(gs[1, 1])
    d1_rows = [
        [
            "Quantity",
            "Without protocol terms",
            "With protocol fixed effects",
            "Difference (95% interval)",
        ]
    ]
    for quantity, qlabel in [
        ("beta_x", "Covariate severity, βx"),
        ("beta_y", "Target severity, βy"),
        ("beta_xy", "Interaction, βxy"),
    ]:
        sub = coeff[coeff.quantity == quantity]
        raw = sub[sub.specification == "protocol_D1_main"].iloc[0]
        adj = sub[sub.specification == "protocol_D1_with_protocol_FE"].iloc[0]
        d1_rows.append(
            [
                qlabel,
                ci(raw.estimate, raw.ci95_low, raw.ci95_high),
                ci(adj.estimate, adj.ci95_low, adj.ci95_high),
                "—",
            ]
        )
    for q, label in [
        ("R2_base", "R², task/model baseline"),
        ("R2_main", "R², full severity model"),
    ]:
        base = variance[variance.quantity == q].iloc[0]
        q_adj = "R2_base_prot" if q == "R2_base" else "R2_main_prot"
        adj = variance[variance.quantity == q_adj].iloc[0]
        delta_q = "delta_R2_baseline_protocol" if q == "R2_base" else "delta_R2_full_protocol"
        delta = variance[variance.quantity == delta_q].iloc[0]
        d1_rows.append(
            [
                label,
                fmt(base.estimate),
                fmt(adj.estimate),
                ci(delta.estimate, delta.ci95_low, delta.ci95_high),
            ]
        )
    for q, label in [
        ("ratio_to_random_split_tgt80", "Ratio, target only (Rx=1, Ry=11.83)"),
        ("ratio_to_random_split_cov80", "Ratio, covariate only (Rx=5.45, Ry=1)"),
    ]:
        raw = coeff[(coeff.specification == "protocol_D1_main") & (coeff.quantity == q)].iloc[0]
        adj = coeff[
            (coeff.specification == "protocol_D1_with_protocol_FE") & (coeff.quantity == q)
        ].iloc[0]
        d1_rows.append(
            [
                label,
                ci(raw.estimate, raw.ci95_low, raw.ci95_high),
                ci(adj.estimate, adj.ci95_low, adj.ci95_high),
                "—",
            ]
        )
    panel_title(ax_d1, "D1", "Regression with and without protocol fixed effects")
    draw_table(ax_d1, d1_rows, widths=[0.36, 0.22, 0.22, 0.2], fontsize=6.55, row_scale=1.05)
    panel_title(ax_d2, "D2", "Share of severity explained by protocol (R²)")
    ax_d2.spines[["top", "right", "left"]].set_visible(False)
    ax_d2.spines["bottom"].set_color(GRID)
    d2_specs = [
        ("Target severity, Ry", "R2_of_Ry_on_protocol", ORANGE),
        ("Covariate severity, Rx", "R2_of_Rx_on_protocol", GREEN),
        ("ln Ry (point estimate only)", "R2_of_log_Ry_on_protocol", ORANGE),
        ("ln Rx (point estimate only)", "R2_of_log_Rx_on_protocol", GREEN),
    ]
    ypos = np.arange(len(d2_specs))[::-1]
    ax_d2.axvline(0, color=GRID, lw=0.8)
    for y, (label, q, color) in zip(ypos, d2_specs):
        row = variance[variance.quantity == q].iloc[0]
        est = float(row.estimate)
        if pd.notna(row.ci95_low) and pd.notna(row.ci95_high):
            ax_d2.errorbar(
                est,
                y,
                xerr=[[est - float(row.ci95_low)], [float(row.ci95_high) - est]],
                fmt="o",
                color=color,
                ecolor=color,
                capsize=3.5,
                lw=1.7,
                ms=5,
                zorder=3,
            )
        else:
            ax_d2.plot(est, y, marker="D", color=color, ms=5, zorder=3)
        ax_d2.text(
            0.79,
            y,
            f"{est:.3f}" + ("*" if "point estimate" in label else ""),
            va="center",
            ha="left",
            fontsize=7.2,
            color=INK,
        )
    ax_d2.set_yticks(ypos, [x[0] for x in d2_specs], fontsize=7.0)
    ax_d2.set_xlim(0, 0.86)
    ax_d2.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax_d2.set_xlabel("R² (95% interval shown where reported)", fontsize=7.2)
    ax_d2.tick_params(axis="x", labelsize=7)
    ax_d2.grid(axis="x", color=GRID, lw=0.5)
    ax_d2.text(
        0.99,
        -0.3,
        "* Point estimate only in source table",
        transform=ax_d2.transAxes,
        ha="right",
        va="top",
        fontsize=6.2,
        color=MID,
    )
    d3_labels = {
        "protocol_D1_main": "None (main model)",
        "protocol_D3_omit_LOCO": "Omit LOCO",
        "protocol_D3_omit_Target_extrapolation": "Omit target extrapolation",
        "protocol_D3_omit_SparseY_single": "Omit SparseY, single",
        "protocol_D3_omit_SparseY_cluster": "Omit SparseY, cluster",
        "protocol_D3_omit_SparseX_single": "Omit SparseX, single",
        "protocol_D3_omit_SparseX_cluster": "Omit SparseX, cluster",
    }
    d3_rows = [
        [
            "Protocol omitted",
            "Environments (records)",
            "Target severity, βy",
            "Covariate severity, βx",
            "R²",
        ]
    ]
    ordered = [
        "protocol_D1_main",
        "protocol_D3_omit_LOCO",
        "protocol_D3_omit_Target_extrapolation",
        "protocol_D3_omit_SparseY_single",
        "protocol_D3_omit_SparseY_cluster",
        "protocol_D3_omit_SparseX_single",
        "protocol_D3_omit_SparseX_cluster",
    ]
    for spec in ordered:
        sub = loo[loo.specification == spec]
        by = sub[sub.quantity == "beta_y"].iloc[0]
        bx = sub[sub.quantity == "beta_x"].iloc[0]
        nrow = sub[sub.quantity == "n_environments"]
        rrow = sub[sub.quantity == "R2"]
        if len(nrow):
            n = int(float(nrow.iloc[0].estimate))
        else:
            n = 80
        records = n * 12
        r2 = (
            sub[sub.quantity == "R2"].iloc[0].estimate
            if len(rrow)
            else sub[sub.quantity == "R2"].estimate
        )
        d3_rows.append(
            [
                d3_labels[spec],
                f"{n} ({records})",
                ci(by.estimate, by.ci95_low, by.ci95_high),
                ci(bx.estimate, bx.ci95_low, bx.ci95_high),
                fmt(r2),
            ]
        )
    panel_title(ax_d3, "D3", "Leave-one-protocol-out sensitivity")
    d3_rows[0][1] = "n (records)"
    draw_table(ax_d3, d3_rows, widths=[0.28, 0.15, 0.23, 0.23, 0.11], fontsize=6.3, row_scale=1.04)
    d4_keys = [
        ("protocol_D4_within_LOCO", "spearman_Ry_vs_error_n40", "LOCO, within protocol"),
        (
            "protocol_D4_within_Target_extrapolation",
            "spearman_Ry_vs_error_n8",
            "Target extrapolation, within",
        ),
        ("protocol_D4_within_SparseY_single", "spearman_Ry_vs_error_n8", "SparseY single, within"),
        (
            "protocol_D4_within_SparseY_cluster",
            "spearman_Ry_vs_error_n8",
            "SparseY cluster, within",
        ),
        ("protocol_D4_within_SparseX_single", "spearman_Ry_vs_error_n8", "SparseX single, within"),
        (
            "protocol_D4_within_SparseX_cluster",
            "spearman_Ry_vs_error_n8",
            "SparseX cluster, within",
        ),
        (
            "protocol_D4_pooled",
            "spearman_Five_single-fold_protocols_pooled_(task_+_protocol_centered)_n40",
            "Five single-fold pooled; task + protocol removed",
        ),
        (
            "protocol_D4_pooled",
            "spearman_Five_single-fold_protocols_pooled_(task_centered_only)_n40",
            "Five single-fold pooled; task means removed",
        ),
        (
            "protocol_D4_pooled",
            "spearman_All_six_protocols_pooled_(task_+_protocol_centered)_n80",
            "All six pooled; task + protocol removed",
        ),
        (
            "protocol_D4_pooled",
            "spearman_All_six_protocols_pooled_(task_centered_only)_n80",
            "All six pooled; task means removed",
        ),
        ("protocol_D4_pooled", "spearman_LOCO_(task_centered)_n40", "LOCO; task means removed"),
        (
            "protocol_D4_pooled",
            "spearman_All_80_environments,_unadjusted_n80",
            "All 80; unadjusted",
        ),
        (
            "protocol_D4_pooled",
            "spearman_Five_single-fold_protocols,_unadjusted_n40",
            "Five single-fold pooled; unadjusted",
        ),
    ]
    d4_rows = [["Set of environments", "n", "Spearman ρ (95% interval)", "P value"]]
    for spec, quantity, label in d4_keys:
        row = corr[(corr.specification == spec) & (corr.quantity == quantity)].iloc[0]
        nmatch = re.search("n(\\d+)$", quantity)
        n = int(nmatch.group(1)) if nmatch else 40 if "Five single" in label else 80
        rho = ci(row.estimate, row.ci95_low, row.ci95_high)
        p = (
            "—"
            if pd.isna(row.p_value)
            else "< 0.001"
            if float(row.p_value) < 0.001
            else fmt(row.p_value, 3)
        )
        d4_rows.append([label, str(n), rho, p])
    panel_title(ax_d4, "D4", "Within-protocol and pooled rank correlations")
    draw_table(
        ax_d4,
        d4_rows,
        widths=[0.53, 0.07, 0.29, 0.11],
        fontsize=6.05,
        row_scale=1.01,
        highlight_rows={7, 9, 11},
    )
    return fig


def make_page_notes() -> plt.Figure:
    notes = read_docx_notes()
    fig = plt.figure(figsize=PAGE_SIZE, facecolor="white")
    fig.text(
        0.04,
        0.96,
        "Supplementary Table S7 | Full methods and interpretive notes",
        fontsize=16.5,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.935,
        "Verbatim explanatory text from the source document; data rows are reproduced on the preceding two pages.",
        fontsize=9,
        color=MID,
    )
    columns = [notes[:8], notes[8:]]
    x_positions = [0.045, 0.525]
    y_top = 0.895
    font_size = 7.7
    line_height = 0.0122
    for col_idx, group in enumerate(columns):
        x = x_positions[col_idx]
        y = y_top
        for heading, text in group:
            wrapped = textwrap.fill(text, width=116, break_long_words=False, break_on_hyphens=False)
            lines = wrapped.splitlines()
            fig.text(x, y, heading, fontsize=8.2, weight="bold", color=NAVY, va="top")
            y -= 0.022
            fig.text(
                x, y, wrapped, fontsize=font_size, color=INK, va="top", linespacing=1.18, wrap=True
            )
            y -= line_height * len(lines) * 1.18 + 0.02
    return fig


def render(output_dir: Path | None = None, *, dpi: int = 600) -> list[Path]:
    destination = Path(output_dir) if output_dir is not None else OUT_DIR
    if dpi <= 0:
        raise ValueError("dpi must be positive")
    destination.mkdir(parents=True, exist_ok=True)
    paths = []
    for build, name in [
        (make_page_abc, "Figure_S20_complete_page1_ABC.png"),
        (make_page_d, "Figure_S20_complete_page2_D1-D4.png"),
        (make_page_notes, "Figure_S20_complete_page3_methods.png"),
    ]:
        figure = build()
        path = destination / name
        try:
            figure.savefig(path, dpi=dpi, format="png", facecolor="white", bbox_inches="tight")
        finally:
            plt.close(figure)
        paths.append(path)
    return paths

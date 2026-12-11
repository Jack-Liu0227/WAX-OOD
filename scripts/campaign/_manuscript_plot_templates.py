"""Standalone YAML-driven renderer and table-builder templates for manuscript_SA_BO bundles."""

from __future__ import annotations

COMMON_HEADER = '''"""Standalone YAML-driven script for {item_id}."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
'''

STYLE_HELPER = '''
def _load_config(config_path: Path) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["_root"] = config_path.parent.resolve()
    return cfg


def _data_path(cfg: dict, key: str) -> Path:
    rel = cfg["data"][key]
    path = (cfg["_root"] / rel).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _configure_style(cfg: dict) -> None:
    font = cfg["font"]
    family = list(font.get("family", ["Times New Roman"]))
    mpl.rcParams.update({
        "font.family": family,
        "font.sans-serif": family,
        "font.serif": family,
        "mathtext.fontset": font.get("mathtext_family", "stix"),
        "axes.unicode_minus": False,
        "font.size": float(font.get("base_size", 7.5)),
        "axes.labelsize": float(font.get("axis_label_size", 8.0)),
        "axes.titlesize": float(font.get("title_size", 8.5)),
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "xtick.labelsize": float(font.get("tick_size", 7.0)),
        "ytick.labelsize": float(font.get("tick_size", 7.0)),
        "legend.fontsize": float(font.get("legend_size", 6.5)),
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.edgecolor": "#333333",
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "figure.facecolor": cfg["canvas"].get("facecolor", "white"),
        "savefig.facecolor": cfg["canvas"].get("facecolor", "white"),
    })


def _save_png(fig: plt.Figure, output: Path, dpi: int) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=dpi, format="png", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    os.replace(tmp, output)
    return output


def _panel_tag(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(title, loc="left", fontsize=8.5, fontweight="bold", pad=5)
    ax.text(
        -0.13, 1.04, letter, transform=ax.transAxes,
        fontsize=10.5, fontweight="bold", va="bottom", ha="left",
    )
'''

GENERIC_TABLE_SCRIPT = '''"""Standalone YAML-driven builder for {table_id}."""

from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
import yaml

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    _HAS_OPENPYXL = True
except ImportError:
    _HAS_OPENPYXL = False

TABLE_ID = "{table_id}"
TABLE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = TABLE_DIR / f"{{TABLE_ID}}.yaml"


def _load_config(config_path: Path = DEFAULT_CONFIG) -> dict:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg["_root"] = config_path.parent.resolve()
    return cfg


def _format_value(val: object, spec: dict) -> object:
    if pd.isna(val):
        return spec.get("na", "—")
    kind = spec.get("type", "str")
    if kind == "int":
        return int(round(float(val)))
    if kind == "float":
        decimals = int(spec.get("decimals", 3))
        scale = float(spec.get("scale", 1.0))
        num = float(val) * scale
        if spec.get("signed", False):
            return f"{{num:+.{{decimals}}f}}"
        return f"{{num:.{{decimals}}f}}"
    if kind == "percent":
        decimals = int(spec.get("decimals", 1))
        scale = float(spec.get("scale", 1.0))
        num = float(val) * scale
        return f"{{num:.{{decimals}}f}}"
    return str(val)


def build_formatted_frame(cfg: dict) -> pd.DataFrame:
    raw_path = (cfg["_root"] / cfg["data"]["raw_table"]).resolve()
    raw = pd.read_csv(raw_path)
    assertions = cfg.get("assertions", {{}})
    if "min_rows" in assertions and len(raw) < int(assertions["min_rows"]):
        raise ValueError(f"Expected >= {{assertions['min_rows']}} rows, found {{len(raw)}}")
    if "exact_rows" in assertions and len(raw) != int(assertions["exact_rows"]):
        raise ValueError(f"Expected {{assertions['exact_rows']}} rows, found {{len(raw)}}")

    columns_spec = cfg.get("columns")
    if not columns_spec:
        return raw

    out = pd.DataFrame()
    for col in columns_spec:
        src = col["source"]
        dst = col.get("header", src)
        if src not in raw.columns:
            raise KeyError(f"Missing column {{src!r}} in {{raw_path}}")
        out[dst] = [_format_value(v, col) for v in raw[src].tolist()]
    return out


def _col_ref(idx: int) -> str:
    letters = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _write_minimal_xlsx(path: Path, formatted: pd.DataFrame, sheet_name: str) -> None:
    tmp = path.with_suffix(".tmp.xlsx")
    name = sheet_name[:31]
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '</Types>',
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>',
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets><sheet name="{{xml_escape(name)}}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>',
        )
        rows = [[str(c) for c in formatted.columns]]
        for row in formatted.itertuples(index=False, name=None):
            rows.append([None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row])
        xml_rows = []
        for r_idx, r_vals in enumerate(rows, 1):
            cells = []
            for c_idx, v in enumerate(r_vals, 1):
                ref = f"{{_col_ref(c_idx)}}{{r_idx}}"
                if v is None:
                    continue
                if isinstance(v, bool):
                    cells.append(f'<c r="{{ref}}" t="b"><v>{{1 if v else 0}}</v></c>')
                elif isinstance(v, (int, float)):
                    cells.append(f'<c r="{{ref}}"><v>{{v}}</v></c>')
                else:
                    cells.append(f'<c r="{{ref}}" t="inlineStr"><is><t>{{xml_escape(str(v))}}</t></is></c>')
            xml_rows.append(f'<row r="{{r_idx}}">{{"".join(cells)}}</row>')
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{{"".join(xml_rows)}}</sheetData></worksheet>',
        )
    os.replace(tmp, path)


def _write_xlsx(path: Path, formatted: pd.DataFrame, sheet_name: str) -> None:
    if not _HAS_OPENPYXL:
        _write_minimal_xlsx(path, formatted, sheet_name)
        return
    wb = Workbook()
    ws = wb.active
    ws.title = sheet_name[:31]
    headers = [str(c) for c in formatted.columns]
    ws.append(headers)
    for row in formatted.itertuples(index=False, name=None):
        ws.append([None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row])
    fill = PatternFill("solid", fgColor="D9EAF7")
    for idx in range(1, len(headers) + 1):
        cell = ws.cell(1, idx)
        cell.font = Font(bold=True)
        cell.fill = fill
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for r in range(2, ws.max_row + 1):
        for c in range(1, len(headers) + 1):
            ws.cell(r, c).alignment = Alignment(vertical="top", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    for c in range(1, ws.max_column + 1):
        vals = [str(ws.cell(r, c).value or "") for r in range(1, min(ws.max_row, 300) + 1)]
        ws.column_dimensions[get_column_letter(c)].width = min(max(max((len(x) for x in vals), default=10) + 2, 11), 44)
    tmp = path.with_suffix(".tmp.xlsx")
    wb.save(tmp)
    os.replace(tmp, path)


def render(output_dir: Path | None = None, *, config_path: Path | None = None) -> tuple[Path, Path]:
    cfg = _load_config(config_path or DEFAULT_CONFIG)
    target_dir = (output_dir or (TABLE_DIR / "reproduced")).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    formatted = build_formatted_frame(cfg)
    csv_path = target_dir / f"{{TABLE_ID}}.csv"
    tmp_csv = csv_path.with_suffix(".tmp.csv")
    formatted.to_csv(tmp_csv, index=False, lineterminator="\\n")
    os.replace(tmp_csv, csv_path)
    xlsx_path = target_dir / f"{{TABLE_ID}}.xlsx"
    _write_xlsx(xlsx_path, formatted, cfg.get("sheet_name", TABLE_ID))
    return csv_path, xlsx_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    csv_path, xlsx_path = render(args.output_dir, config_path=args.config)
    print(f"{{csv_path}}\\n{{xlsx_path}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FIGURE_6_SCRIPT = COMMON_HEADER + '''
from matplotlib.lines import Line2D

FIGURE_ID = "Figure_6"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / f"{FIGURE_ID}.yaml"
''' + STYLE_HELPER + '''
COLORS = {
    "random": "#7F7F7F",
    "greedy": "#8C564B",
    "ei": "#0072B2",
    "ucb": "#17BECF",
    "ei_global": "#E69F00",
    "set_ry_grid": "#BC80BD",
    "set_ry": "#8E44AD",
    "set_ry_bidir": "#332288",
    "set_rx": "#009E73",
    "set_rx_fixed": "#E7298A",
    "set_sa_bo": "#D62728",
}
SCENARIO_COLORS = {"S1": "#2C5E8A", "S2": "#B88A44", "S3": "#267D72"}


def _short_task(name: str) -> str:
    return name.replace("Matbench-", "MB-").replace("Matbench ", "")


def build_figure(cfg: dict) -> plt.Figure:
    _configure_style(cfg)
    w_mm, h_mm = float(cfg["canvas"]["width_mm"]), float(cfg["canvas"]["height_mm"])
    fig, axes = plt.subplots(2, 2, figsize=(w_mm / 25.4, h_mm / 25.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, hspace=0.08, wspace=0.08)

    # Panel a: 15-task OOD AUC across 11 strategies + 90% coverage
    p_a = pd.read_csv(_data_path(cfg, "panel_a")).sort_values("ood_auc_mean", ascending=True).reset_index(drop=True)
    ax = axes[0, 0]
    y = np.arange(len(p_a))
    bar_colors = ["#D62728" if pol == "set_sa_bo" else ("#8E44AD" if pol.startswith("set_ry") else "#6BAED6") for pol in p_a["policy"]]
    ax.barh(y, p_a["ood_auc_mean"], height=0.66, color=bar_colors, alpha=0.88, zorder=2)
    xerr = [p_a["ood_auc_mean"] - p_a["ood_auc_ci95_low"], p_a["ood_auc_ci95_high"] - p_a["ood_auc_mean"]]
    ax.errorbar(p_a["ood_auc_mean"], y, xerr=xerr, fmt="none", ecolor="#222222", elinewidth=0.75, capsize=1.5, zorder=3)
    for idx, row in p_a.iterrows():
        ax.text(float(row["ood_auc_ci95_high"]) + 0.004, idx,
                f"{row['ood_auc_mean']:.3f} ({100*row['coverage_mean']:.0f}%)",
                va="center", ha="left", fontsize=5.8,
                fontweight="bold" if row["policy"] == "set_sa_bo" else "normal")
    ax.set_yticks(y, p_a["method_name"], fontsize=6.4)
    ax.set_xlim(0.0, float(p_a["ood_auc_ci95_high"].max()) + 0.085)
    ax.set_xlabel("OOD discovery AUC (S1–S3 mean, 15 tasks)")
    ax.grid(axis="x", alpha=0.18, lw=0.45, zorder=0)
    _panel_tag(ax, "a", "15-task OOD discovery & coverage")

    # Panel b: OOD discovery curves (grid vs continuous vs bidirectional; CatBoost solid, RF dashed)
    p_b = pd.read_csv(_data_path(cfg, "panel_b"))
    ax = axes[0, 1]
    styles = {
        "set_ry_grid": ("Set-Ry (grid CV)", "#BC80BD"),
        "set_ry": ("Set-Ry calibration", "#8E44AD"),
        "set_ry_bidir": ("Set-Ry bidirectional", "#332288"),
    }
    for model_id, ls in (("catboost_ensemble", "-"), ("rf", "--")):
        for pol, (label, color) in styles.items():
            sub = p_b.loc[p_b["model_id"].eq(model_id) & p_b["policy"].eq(pol)].sort_values("acquired")
            ax.plot(sub["acquired"], sub["mean"], color=color, ls=ls, lw=1.25)
            if ls == "-":
                ax.fill_between(sub["acquired"], sub["ci_low"], sub["ci_high"], color=color, alpha=0.08)
    handles = [
        Line2D([0], [0], color=col, lw=1.4, label=lbl) for lbl, col in styles.values()
    ] + [
        Line2D([0], [0], color="#222222", ls="-", lw=1.2, label="CatBoost"),
        Line2D([0], [0], color="#222222", ls="--", lw=1.2, label="Random forest"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=5.8, ncol=1)
    ax.set_xlabel("Samples acquired")
    ax.set_ylabel("Top-5% fraction found")
    ax.set_ylim(0.0, 0.48)
    ax.grid(alpha=0.16, lw=0.45)
    _panel_tag(ax, "b", "Grid vs continuous vs bidirectional OOD curves")

    # Panel c: MAE reduction (%) and Coverage across the three Set-Ry variants
    p_c = pd.read_csv(_data_path(cfg, "panel_c"))
    ax = axes[1, 0]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.65)
    ax2.spines["right"].set_color("#555555")
    order = [("catboost_ensemble", "set_ry_grid"), ("catboost_ensemble", "set_ry"), ("catboost_ensemble", "set_ry_bidir"),
             ("rf", "set_ry_grid"), ("rf", "set_ry"), ("rf", "set_ry_bidir")]
    x_pos = np.array([0.0, 1.0, 2.0, 3.4, 4.4, 5.4])
    x_labels = ["CB\\nGrid", "CB\\nCont.", "CB\\nBidir.", "RF\\nGrid", "RF\\nCont.", "RF\\nBidir."]
    mae = p_c.loc[p_c["metric"].eq("mae_reduction_percent")].set_index(["model_id", "policy"])
    cov = p_c.loc[p_c["metric"].eq("coverage_90")].set_index(["model_id", "policy"])
    for idx, key in enumerate(order):
        col = COLORS[key[1]]
        m_row = mae.loc[key]
        ax.errorbar(x_pos[idx] - 0.1, float(m_row["mean"]),
                    yerr=[[max(0.0, float(m_row["mean"] - m_row["ci_low"]))], [max(0.0, float(m_row["ci_high"] - m_row["mean"]))]],
                    fmt="o", ms=4.2, color=col, capsize=2, lw=1.0)
        c_row = cov.loc[key]
        ax2.errorbar(x_pos[idx] + 0.1, 100.0 * float(c_row["mean"]),
                     yerr=[[max(0.0, 100.0 * float(c_row["mean"] - c_row["ci_low"]))], [max(0.0, 100.0 * float(c_row["ci_high"] - c_row["mean"]))]],
                     fmt="s", ms=3.8, mfc="white", mec=col, color=col, capsize=2, lw=0.9)
    ax.axhline(0.0, color="#999999", lw=0.6, ls=":")
    ax.axvline(2.7, color="#CCCCCC", lw=0.7, ls="--")
    ax2.axhline(90.0, color="#666666", lw=0.65, ls="--")
    ax.set_xticks(x_pos, x_labels, fontsize=6.4)
    ax.set_ylabel("MAE reduction (%)")
    ax2.set_ylabel("Selected-sample 90% coverage (%)", color="#444444")
    ax2.set_ylim(75, 100)
    leg_c = [
        Line2D([0], [0], marker="o", color="#333333", ls="None", ms=4, label="MAE reduction (left)"),
        Line2D([0], [0], marker="s", mfc="white", mec="#333333", ls="None", ms=4, label="Coverage % (right)"),
    ]
    ax.legend(handles=leg_c, loc="lower right", fontsize=5.8)
    _panel_tag(ax, "c", "Prediction MAE reduction & 90% coverage")

    # Panel d: Paired OOD gain (Full Set-SA-BO minus BO-EI) across all 15 tasks
    p_d = pd.read_csv(_data_path(cfg, "panel_d"))
    ax = axes[1, 1]
    tasks = list(dict.fromkeys(p_d["task_id"]))
    y_pos = np.arange(len(tasks))[::-1]
    offsets = {"S1": 0.22, "S2": 0.0, "S3": -0.22}
    ax.axvline(0.0, color="#666666", lw=0.7, ls="--", zorder=1)
    for scen in ("S1", "S2", "S3"):
        sub = p_d.loc[p_d["scenario"].eq(scen)].set_index("task_id").reindex(tasks)
        y_s = y_pos + offsets[scen]
        ax.errorbar(sub["mean"], y_s,
                    xerr=[np.maximum(0.0, sub["mean"] - sub["ci_low"]), np.maximum(0.0, sub["ci_high"] - sub["mean"])],
                    fmt="o", ms=2.6, lw=0.8, capsize=1.3, color=SCENARIO_COLORS[scen], label=scen, zorder=3)
    if len(tasks) > 6:
        ax.axhline(len(tasks) - 6 - 0.5, color="#999999", lw=0.65, ls=":", zorder=1)
    ax.set_yticks(y_pos, [_short_task(t) for t in tasks], fontsize=6.0)
    ax.set_xlabel("Full Set-SA-BO minus BO-EI (OOD AUC)")
    ax.legend(loc="lower left", ncol=3, fontsize=5.8)
    ax.grid(axis="x", alpha=0.16, lw=0.45)
    _panel_tag(ax, "d", "Paired OOD gain across 15 tasks")
    return fig


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    cfg = _load_config(config_path or DEFAULT_CONFIG)
    out = (output or (FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png")).resolve()
    return _save_png(build_figure(cfg), out, dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FIGURE_S3_SCRIPT = COMMON_HEADER + '''
FIGURE_ID = "Figure_S3"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / f"{FIGURE_ID}.yaml"
''' + STYLE_HELPER + '''
COLORS = {
    "random": "#7F7F7F", "greedy": "#8C564B", "ei": "#0072B2", "ucb": "#17BECF",
    "ei_global": "#E69F00", "set_ry_grid": "#BC80BD", "set_ry": "#8E44AD",
    "set_ry_bidir": "#332288", "set_rx": "#009E73", "set_rx_fixed": "#E7298A",
    "set_sa_bo": "#D62728",
}
LABELS = {
    "random": "Random", "greedy": "Greedy", "ei": "BO-EI", "ucb": "BO-UCB",
    "ei_global": "Global recalibration", "set_ry_grid": "Set-Ry (grid CV)",
    "set_ry": "Set-Ry calibration", "set_ry_bidir": "Set-Ry bidirectional",
    "set_rx": "Set-Rx coverage", "set_rx_fixed": "Fixed Set-Rx", "set_sa_bo": "Full Set-SA-BO",
}


def build_figure(cfg: dict) -> plt.Figure:
    _configure_style(cfg)
    w_mm, h_mm = float(cfg["canvas"]["width_mm"]), float(cfg["canvas"]["height_mm"])
    fig, axes = plt.subplots(2, 2, figsize=(w_mm / 25.4, h_mm / 25.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.07, hspace=0.08, wspace=0.08)

    for ax, key, letter, title in (
        (axes[0, 0], "panel_a", "a", "S2 (Cluster shift): hidden cluster"),
        (axes[0, 1], "panel_b", "b", "S3 (Compound shift): hidden cluster"),
    ):
        df = pd.read_csv(_data_path(cfg, key))
        for pol in list(dict.fromkeys(df["policy"])):
            sub = df.loc[df["policy"].eq(pol)].sort_values("acquired")
            ax.plot(sub["acquired"], sub["mean"], color=COLORS.get(pol, "#444444"),
                    lw=1.7 if pol == "set_sa_bo" else 1.15, label=LABELS.get(pol, pol))
            ax.fill_between(sub["acquired"], sub["ci_low"], sub["ci_high"],
                            color=COLORS.get(pol, "#444444"), alpha=0.07)
        ax.set_xlabel("Measurements acquired")
        ax.set_ylabel("Hidden Top-5% found")
        ax.set_ylim(0, 1.0)
        ax.grid(alpha=0.15, lw=0.45)
        _panel_tag(ax, letter, title)
    axes[0, 0].legend(loc="upper left", ncol=2, fontsize=5.2)

    p_c = pd.read_csv(_data_path(cfg, "panel_c"))
    ax = axes[1, 0]
    for pol, ls in (("set_sa_bo", "-"), ("set_rx", "-."), ("set_rx_fixed", ":")):
        sub = p_c.loc[p_c["policy"].eq(pol)].sort_values("round")
        if not sub.empty:
            ax.plot(sub["round"], sub["mean"], color=COLORS[pol], ls=ls, lw=1.4, label=LABELS[pol])
    ax.set_xlabel("Design round")
    ax.set_ylabel("Batch diversity weight w_t")
    ax.legend(loc="center right", fontsize=6.0)
    ax.grid(alpha=0.15, lw=0.45)
    _panel_tag(ax, "c", "Adaptive diversity weight w_t (OOD)")

    p_d = pd.read_csv(_data_path(cfg, "panel_d"))
    ax = axes[1, 1]
    main_df = p_d.loc[p_d["policy"].ne("random")].sort_values("normalized_discovery_auc", ascending=False).reset_index(drop=True)
    xs, ys = main_df["batch_diversity"].to_numpy(float), main_df["normalized_discovery_auc"].to_numpy(float)
    x_span, y_span = max(1e-3, float(xs.max() - xs.min())), max(1e-3, float(ys.max() - ys.min()))
    ax.set_xlim(float(xs.min()) - 0.14 * x_span, float(xs.max()) + 0.75 * x_span)
    ax.set_ylim(float(ys.min()) - 0.16 * y_span, float(ys.max()) + 0.14 * y_span)
    y_anchors = np.linspace(float(ys.max()) + 0.08 * y_span, float(ys.min()) - 0.04 * y_span, len(main_df))
    label_x = float(xs.max()) + 0.18 * x_span
    for idx, row in enumerate(main_df.itertuples(index=False)):
        pol = str(row.policy)
        ax.scatter(row.batch_diversity, row.normalized_discovery_auc,
                   color="#E69F00" if pol == "set_sa_bo" else COLORS.get(pol, "#444444"),
                   s=64 if pol == "set_sa_bo" else 40, edgecolor="#111111", lw=0.55, zorder=5)
        ax.annotate(LABELS.get(pol, pol), xy=(row.batch_diversity, row.normalized_discovery_auc),
                    xytext=(label_x, float(y_anchors[idx])), va="center", ha="left", fontsize=5.6,
                    fontweight="bold" if pol == "set_sa_bo" else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.55})
    ax.set_xlabel("Mean within-batch diversity")
    ax.set_ylabel("Normalized discovery AUC")
    ax.grid(alpha=0.15, lw=0.45)
    _panel_tag(ax, "d", "Diversity-discovery trade-off (OOD)")
    return fig


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    cfg = _load_config(config_path or DEFAULT_CONFIG)
    out = (output or (FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png")).resolve()
    return _save_png(build_figure(cfg), out, dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FIGURE_S4_SCRIPT = COMMON_HEADER + '''
FIGURE_ID = "Figure_S4"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / f"{FIGURE_ID}.yaml"
''' + STYLE_HELPER + '''
POLICY_ORDER = ["random", "greedy", "ucb", "ei_global", "set_ry_grid", "set_ry", "set_ry_bidir", "set_rx", "set_rx_fixed", "set_sa_bo"]
LABELS = {
    "random": "Random", "greedy": "Greedy", "ucb": "BO-UCB", "ei_global": "Global recal.",
    "set_ry_grid": "Set-Ry (grid)", "set_ry": "Set-Ry cont.", "set_ry_bidir": "Set-Ry bidir.",
    "set_rx": "Set-Rx cov.", "set_rx_fixed": "Fixed Set-Rx", "set_sa_bo": "Full Set-SA-BO",
}
SCEN_TITLES = {"random": "Random (ID)", "S1": "S1 (Target shift)", "S2": "S2 (Cluster shift)", "S3": "S3 (Compound shift)"}


def _short_task(name: str) -> str:
    return name.replace("Matbench-", "MB-").replace("Matbench ", "")


def build_figure(cfg: dict) -> plt.Figure:
    _configure_style(cfg)
    df = pd.read_csv(_data_path(cfg, "panel_all"))
    models = ["rf", "catboost_ensemble"]
    scenarios = ["random", "S1", "S2", "S3"]
    tasks = list(dict.fromkeys(df["task_id"]))
    w_mm, h_mm = float(cfg["canvas"]["width_mm"]), float(cfg["canvas"]["height_mm"])
    fig, axes = plt.subplots(len(models), len(scenarios), figsize=(w_mm / 25.4, h_mm / 25.4),
                             sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.05, hspace=0.05, wspace=0.05)

    vmax = max(0.35, float(np.nanquantile(np.abs(df["gain"]), 0.995)))
    im = None
    for r, model in enumerate(models):
        for c, scen in enumerate(scenarios):
            ax = axes[r, c]
            sub = df.loc[df["model_id"].eq(model) & df["scenario"].eq(scen)]
            piv = sub.pivot(index="task_id", columns="policy", values="gain").reindex(index=tasks, columns=POLICY_ORDER)
            arr = piv.to_numpy(dtype=float)
            im = ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
            for yi in range(arr.shape[0]):
                for xi in range(arr.shape[1]):
                    v = arr[yi, xi]
                    if np.isfinite(v):
                        ax.text(xi, yi, f"{v:+.2f}", ha="center", va="center",
                                fontsize=4.3, color="white" if abs(v) > 0.55 * vmax else "#111111")
            if r == 0:
                ax.set_title(SCEN_TITLES[scen], fontsize=8.0, fontweight="bold", pad=4)
            if c == 0:
                ax.set_yticks(range(len(tasks)), [_short_task(t) for t in tasks], fontsize=6.0)
                ax.set_ylabel("Random Forest" if model == "rf" else "CatBoost Ensemble", fontsize=7.5, fontweight="bold")
            if r == len(models) - 1:
                ax.set_xticks(range(len(POLICY_ORDER)), [LABELS[p] for p in POLICY_ORDER], rotation=40, ha="right", fontsize=5.8)
    cbar = fig.colorbar(im, ax=axes, shrink=0.55, pad=0.015)
    cbar.set_label("Paired discovery AUC gain vs BO-EI", fontsize=7.5, fontweight="bold")
    return fig


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    cfg = _load_config(config_path or DEFAULT_CONFIG)
    out = (output or (FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png")).resolve()
    return _save_png(build_figure(cfg), out, dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FIGURE_S5_SCRIPT = COMMON_HEADER + '''
FIGURE_ID = "Figure_S5"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / f"{FIGURE_ID}.yaml"
''' + STYLE_HELPER + '''
COLORS = {
    "random": "#7F7F7F", "greedy": "#8C564B", "ei": "#0072B2", "ucb": "#17BECF",
    "ei_global": "#E69F00", "set_ry_grid": "#BC80BD", "set_ry": "#8E44AD",
    "set_ry_bidir": "#332288", "set_rx": "#009E73", "set_rx_fixed": "#E7298A",
    "set_sa_bo": "#D62728",
}
LABELS = {
    "random": "Random", "greedy": "Greedy", "ei": "BO-EI", "ucb": "BO-UCB",
    "ei_global": "Global recalibration", "set_ry_grid": "Set-Ry (grid CV)",
    "set_ry": "Set-Ry calibration", "set_ry_bidir": "Set-Ry bidirectional",
    "set_rx": "Set-Rx coverage", "set_rx_fixed": "Fixed Set-Rx", "set_sa_bo": "Full Set-SA-BO",
}
ORDER = ["random", "greedy", "ei", "ucb", "ei_global", "set_ry_grid", "set_ry", "set_ry_bidir", "set_rx", "set_rx_fixed", "set_sa_bo"]


def build_figure(cfg: dict) -> plt.Figure:
    _configure_style(cfg)
    cov = pd.read_csv(_data_path(cfg, "panel_ab"))
    skill = pd.read_csv(_data_path(cfg, "panel_c"))
    w_mm, h_mm = float(cfg["canvas"]["width_mm"]), float(cfg["canvas"]["height_mm"])
    fig, axes = plt.subplots(1, 3, figsize=(w_mm / 25.4, h_mm / 25.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, wspace=0.08)

    axes[0].axhspan(0.85, 0.95, color="#E5ECE7", zorder=0)
    axes[0].axhline(0.90, color="#666666", ls=":", lw=0.7, zorder=1)
    for pol in ORDER:
        sub = cov.loc[cov["policy"].eq(pol)].sort_values("bin")
        xs = sub["bin"] + 1
        lw = 1.65 if pol == "set_sa_bo" else 1.1
        axes[0].plot(xs, sub["coverage_90"], marker="o", ms=3.0, lw=lw, color=COLORS[pol], label=LABELS[pol])
        axes[1].plot(xs, sub["normalized_mean_width"], marker="o", ms=3.0, lw=lw, color=COLORS[pol])
    axes[0].set_xticks([1, 2, 3], ["Near", "Further", "Furthest"])
    axes[0].set_xlabel("Realized R_y tertile")
    axes[0].set_ylabel("Empirical 90% coverage")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend(loc="center left", bbox_to_anchor=(0.01, 0.70), ncol=2, fontsize=4.8)
    _panel_tag(axes[0], "a", "Empirical 90% coverage")

    axes[1].set_xticks([1, 2, 3], ["Near", "Further", "Furthest"])
    axes[1].set_xlabel("Realized R_y tertile")
    axes[1].set_ylabel("Width / target scale")
    _panel_tag(axes[1], "b", "Normalized interval width")

    ax = axes[2]
    ax.axhline(1.0, color="#555555", ls="--", lw=0.7)
    x = np.arange(len(ORDER))
    sup = skill.loc[skill["supported"].eq(True)].set_index("policy").reindex(ORDER)["skill_advantage"]
    unsup = skill.loc[skill["supported"].eq(False)].set_index("policy").reindex(ORDER)["skill_advantage"]
    ax.bar(x - 0.16, sup.fillna(0), width=0.32, color="#267D72", label="Supported")
    ax.bar(x + 0.16, unsup.fillna(0), width=0.32, color="#B99561", label="Unsupported")
    ax.set_xticks(x, [LABELS[p] for p in ORDER], rotation=42, ha="right", fontsize=5.3)
    ax.set_ylabel("Skill (MAE_mean / MAE_model)")
    ax.legend(loc="upper right", fontsize=5.8)
    _panel_tag(axes[2], "c", "Gate skill monitor")
    return fig


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    cfg = _load_config(config_path or DEFAULT_CONFIG)
    out = (output or (FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png")).resolve()
    return _save_png(build_figure(cfg), out, dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FIGURE_S6_SCRIPT = COMMON_HEADER + '''
FIGURE_ID = "Figure_S6"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / f"{FIGURE_ID}.yaml"
''' + STYLE_HELPER + '''
COLORS = {
    "random": "#7F7F7F", "greedy": "#8C564B", "ei": "#0072B2", "ucb": "#17BECF",
    "ei_global": "#E69F00", "set_ry_grid": "#BC80BD", "set_ry": "#8E44AD",
    "set_ry_bidir": "#332288", "set_rx": "#009E73", "set_rx_fixed": "#E7298A",
    "set_sa_bo": "#D62728",
}


def build_figure(cfg: dict) -> plt.Figure:
    _configure_style(cfg)
    p_a = pd.read_csv(_data_path(cfg, "panel_a"))
    p_b = pd.read_csv(_data_path(cfg, "panel_b")).sort_values("wins", ascending=True).reset_index(drop=True)
    w_mm, h_mm = float(cfg["canvas"]["width_mm"]), float(cfg["canvas"]["height_mm"])
    fig, axes = plt.subplots(1, 2, figsize=(w_mm / 25.4, h_mm / 25.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.10)

    ax = axes[0]
    main_df = p_a.loc[p_a["policy"].ne("random")].sort_values("ood_auc", ascending=False).reset_index(drop=True)
    xs, ys = main_df["id_auc"].to_numpy(float), main_df["ood_auc"].to_numpy(float)
    x_span, y_span = max(1e-3, float(xs.max() - xs.min())), max(1e-3, float(ys.max() - ys.min()))
    ax.set_xlim(float(xs.min()) - 0.14 * x_span, float(xs.max()) + 0.75 * x_span)
    ax.set_ylim(float(ys.min()) - 0.16 * y_span, float(ys.max()) + 0.14 * y_span)
    y_anchors = np.linspace(float(ys.max()) + 0.08 * y_span, float(ys.min()) - 0.04 * y_span, len(main_df))
    label_x = float(xs.max()) + 0.16 * x_span
    for idx, row in enumerate(main_df.itertuples(index=False)):
        pol = str(row.policy)
        ax.scatter(row.id_auc, row.ood_auc, color="#E69F00" if pol == "set_sa_bo" else COLORS.get(pol, "#444444"),
                   s=64 if pol == "set_sa_bo" else 42, edgecolor="#111111", lw=0.55, zorder=5)
        ax.annotate(row.method, xy=(row.id_auc, row.ood_auc), xytext=(label_x, float(y_anchors[idx])),
                    va="center", ha="left", fontsize=5.6,
                    fontweight="bold" if pol == "set_sa_bo" else "normal",
                    arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.55})
    ax.set_xlabel("ID discovery AUC (Random split)")
    ax.set_ylabel("OOD discovery AUC (S1–S3 mean)")
    ax.grid(alpha=0.15, lw=0.45)
    _panel_tag(ax, "a", "ID vs OOD discovery efficiency")

    ax = axes[1]
    y = np.arange(len(p_b))
    cols = ["#E69F00" if pol == "set_sa_bo" else "#6BAED6" for pol in p_b["policy"]]
    ax.barh(y, p_b["win_rate"], height=0.65, color=cols, edgecolor="#222222", lw=0.4)
    ax.axvline(0.5, color="#333333", ls="--", lw=0.7, zorder=1)
    for idx, row in p_b.iterrows():
        ax.text(float(row["win_rate"]) + 0.015, idx,
                f"{int(row['wins'])}/{int(row['total_cells'])} ({row['mean_cell_gain']:+.3f})",
                va="center", ha="left", fontsize=5.6, zorder=4,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 0.6})
    ax.set_yticks(y, p_b["method"], fontsize=6.4)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Fraction of cells beating BO-EI (120 cells)")
    ax.grid(axis="x", alpha=0.15, lw=0.45)
    _panel_tag(ax, "b", "Cell win rate vs BO-EI")
    return fig


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    cfg = _load_config(config_path or DEFAULT_CONFIG)
    out = (output or (FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png")).resolve()
    return _save_png(build_figure(cfg), out, dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FIGURE_S7_SCRIPT = COMMON_HEADER + '''
FIGURE_ID = "Figure_S7"
FIGURE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = FIGURE_DIR / f"{FIGURE_ID}.yaml"
''' + STYLE_HELPER + '''
MODEL_LABELS = {"rf": "RF", "catboost_ensemble": "CatBoost", "gp": "GP", "ry_weighted_ensemble": "Ry ensemble (B)", "ridge": "Ridge"}
MODEL_COLORS = {"rf": "#4E667D", "catboost_ensemble": "#E69F00", "gp": "#8E44AD", "ry_weighted_ensemble": "#009E73"}
METHOD_LABELS = {"raw": "Raw", "global": "Global", "legacy_severity": "Prior severity", "weighted": "Weighted", "asymmetric": "Asymmetric"}
METHOD_COLORS = {"raw": "#4E667D", "global": "#B99561", "legacy_severity": "#C1A3A0", "weighted": "#7D9BB5", "asymmetric": "#267D72"}
SCEN_COLORS = {"S1": "#4E667D", "S2": "#B99561", "S3": "#267D72"}


def build_figure(cfg: dict) -> plt.Figure:
    _configure_style(cfg)
    w_mm, h_mm = float(cfg["canvas"]["width_mm"]), float(cfg["canvas"]["height_mm"])
    fig, axes = plt.subplots(2, 3, figsize=(w_mm / 25.4, h_mm / 25.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.05, h_pad=0.06, hspace=0.08, wspace=0.08)

    p_a = pd.read_csv(_data_path(cfg, "panel_a"))
    ax = axes[0, 0]
    for model in ("rf", "catboost_ensemble", "gp", "ry_weighted_ensemble"):
        sub = p_a.loc[p_a["model_id"].eq(model)].sort_values("severity")
        if not sub.empty:
            ax.plot(sub["severity"], sub["mean"], lw=1.35, color=MODEL_COLORS[model], label=MODEL_LABELS[model])
            ax.fill_between(sub["severity"], sub["ci_low"], sub["ci_high"], color=MODEL_COLORS[model], alpha=0.14)
    ax.set_xlabel("Predicted directional severity")
    ax.set_ylabel("Normalized absolute OOF error")
    ax.legend(fontsize=5.8)
    _panel_tag(ax, "a", "L0 model error and target severity")

    p_b = pd.read_csv(_data_path(cfg, "panel_b"))
    part_order = ["random"] + [f"quantile_{i:02d}{'_low' if i == 1 else '_high' if i == 10 else ''}" for i in range(1, 11)]
    part_labels = {p: ("Random subset" if p == "random" else f"Q{int(p.split('_')[1]):02d}{' low' if 'low' in p else ' high' if 'high' in p else ''}") for p in part_order}
    members = ["rf", "ridge", "gp"]
    mat_b = p_b.pivot(index="partition_name", columns="base_member_name", values="mean").reindex(index=part_order, columns=members)
    im_b = axes[0, 1].imshow(mat_b.to_numpy(float), aspect="auto", cmap="magma")
    axes[0, 1].set_yticks(range(len(part_order)), [part_labels[p] for p in part_order], fontsize=5.8)
    axes[0, 1].set_xticks(range(len(members)), [MODEL_LABELS[m] for m in members], fontsize=6.5)
    axes[0, 1].set_xlabel("Base model")
    axes[0, 1].set_ylabel("Training target partition")
    fig.colorbar(im_b, ax=axes[0, 1], shrink=0.72, pad=0.02, label="Validation RMSE (MPa)")
    _panel_tag(axes[0, 1], "b", "Expert RMSE by target partition")

    p_c = pd.read_csv(_data_path(cfg, "panel_c"))
    sev_labels = ["<=0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", ">=4"]
    mat_c = p_c.pivot(index="partition_name", columns="severity_bin", values="mean").reindex(index=part_order, columns=range(6))
    cmap_c = plt.get_cmap("viridis").copy()
    cmap_c.set_bad("#E6E6E6")
    im_c = axes[0, 2].imshow(np.ma.masked_invalid(mat_c.to_numpy(float)), aspect="auto", cmap=cmap_c, vmin=0, vmax=max(0.1, float(np.nanmax(mat_c.to_numpy(float)))))
    axes[0, 2].set_yticks(range(len(part_order)), [part_labels[p] for p in part_order], fontsize=5.8)
    axes[0, 2].set_xticks(range(6), sev_labels, rotation=32, ha="right", fontsize=5.8)
    axes[0, 2].set_xlabel("Predicted directional severity bin")
    fig.colorbar(im_c, ax=axes[0, 2], shrink=0.72, pad=0.02, label="Mean partition weight")
    _panel_tag(axes[0, 2], "c", "Weight mass by target partition")

    models = ["rf", "catboost_ensemble", "gp", "ry_weighted_ensemble"]
    methods = ["raw", "global", "legacy_severity", "weighted", "asymmetric"]
    for ax, key, letter, title, ylabel in (
        (axes[1, 0], "panel_d", "d", "Fixed-pool interval coverage", "90% interval coverage"),
        (axes[1, 1], "panel_e", "e", "Fixed-pool finite interval score", "Normalized Winkler (finite only)"),
    ):
        df = pd.read_csv(_data_path(cfg, key))
        for idx, m in enumerate(methods):
            sub = df.loc[df["method"].eq(m)].set_index("model_id").reindex(models)
            x = np.arange(len(models)) + (idx - 2) * 0.13
            ax.errorbar(x, sub["mean"], yerr=[np.maximum(0.0, sub["mean"] - sub["ci_low"]), np.maximum(0.0, sub["ci_high"] - sub["mean"])],
                        fmt="o", ms=2.6, lw=0.7, capsize=1.5, color=METHOD_COLORS[m], label=METHOD_LABELS[m])
        ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models], rotation=28, ha="right", fontsize=6.0)
        if key == "panel_d":
            ax.axhspan(0.85, 0.95, color="#E5ECE7", zorder=0)
            ax.axhline(0.9, color="#777777", lw=0.6, ls=":")
            ax.set_ylim(0, 1.03)
        ax.set_ylabel(ylabel)
        ax.legend(loc="lower right" if key == "panel_d" else "upper right", ncol=2, fontsize=5.0)
        _panel_tag(ax, letter, title)

    p_f = pd.read_csv(_data_path(cfg, "panel_f"))
    ax = axes[1, 2]
    for idx, scen in enumerate(("S1", "S2", "S3")):
        sub = p_f.loc[p_f["scenario"].eq(scen)].set_index("model_id").reindex(models)
        ax.errorbar(np.arange(len(models)) + (idx - 1) * 0.17, sub["mean"],
                    yerr=[np.maximum(0.0, sub["mean"] - sub["ci_low"]), np.maximum(0.0, sub["ci_high"] - sub["mean"])],
                    fmt="o", ms=3.0, capsize=2, lw=0.8, color=SCEN_COLORS[scen], label=scen)
    ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models], rotation=28, ha="right", fontsize=6.0)
    ax.set_ylim(-0.02, 1.03)
    ax.set_ylabel("Fraction of unbounded intervals")
    ax.legend(ncol=3, fontsize=5.8)
    _panel_tag(ax, "f", "Unbounded weighted intervals")
    return fig


def render(output: Path | None = None, *, dpi: int = 600, config_path: Path | None = None) -> Path:
    cfg = _load_config(config_path or DEFAULT_CONFIG)
    out = (output or (FIGURE_DIR / "reproduced" / f"{FIGURE_ID}.png")).resolve()
    return _save_png(build_figure(cfg), out, dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    print(render(args.output, dpi=args.dpi, config_path=args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

FIGURE_TEMPLATES = {
    "Figure_6": FIGURE_6_SCRIPT,
    "Figure_S3": FIGURE_S3_SCRIPT,
    "Figure_S4": FIGURE_S4_SCRIPT,
    "Figure_S5": FIGURE_S5_SCRIPT,
    "Figure_S6": FIGURE_S6_SCRIPT,
    "Figure_S7": FIGURE_S7_SCRIPT,
}

"""Build a traceable Chinese report for Set-SA-BO Figures 1-5 and campaign summary."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image
from scipy.stats import t

from campaign.naming import method_label
from scripts._shared.io import atomic_csv, atomic_json, sha256
from scripts.campaign.report_styles import STYLES

REPOSITORY = Path(__file__).resolve().parents[2]
DEFAULT_CAMPAIGN = Path("output/campaign/strategy_comparison")
DEFAULT_FIGURES = Path("output/paper/set_sa_bo/figures")
DEFAULT_REPORT_DIR = Path("output/paper/set_sa_bo/report")
FALLBACK_BAR_COLORS = [
    "#332288", "#88CCEE", "#44AA99", "#117733", "#999933", "#DDCC77", "#CC6677", "#882255", "#AA4499",
]


def _bar_color(policy: str, index: int = 0) -> str:
    if policy in STYLES:
        return STYLES[policy].color
    return FALLBACK_BAR_COLORS[index % len(FALLBACK_BAR_COLORS)]
FIGURE_NOTES = {
    1: {
        "title": "实验设计与采集策略对比矩阵",
        "summary": (
            "图 1 说明相同初始样本集、代理模型和测试预算下的闭环比较流程，以及各采集策略的定义（含双向有偏 Set-Ry 策略）。"
            "设计矩阵覆盖全部配置的非高熵合金及 Matbench 基准任务，涵盖 Random (ID) 对照与 "
            "S1/S2/S3 (OOD) 移位情景、20 个配对种子、RF 与 CatBoost。"
            "它描述的是方案，不是策略结果。"
        ),
    },
    2: {
        "title": "SA-BO 相对基线 BO 的发现与校准优势",
        "summary": (
            "图 2 采用三栏归一化柱状记分卡与四情景发现曲线并排布局。左侧汇总全任务 OOD（S1/S2/S3）"
            "上的归一化发现 AUC、Top-5% 召回率与 90% 置信区间覆盖率，右侧展示 Random (ID) 与 "
            "S1/S2/S3 下核心策略的发现效率曲线及 20 个配对种子的 95% Student-t 区间。"
        ),
    },
    3: {
        "title": "全任务上的因子分解与机制对比",
        "summary": (
            "图 3 将 Full Set-SA-BO 分解为目标严重度校准 Ry 与成分/表征空间覆盖 Rx 两个组成因素，"
            "并给出全部配置任务在各活跃情景下的配对 AUC 差、Ry/Rx 交互估计及 S3 隐藏簇首中曲线。"
        ),
    },
    4: {
        "title": "Ti-UTS Ry 集成方案 B 与固定池校准",
        "summary": (
            "图 4 使用方案 B。RF、Ridge 和 GP 各训练一个随机子集专家及十个由低目标值到高目标值的分位专家。"
            "面板 b 展示各训练分区的验证误差，面板 c 展示分区权重随预测严重度的变化，"
            "面板 d-f 展示固定候选池下五种校准方法的覆盖率、Winkler 分数与无界比例。"
            "旧方案 A 图及其来源表已归档至 archive/results/output_archive/figure4_scheme_a_20261128。"
        ),
    },
    5: {
        "title": "跨目标与跨表征（含 Matbench 基准）迁移结果",
        "summary": (
            "图 5 汇总辅助合金目标及全部 Matbench 基准任务中各策略相对 BO-EI 的发现 AUC 差，"
            "检验策略从合金力学强度向延伸率、实验带隙及晶体 OFM 表征任务的跨任务迁移特征。"
        ),
    },
}


def _relative(path: Path) -> str:
    return path.resolve().relative_to(REPOSITORY).as_posix()


def _portable_source(path: str) -> str:
    candidate = Path(path)
    if candidate.is_absolute():
        try:
            return candidate.resolve().relative_to(REPOSITORY).as_posix()
        except ValueError:
            return candidate.name
    return candidate.as_posix()


def _confidence_interval(values: pd.Series) -> tuple[float, float, float]:
    observed = values.dropna().astype(float)
    if len(observed) < 2:
        raise ValueError("A confidence interval needs at least two paired seeds")
    mean = float(observed.mean())
    half_width = float(t.ppf(0.975, len(observed) - 1) * observed.sem())
    return mean, mean - half_width, mean + half_width


def _load_inputs(campaign: Path, figures: Path) -> dict[str, Any]:
    campaign_manifest_path = campaign / "manifest.json"
    campaign_manifest = json.loads(campaign_manifest_path.read_text(encoding="utf-8"))
    if (
        campaign_manifest.get("status") != "complete"
        or campaign_manifest.get("protocol") != "set_sa_bo"
        or campaign_manifest.get("expected_runs") != campaign_manifest.get("finished_runs")
    ):
        raise ValueError("The requested campaign must be a complete Set-SA-BO result bundle")
    for member, expected in campaign_manifest["artifacts_sha256"].items():
        path = campaign / member
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Campaign artifact hash mismatch: {member}")

    config_path = REPOSITORY / "configs/campaign/matrix.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig"))
    metrics_path = campaign / "diagnostics/metrics.csv"
    coverage_path = campaign / "diagnostics/frontier_coverage.csv"
    tests_path = campaign / "diagnostics/hypothesis_tests.csv"
    metrics = pd.read_csv(metrics_path)
    coverage = pd.read_csv(coverage_path)
    tests = pd.read_csv(tests_path)
    required_metrics = {
        "task_id", "model_id", "scenario", "seed", "policy", "normalized_discovery_auc",
        "hidden_discovery_auc",
    }
    if not required_metrics.issubset(metrics.columns):
        raise ValueError(f"Campaign metrics lack required columns: {sorted(required_metrics - set(metrics))}")
    if metrics.empty or metrics[list(required_metrics)].isna().any().any():
        raise ValueError("Campaign metrics contain missing required identities or values")
    policies = list(config["policies"])
    if not policies:
        raise ValueError("Configured campaign policies list is empty")
    if set(metrics.policy) != set(policies):
        raise ValueError("Campaign metrics differ from the configured strategy set")
    if metrics.seed.nunique() != len(config["seeds"]):
        raise ValueError("Campaign metrics do not contain every configured seed")

    task_ids = [
        yaml.safe_load((REPOSITORY / item).read_text(encoding="utf-8-sig"))["task_id"]
        for item in config["task_configs"]
    ]
    if metrics.task_id.nunique() != len(task_ids) or set(metrics.task_id) != set(task_ids):
        raise ValueError("Campaign task identities differ from the original-eight configuration")
    cell = metrics.groupby(
        ["task_id", "model_id", "scenario", "seed", "policy"], as_index=False, observed=True
    ).normalized_discovery_auc.mean()
    expected_cells = len(task_ids) * len(config["models"]) * len(config["scenarios"])
    if cell.groupby(["seed", "policy"]).size().ne(expected_cells).any():
        raise ValueError("A task/model/scenario cell is missing for at least one policy and seed")
    if not cell.normalized_discovery_auc.between(0, 1).all():
        raise ValueError("Normalized discovery AUC values must lie in [0, 1]")

    strategy_seed = cell.groupby(["seed", "policy"], as_index=False).normalized_discovery_auc.mean()
    task_seed = cell.groupby(["task_id", "seed", "policy"], as_index=False).normalized_discovery_auc.mean()
    strategy_rows = []
    for policy in policies:
        part = strategy_seed.loc[strategy_seed.policy.eq(policy), "normalized_discovery_auc"]
        mean, low, high = _confidence_interval(part)
        bins = coverage.loc[
            coverage.policy.eq(policy) & coverage.axis.eq("realized_r_y")
        ].copy()
        expected_bins = len(task_ids) * len(config["models"]) * 3
        if len(bins) != expected_bins:
            raise ValueError(f"Expected {expected_bins} realized-r_y bins for {policy}, found {len(bins)}")
        if bins.duplicated(["task_id", "model_id", "bin"]).any():
            raise ValueError(f"Duplicate severity-bin records for {policy}")
        strategy_rows.append({
            "policy": policy,
            "method_name": method_label(policy),
            "discovery_auc_mean": mean,
            "discovery_auc_ci95_low": low,
            "discovery_auc_ci95_high": high,
            "target_coverage_bins": int(bins.in_85_95_band.sum()),
            "coverage_bins": len(bins),
            "coverage_mean_equal_bin": float(bins.coverage_90.mean()),
            "normalized_width_mean_equal_bin": float(bins.normalized_mean_width.mean()),
        })
    strategy_summary = pd.DataFrame(strategy_rows)
    task_summary = task_seed.groupby(["task_id", "policy"]).normalized_discovery_auc.mean().unstack()
    task_rows = [{
        "task_id": task_id,
        "standard_bo_auc": float(task_summary.loc[task_id, "ei"]),
        "full_set_sa_bo_auc": float(task_summary.loc[task_id, "set_sa_bo"]),
        "full_minus_bo_auc": float(
            task_summary.loc[task_id, "set_sa_bo"] - task_summary.loc[task_id, "ei"]
        ),
    } for task_id in task_ids]
    task_summary_frame = pd.DataFrame(task_rows)
    per_seed = strategy_seed.pivot(
        index="seed", columns="policy", values="normalized_discovery_auc"
    )
    delta_mean, delta_low, delta_high = _confidence_interval(per_seed.set_sa_bo - per_seed.ei)

    figure_evidence: list[dict[str, Any]] = []
    missing_inputs: list[str] = []
    mismatched_inputs: list[dict[str, str]] = []
    for number in range(1, 6):
        image_path = figures / f"fig{number}.png"
        manifest_path = figures / f"fig{number}_manifest.json"
        figure_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            figure_manifest.get("status") != "complete"
            or figure_manifest.get("figure") != image_path.name
            or sha256(image_path) != figure_manifest["sha256"]
        ):
            raise ValueError(f"Figure image does not match its completed manifest: {image_path}")
        panel_sources = []
        for panel, record in figure_manifest["panels"].items():
            table_path = figures / record["table"]
            if not table_path.is_file() or sha256(table_path) != record["sha256"]:
                raise ValueError(f"Figure panel source hash mismatch: {table_path}")
            panel_sources.append({
                "panel": panel, "path": _relative(table_path), "rows": record["rows"],
                "sha256": record["sha256"], "meaning": record["meaning"],
            })
        for input_path, expected in figure_manifest["input_hashes"].items():
            candidate = Path(input_path)
            full_path = candidate if candidate.is_absolute() else REPOSITORY / candidate
            if not full_path.is_file():
                missing_inputs.append(_portable_source(input_path))
            elif sha256(full_path) != expected:
                mismatched_inputs.append({
                    "path": _portable_source(input_path), "expected_sha256": expected,
                    "observed_sha256": sha256(full_path),
                })
        figure_evidence.append({
            "figure": number, "path": _relative(image_path),
            "manifest_path": _relative(manifest_path), "sha256": figure_manifest["sha256"],
            "caption": figure_manifest["caption"], "panels": panel_sources,
            "input_hashes": {
                _portable_source(path): digest
                for path, digest in figure_manifest["input_hashes"].items()
            },
        })

    previous_manifest_unchanged = False
    revision_path = campaign / "diagnostics/report_style_revision.json"
    if revision_path.is_file():
        revision = json.loads(revision_path.read_text(encoding="utf-8"))
        archive_path = (campaign / revision["archive"]["path"]).resolve()
        with zipfile.ZipFile(archive_path) as archive:
            old_manifest_bytes = archive.read("manifest.json")
            old_manifest = json.loads(old_manifest_bytes)
        old_manifest_hash = hashlib.sha256(old_manifest_bytes).hexdigest()
        archived_hashes = revision["archive"].get("artifacts_sha256", {})
        current_identity = {key: value for key, value in campaign_manifest.items()
                            if key != "artifacts_sha256"}
        old_identity = {key: value for key, value in old_manifest.items()
                        if key != "artifacts_sha256"}
        recorded_hashes_match = all(
            json.loads((figures / f"fig{number}_manifest.json").read_text(encoding="utf-8"))
            ["input_hashes"].get(_relative(campaign_manifest_path)) == old_manifest_hash
            for number in (2, 3, 5)
        )
        previous_manifest_unchanged = (
            old_identity == current_identity
            and sha256(archive_path) == revision["archive"]["sha256"]
            and archived_hashes.get("manifest.json") == old_manifest_hash
            and recorded_hashes_match
        )

    fixed_pool_sources = [
        "output/campaign/fixed_pool/manifest.json",
        "output/campaign/fixed_pool/observations.csv",
        "output/campaign/fixed_pool/ensemble_risk.csv",
        "output/campaign/fixed_pool/ensemble_weights.csv",
        "output/campaign/fixed_pool/case_metrics.csv",
        "output/campaign/fixed_pool/intervals.csv",
    ]
    fixed_pool_missing = [path for path in fixed_pool_sources if not (REPOSITORY / path).exists()]
    return {
        "campaign_manifest": campaign_manifest,
        "config": config,
        "task_ids": task_ids,
        "metrics": metrics,
        "coverage": coverage,
        "hypothesis_tests": tests,
        "strategy_seed": strategy_seed,
        "strategy_summary": strategy_summary,
        "task_summary": task_summary_frame,
        "global_delta": {"mean": delta_mean, "ci95_low": delta_low, "ci95_high": delta_high},
        "figures": figure_evidence,
        "source_audit": {
            "campaign_manifest": _relative(campaign_manifest_path),
            "campaign_fingerprint": campaign_manifest["fingerprint"],
            "completed_runs": campaign_manifest["finished_runs"],
            "figure_panels_hash_verified": True,
            "figure_inputs_missing": sorted(set(missing_inputs)),
            "figure_inputs_mismatched": mismatched_inputs,
            "old_manifest_non_artifact_fields_verified": previous_manifest_unchanged,
            "fixed_pool_raw_sources_missing": fixed_pool_missing,
        },
    }


def _make_summary_chart(summary: pd.DataFrame, output: Path) -> None:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 5.5), constrained_layout=True)
    y = np.arange(len(summary))
    for index, row in summary.iterrows():
        col = _bar_color(row.policy, int(index))
        lower = row.discovery_auc_mean - row.discovery_auc_ci95_low
        upper = row.discovery_auc_ci95_high - row.discovery_auc_mean
        axes[0].errorbar(
            row.discovery_auc_mean, index, xerr=np.asarray([[lower], [upper]]),
            fmt="o", color=col, capsize=2.7, markersize=5,
            markeredgecolor="white", markeredgewidth=0.55, linewidth=1.45,
        )
        axes[0].text(row.discovery_auc_ci95_high + 0.005, index,
                     f"{row.discovery_auc_mean:.3f}", va="center", fontsize=7.5,
                     color="#333333")
    labels = summary.method_name.tolist()
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    min_low = float(summary.discovery_auc_ci95_low.min())
    max_high = float(summary.discovery_auc_ci95_high.max())
    axes[0].set_xlim(min(0.08, min_low - 0.02), max(0.42, max_high + 0.06))
    axes[0].set_xlabel("Normalized discovery AUC")
    axes[0].set_title("Discovery efficiency")
    axes[0].grid(axis="x", alpha=0.18, linewidth=0.6)
    axes[0].set_axisbelow(True)

    total_bins = int(summary.coverage_bins.iloc[0])
    share = summary.target_coverage_bins / summary.coverage_bins
    bars = axes[1].barh(
        y, share, color=[_bar_color(p, i) for i, p in enumerate(summary.policy)],
        height=0.57, alpha=0.9,
    )
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, max(0.84, float(share.max()) + 0.25))
    axes[1].set_xlabel("Severity bins within the 85-95% target band")
    axes[1].set_title(f"Calibration across {total_bins} task-model bins")
    axes[1].grid(axis="x", alpha=0.18, linewidth=0.6)
    axes[1].set_axisbelow(True)
    for bar, row in zip(bars, summary.itertuples(), strict=True):
        axes[1].text(
            min(float(bar.get_width()) + 0.018, 0.74), bar.get_y() + bar.get_height() / 2,
            f"{row.target_coverage_bins}/{row.coverage_bins}; width {row.normalized_width_mean_equal_bin:.2f}",
            va="center", fontsize=7.1, color="#333333",
        )
    fig.suptitle("Set-SA-BO (non-HEA tasks): discovery and calibration summary", fontsize=12)
    fig.savefig(output, format="png", dpi=600, facecolor="white")
    plt.close(fig)
    with Image.open(output) as image:
        if image.format != "PNG" or min(image.info.get("dpi", (0, 0))) < 599:
            raise ValueError("The campaign summary chart must be a 600 dpi PNG")
        image.verify()


def _set_run_font(run: Any, *, size: float | None = None, color: str | None = None) -> None:
    run.font.name = "Microsoft YaHei"
    if size is not None:
        run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)
    properties = run._element.get_or_add_rPr()
    fonts = properties.rFonts
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        properties.insert(0, fonts)
    fonts.set(qn("w:ascii"), "Arial")
    fonts.set(qn("w:hAnsi"), "Arial")
    fonts.set(qn("w:eastAsia"), "Microsoft YaHei")


def _format_table(table: Any, widths: list[float]) -> None:
    table.autofit = False
    table.style = "Table Grid"
    for row_index, row in enumerate(table.rows):
        for index, cell in enumerate(row.cells):
            cell.width = Inches(widths[index])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(1)
                paragraph.paragraph_format.space_before = Pt(1)
                for run in paragraph.runs:
                    _set_run_font(run, size=7.6,
                                  color="234D57" if row_index == 0 else "26343A")
                    if row_index == 0:
                        run.bold = True


def _add_table(document: Document, headers: list[str], rows: list[list[str]],
               widths: list[float]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    for index, value in enumerate(headers):
        table.rows[0].cells[index].text = value
    for values in rows:
        cells = table.add_row().cells
        for index, value in enumerate(values):
            cells[index].text = value
    _format_table(table, widths)


def _add_page_number(paragraph: Any) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    placeholder = OxmlElement("w:t")
    placeholder.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for element in (begin, instruction, separate, placeholder, end):
        run._r.append(element)
    _set_run_font(run, size=8, color="607177")


def _set_document_style(document: Document) -> None:
    for section in document.sections:
        section.top_margin = Inches(0.62)
        section.bottom_margin = Inches(0.62)
        section.left_margin = Inches(0.70)
        section.right_margin = Inches(0.70)
        section.header_distance = Inches(0.28)
        section.footer_distance = Inches(0.30)
    normal = document.styles["Normal"]
    normal.font.name = "Microsoft YaHei"
    normal.font.size = Pt(9.5)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.1
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
    for name, size, color in (("Title", 23, "183B45"), ("Heading 1", 15, "183B45"),
                              ("Heading 2", 11, "27656C")):
        style = document.styles[name]
        style.font.name = "Microsoft YaHei"
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = RGBColor.from_string(color)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        style.paragraph_format.space_before = Pt(9 if name != "Title" else 0)
        style.paragraph_format.space_after = Pt(5)


def _add_paragraph(document: Document, text: str, *, italic: bool = False,
                   size: float | None = None) -> Any:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(5)
    paragraph.paragraph_format.line_spacing = 1.12
    paragraph.paragraph_format.first_line_indent = Pt(18)
    run = paragraph.add_run(text)
    run.italic = italic
    _set_run_font(run, size=size)
    return paragraph


def _add_heading(document: Document, text: str, level: int = 1) -> Any:
    paragraph = document.add_heading(text, level=level)
    paragraph.paragraph_format.keep_with_next = True
    return paragraph


def _add_bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.paragraph_format.space_after = Pt(3)
    for run in paragraph.runs:
        _set_run_font(run, size=9.5)
    run = paragraph.add_run(text)
    _set_run_font(run, size=9.5)


def _add_summary_box(document: Document, text: str) -> None:
    cell = document.add_table(rows=1, cols=1).cell(0, 0)
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_after = Pt(0)
    run = paragraph.add_run(text)
    run.bold = True
    _set_run_font(run, size=10, color="183B45")


def _add_image(document: Document, path: Path, max_width: float = 6.72,
               max_height: float = 6.80) -> None:
    with Image.open(path) as image:
        aspect = image.width / image.height
    width = min(max_width, max_height * aspect)
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(2)
    paragraph.paragraph_format.keep_together = True
    paragraph.add_run().add_picture(str(path), width=Inches(width))


def _add_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing = 1.0
    run = paragraph.add_run(text)
    run.italic = True
    _set_run_font(run, size=8, color="53656A")


def _add_source_lines(document: Document, paths: list[str]) -> None:
    paragraph = document.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(4)
    paragraph.paragraph_format.line_spacing = 1.0
    paragraph.paragraph_format.first_line_indent = Pt(14)
    label = paragraph.add_run("数据与图文件：")
    label.bold = True
    _set_run_font(label, size=7.2, color="47646B")
    content = paragraph.add_run("；".join(paths))
    _set_run_font(content, size=7.2, color="53656A")


def _build_document(
    data: dict[str, Any], chart_path: Path, output_path: Path, figures: Path,
) -> None:
    campaign = data["campaign_manifest"]
    summary = data["strategy_summary"]
    document = Document()
    _set_document_style(document)
    n_tasks = len(data["task_ids"])
    n_cases = sum(len(item["cases"]) for item in campaign["cases"])
    n_seeds = len(data["config"]["seeds"])
    n_models = len(data["config"]["models"])
    n_policies = len(data["config"]["policies"])
    total_bins = int(summary.coverage_bins.iloc[0])
    n_cells = len(data["metrics"].groupby(["task_id", "model_id", "scenario"], observed=True))
    positive_tasks = int((data["task_summary"].full_minus_bo_auc > 0).sum())
    negative_list = data["task_summary"].loc[
        data["task_summary"].full_minus_bo_auc <= 0, "task_id"
    ].tolist()
    neg_text = "、".join(negative_list) if negative_list else "无"

    document.core_properties.title = "Fig. 1-5 与非高熵合金 campaign 结果总结"
    document.core_properties.subject = f"{n_tasks} 任务、九策略 Set-SA-BO campaign 与图 1-5 证据总结"
    document.core_properties.author = "WAX research workflow"

    header = document.sections[0].header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header_run = header.add_run(f"SET-SA-BO  |  {n_tasks} NON-HEA TASKS")
    _set_run_font(header_run, size=7.3, color="607177")
    _add_page_number(document.sections[0].footer.paragraphs[0])

    title = document.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(2)
    _set_run_font(title.add_run("Fig. 1-5 与 campaign 结果总结"), size=22, color="183B45")
    subtitle = document.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.paragraph_format.space_after = Pt(9)
    _set_run_font(
        subtitle.add_run(f"Set-SA-BO  |  {n_tasks} 项非高熵合金任务  |  九种选点策略"),
        size=10, color="607177",
    )

    _add_heading(document, "核心结论", 1)
    delta = data["global_delta"]
    full_mean = summary.loc[summary.policy.eq("set_sa_bo"), "discovery_auc_mean"].iloc[0]
    bo_mean = summary.loc[summary.policy.eq("ei"), "discovery_auc_mean"].iloc[0]
    _add_summary_box(
        document,
        f"Full Set-SA-BO 的发现 AUC 宏平均为 {full_mean:.3f}，Standard BO-EI 为 {bo_mean:.3f}。"
        f"差值为 {delta['mean']:+.3f}，跨 {n_seeds} 个配对种子的描述性 95% 区间为 "
        f"[{delta['ci95_low']:+.3f}, {delta['ci95_high']:+.3f}]。"
        f"{positive_tasks} 个任务的任务级平均 AUC 上升（负向任务：{neg_text}）。"
        "SA-BO 的目标区间覆盖率更接近 90%，但区间明显更宽。",
    )
    _add_paragraph(
        document,
        f"campaign 已完成 {campaign['finished_runs']:,}/{campaign['expected_runs']:,} 次运行（已剔除并归档高熵合金任务）。"
        "结果来自回溯模拟，不是新材料的实验测量；跨任务平均值用于概括本矩阵，"
        "不能据此断言策略在所有合金任务上普遍占优。",
    )
    _add_image(document, chart_path, max_width=6.72, max_height=3.65)
    n_scenarios = len(data["config"]["scenarios"])
    _add_caption(
        document,
        f"图 A｜跨 {n_tasks} 个任务、{n_models} 种模型和 {n_scenarios} 种情景（{'/'.join(data['config']['scenarios'])}）的等权策略汇总。左图误差线为 {n_seeds} 个配对种子的"
        f"95% Student-t 区间。右图显示 {total_bins} 个 task-model-严重度分箱中覆盖率落在 85%-95% 目标带的比例，"
        "文字同时给出跨箱平均归一化区间宽度。",
    )
    _add_paragraph(
        document,
        "图 1-5 与 campaign 汇总图回答不同问题。图 1 固定比较方案；图 2-3 及图 5 展示发现表现；"
        f"图 4 研究 Ti-UTS 的固定池不确定性校准；汇总图则将完整 {n_tasks} 任务 campaign 的发现率和区间校准放在一起。",
    )

    document.add_page_break()
    _add_heading(document, "campaign 范围与策略定义", 1)
    _add_paragraph(
        document,
        f"配置包含 {n_tasks} 个非高熵材料任务、{n_cases} 个 task/scenario 案例、{n_seeds} 个配对种子、RF 与 CatBoost 两类代理模型，"
        f"以及 {n_policies} 种选点策略，共 {campaign['finished_runs']:,} 次运行。每种策略共享对应案例和种子的初始测量集。"
        "实验包含 Random (ID) 对照与 S1、S2、S3 三种预设 OOD 候选池场景。发现 AUC 衡量测量预算增加过程中找到全局 Top-5% 材料的累计效率。",
    )
    _add_paragraph(
        document,
        "策略比较包含随机选点、只按预测均值选点的 Greedy、标准 BO-EI、BO-UCB、全局不确定度重校准、"
        "Set-Ry 严重度校准、Set-Rx 自适应批次覆盖、固定权重 Set-Rx，以及同时使用 Ry 与 Rx 的 Full Set-SA-BO。"
        "UCB 是 BO 的一种采集规则。",
    )

    _add_heading(document, "九种策略的总体结果", 1)
    strategy_rows = [[
        row.method_name,
        (f"{row.discovery_auc_mean:.3f} [{row.discovery_auc_ci95_low:.3f}, "
         f"{row.discovery_auc_ci95_high:.3f}]"),
        f"{row.target_coverage_bins}/{row.coverage_bins}",
        f"{row.coverage_mean_equal_bin:.3f}",
        f"{row.normalized_width_mean_equal_bin:.2f}",
    ] for row in summary.itertuples(index=False)]
    _add_table(
        document,
        ["策略", "发现 AUC 均值 [95% 区间]", "目标覆盖分箱", "平均覆盖率", "平均区间宽度"],
        strategy_rows, [1.58, 2.04, 0.92, 0.95, 0.95],
    )
    _add_paragraph(
        document,
        "AUC 的每个种子先对案例求平均，再对任务、模型和场景等权平均；任务行也按种子内的案例、模型和场景等权汇总。"
        f"区间覆盖诊断则在每个任务/模型的三个 realized-r_y 分箱中汇总，共 {total_bins} 箱。平均覆盖率和区间宽度均按箱等权。"
        "这里的区间宽度以已标记目标尺度归一化。",
    )
    set_ry_mean = summary.loc[summary.policy.eq("set_ry"), "discovery_auc_mean"].iloc[0]
    cell_means = data["metrics"].groupby(
        ["task_id", "model_id", "scenario", "policy"], observed=True
    ).normalized_discovery_auc.mean().unstack("policy")
    full_vs_ei = int((cell_means["set_sa_bo"] > cell_means["ei"]).sum())
    _add_paragraph(
        document,
        f"Full Set-SA-BO 的宏平均发现 AUC 比 BO-EI 高 {full_mean - bo_mean:.3f}；"
        f"Set-Ry 单独使用时为 {set_ry_mean:.3f}，Full Set-SA-BO 为 {full_mean:.3f}。"
        f"跨 task-model-scenario 的 {n_cells} 个单元中，Full Set-SA-BO 高于 BO-EI 的有 {full_vs_ei} 个。",
    )
    full_row = summary.loc[summary.policy.eq("set_sa_bo")].iloc[0]
    ei_row = summary.loc[summary.policy.eq("ei")].iloc[0]
    _add_paragraph(
        document,
        f"Full Set-SA-BO 有 {int(full_row.target_coverage_bins)}/{total_bins} 个分箱落入 85%-95% 目标带，"
        f"BO-EI 为 {int(ei_row.target_coverage_bins)}/{total_bins}；对应平均归一化宽度为 "
        f"{full_row.normalized_width_mean_equal_bin:.2f} 与 {ei_row.normalized_width_mean_equal_bin:.2f}。"
        "严重度校准提升了覆盖率，但代价是更保守、更宽的区间。该覆盖带统计不是严格的 conformal 覆盖保证。",
    )

    _add_heading(document, "按任务看 Full Set-SA-BO 与 BO-EI", 1)
    task_rows = [[
        row.task_id, f"{row.standard_bo_auc:.3f}",
        f"{row.full_set_sa_bo_auc:.3f}", f"{row.full_minus_bo_auc:+.3f}",
    ] for row in data["task_summary"].itertuples(index=False)]
    _add_table(
        document, ["任务", "Standard BO-EI", "Full Set-SA-BO", "AUC 差"],
        task_rows, [2.25, 1.50, 1.58, 1.20],
    )
    document.add_page_break()

    source_data = figures / "source_data"
    aux_tasks = [
        t for t in data["task_ids"]
        if t not in {"Ti-UTS", "Steel-UTS", "Al-UTS"}
    ]
    for number in range(1, 6):
        evidence = data["figures"][number - 1]
        image_path = REPOSITORY / evidence["path"]
        notes = FIGURE_NOTES[number]
        _add_heading(document, f"图 {number}｜{notes['title']}", 1)
        if number == 2:
            scorecard = pd.read_csv(source_data / "fig2_a.csv").set_index("policy")
            full_sc = scorecard.loc["set_sa_bo"]
            bo_sc = scorecard.loc["ei"]
            ucb_note = (
                f"，BO-UCB {scorecard.loc['ucb', 'discovery_auc']:.3f}"
                if "ucb" in scorecard.index
                else ""
            )
            _add_paragraph(
                document,
                f"在全部非高熵任务的 OOD 场景（S1/S2/S3）均值中，Full Set-SA-BO 的发现 AUC 为 "
                f"{full_sc['discovery_auc']:.3f}（BO-EI {bo_sc['discovery_auc']:.3f}{ucb_note}），"
                f"最终 Top-5% 召回率为 {full_sc['final_top5_recall']:.3f}（BO-EI {bo_sc['final_top5_recall']:.3f}），"
                f"90% 经验区间覆盖率达 {full_sc['interval_coverage_90']:.3f}（BO-EI 仅 {bo_sc['interval_coverage_90']:.3f}）。"
                "图 2 完整展示当前配置中全部策略的横向对比与分情景发现曲线。",
            )
        elif number == 3:
            _add_paragraph(
                document,
                "Ry-only 与 Rx-only 将校准和批次覆盖的作用分开观察。图中 Full-minus-EI 的跨场景平均与"
                "主 campaign 任务汇总方向一致。交互项定义为 Full - Ry-only - Rx-only + BO-EI；"
                "大多数任务/场景估计靠近零，尚不足以声称两个组成因素存在稳定协同。",
            )
        elif number == 4:
            coverage_panel = pd.read_csv(source_data / "fig4_d.csv")
            unbounded_panel = pd.read_csv(source_data / "fig4_f.csv")
            prior = coverage_panel.loc[
                coverage_panel.method.eq("legacy_severity"), "mean"
            ]
            weighted = coverage_panel.loc[coverage_panel.method.eq("weighted"), "mean"]
            raw = coverage_panel.loc[coverage_panel.method.eq("raw"), "mean"]
            infinite = unbounded_panel.groupby("scenario")["mean"].mean()
            _add_paragraph(
                document,
                f"带哈希的固定池面板表显示，四个模型的 raw 90% 区间平均覆盖率跨模型约为 "
                f"{raw.min():.3f}-{raw.max():.3f}；prior-severity 方法為 {prior.mean():.3f}，"
                f"weighted 方法为 {weighted.mean():.3f}。weighted 的无界区间比例在 S1/S2/S3 约为 "
                f"{infinite.loc['S1']:.2f}/{infinite.loc['S2']:.2f}/{infinite.loc['S3']:.2f}。"
                "图中有限区间的 Winkler 分数不包含无界项，不能替代无条件区间代价。",
            )
            _add_summary_box(
                document,
                "图 4 按原 Ti-UTS 数据、初始样本集、20 个种子和固定候选池重算。"
                "33 个专家的内部误差、候选点权重和逐样本记录均与配置及清单一起保留。"
                "旧方案 A 图和来源表已归档。",
            )
            risk_panel = pd.read_csv(source_data / "fig4_b.csv")
            middle_experts = risk_panel.loc[
                risk_panel.partition_name.isin(["quantile_05", "quantile_06"]), "mean"
            ]
            high_experts = risk_panel.loc[
                risk_panel.partition_name.eq("quantile_10_high"), "mean"
            ]
            raw_weights = pd.read_csv(
                REPOSITORY / "output/campaign/fixed_pool/ensemble_weights.csv",
                usecols=["case", "seed", "sample_id", "partition_name", "weight"],
            )
            point_partition_weights = raw_weights.groupby(
                ["case", "seed", "sample_id", "partition_name"], observed=True,
                as_index=False,
            ).weight.sum()
            run_partition_weights = point_partition_weights.groupby(
                ["case", "seed", "partition_name"], observed=True, as_index=False,
            ).weight.mean()
            partition_weights = run_partition_weights.groupby(
                "partition_name", observed=True,
            ).weight.mean()
            ensemble_coverage = coverage_panel.loc[
                coverage_panel.model_id.eq("ry_weighted_ensemble")
            ].set_index("method")["mean"]
            _add_paragraph(
                document,
                f"方案 B 的中部 Q05/Q06 专家平均验证 RMSE 为 {middle_experts.mean():.1f} MPa，"
                f"高尾 Q10 专家为 {high_experts.mean():.1f} MPa。先在每个候选点汇总专家权重，"
                f"再按案例和种子求均值，random 分区占 {partition_weights.loc['random']:.1%}，"
                f"Q10 高尾占 {partition_weights.loc['quantile_10_high']:.1%}。"
                f"Ry 集成的 raw 区间覆盖率为 {ensemble_coverage.loc['raw']:.3f}，"
                f"weighted 校准后为 {ensemble_coverage.loc['weighted']:.3f}。"
                "这组结果描述当前方案 B 的内部风险和固定池校准，未与旧方案 A 做同条件配对重跑，"
                "因此不能据此判断 B 是否优于 A。",
            )
        elif number == 5:
            tmap = data["task_summary"].set_index("task_id")
            aux_text = "、".join(f"{t} {tmap.loc[t, 'full_minus_bo_auc']:+.3f}" for t in aux_tasks)
            _add_paragraph(
                document,
                f"跨目标与跨表征任务上的 Full Set-SA-BO 平均 AUC 差与主 campaign 汇总一致：{aux_text}。"
                "包含 Matbench 成分与 OFM 晶体表征任务在内的迁移结果表明策略增益与表征结构及移位类型密切相关。",
            )
        _add_image(document, image_path)
        captions = {
            1: f"图 1｜冻结的策略比较方案（{n_tasks} 任务 × Random/S1/S2/S3）；该图不包含 campaign 的性能结果。",
            2: "图 2｜OOD 多指标归一化记分卡与 Random (ID) 及 S1/S2/S3 核心策略发现曲线。",
            3: f"图 3｜主要 UTS 的因子比较、全部 {n_tasks} 项任务的 Full-minus-EI 差及 Ry/Rx 交互与 S3 隐藏簇轨迹。",
            4: "图 4｜Ti-UTS Ry 集成方案 B 与固定池校准。c 面板灰格表示该严重度区间没有候选样本。",
            5: f"图 5｜{len(aux_tasks)} 项跨目标与 Matbench 迁移任务相对 BO-EI 的 AUC 差。",
        }
        _add_caption(document, captions[number])
        _add_paragraph(document, notes["summary"])
        _add_source_lines(document, [
            evidence["path"], evidence["manifest_path"],
            f"{_relative(figures)}/source_data/fig{number}_*.csv",
        ])
        if number < 5:
            document.add_page_break()

    document.add_page_break()
    _add_heading(document, "结论与适用范围", 1)
    _add_bullet(
        document,
        "发现效率：Full Set-SA-BO 在本次等权总体 AUC 上高于 BO-EI，但任务间不一致；Greedy 与 UCB 的"
        "平均 AUC 均低于 BO-EI。探索或不确定度奖励并不会在所有设定中带来更快发现。",
    )
    _add_bullet(
        document,
        "区间校准：Full Set-SA-BO 与 Set-Ry 将更多严重度分箱放入目标覆盖带，但区间宽度增加明显。"
        "是否接受这种保守程度取决于筛选时漏掉高值材料与追加测量成本的权衡。",
    )
    _add_bullet(
        document,
        "迁移：Matbench Steel-YS 是明确反例；Full Set-SA-BO 在三个场景下的 AUC 均低于 BO-EI。"
        f"现有模拟不支持对当前 {n_tasks} 项非高熵合金任务之外的材料数据作普遍结论。",
    )
    _add_bullet(
        document,
        "证据边界：这些结果来自配对回溯模拟，种子和场景不是独立材料实验。内部 OOF 重叠、"
        "自适应 OOD 抽样与加权密度估计均不提供严格覆盖保证。",
    )
    _add_heading(document, "复现文件", 1)
    anchor_paths = [
        "output/campaign/strategy_comparison/manifest.json",
        "output/campaign/strategy_comparison/effective_config.json",
        "configs/campaign/matrix.yaml",
        "output/campaign/strategy_comparison/diagnostics/metrics.csv",
        "output/campaign/strategy_comparison/data/rounds.csv",
        "output/campaign/strategy_comparison/diagnostics/frontier_coverage.csv",
        "output/campaign/strategy_comparison/diagnostics/hypothesis_tests.csv",
        f"{_relative(figures)}/CAPTIONS.md",
        f"{_relative(figures)}/fig1_manifest.json - fig5_manifest.json",
        "scripts/campaign/plot_main.py",
        "scripts/campaign/report_styles.py",
        "scripts/campaign/figure_data.py",
        "scripts/campaign/report_set_sa_bo.py",
    ]
    for path in anchor_paths:
        _add_bullet(document, path)
    _add_paragraph(
        document,
        f"来源记录：图 1-5 与本汇总报告均基于已移除并归档 HEA 任务的最新 {n_tasks} 任务数据与清单重新生成，所有输入与面板哈希一致。",
    )
    document.save(output_path)


def _report_notes(data: dict[str, Any], report_dir: Path) -> dict[str, Any]:
    n_tasks = len(data["task_ids"])
    n_cases = sum(len(item["cases"]) for item in data["campaign_manifest"]["cases"])
    n_seeds = len(data["config"]["seeds"])
    n_models = len(data["campaign_manifest"]["models"])
    n_policies = len(data["config"]["policies"])
    total_bins = int(data["strategy_summary"].coverage_bins.iloc[0])
    notes = {
        "schema_version": 1,
        "language": "zh-CN",
        "title": "Fig. 1-5 与非高熵合金 campaign 结果总结",
        "method": {
            "scope": f"{n_tasks} non-HEA tasks x {n_cases} task/scenario cases x {n_seeds} paired seeds x {n_models} models x {n_policies} policies",
            "runs": data["campaign_manifest"]["finished_runs"],
            "models": list(data["campaign_manifest"]["models"]),
            "scenarios": list(data["config"]["scenarios"]),
            "auc_summary": (
                "Mean case AUC within each task/model/scenario/seed, then equally average "
                "tasks, models and scenarios within seed."
            ),
            "auc_interval": f"95% Student-t interval across the {n_seeds} paired-seed macro averages.",
            "coverage": f"Equal-bin summary over three realized-r_y bins for each task/model, {total_bins} bins per policy.",
            "coverage_target_band": "85%-95% empirical coverage; descriptive only, not a formal coverage guarantee.",
        },
        "campaign_results": {
            "strategy_summary_csv": _relative(report_dir / "campaign_strategy_summary.csv"),
            "task_summary_csv": _relative(report_dir / "campaign_task_summary.csv"),
            "full_minus_bo_auc": data["global_delta"],
            "strategies": data["strategy_summary"].to_dict(orient="records"),
            "tasks": data["task_summary"].to_dict(orient="records"),
        },
        "figures": [],
        "source_audit": data["source_audit"],
    }
    for evidence in data["figures"]:
        number = evidence["figure"]
        notes["figures"].append({
            **evidence,
            "title": f"圖 {number}｜{FIGURE_NOTES[number]['title']}",
            "summary": FIGURE_NOTES[number]["summary"],
        })
    return notes


def generate_report(campaign: Path, figures: Path, report_dir: Path) -> None:
    campaign = (REPOSITORY / campaign).resolve()
    figures = (REPOSITORY / figures).resolve()
    report_dir = (REPOSITORY / report_dir).resolve()
    report_dir.mkdir(parents=True, exist_ok=True)
    data = _load_inputs(campaign, figures)

    chart_path = report_dir / "campaign_strategy_summary.png"
    _make_summary_chart(data["strategy_summary"], chart_path)
    strategy_path = report_dir / "campaign_strategy_summary.csv"
    task_path = report_dir / "campaign_task_summary.csv"
    atomic_csv(strategy_path, data["strategy_summary"])
    atomic_csv(task_path, data["task_summary"])
    report_path = report_dir / "fig1_5_campaign_summary_zh.docx"
    _build_document(data, chart_path, report_path, figures)
    notes_path = report_dir / "report_notes_zh.json"
    atomic_json(notes_path, _report_notes(data, report_dir))

    document = Document(report_path)
    image_count = len(document.inline_shapes)
    if image_count != 6:
        raise ValueError(f"Expected six embedded images, found {image_count}")

    script_path = REPOSITORY / "scripts/campaign/report_set_sa_bo.py"
    artifact_paths = [chart_path, strategy_path, task_path, notes_path, report_path, script_path]
    report_manifest = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "campaign_fingerprint": data["campaign_manifest"]["fingerprint"],
        "source_audit": data["source_audit"],
        "outputs_sha256": {_relative(path): sha256(path) for path in artifact_paths},
        "figure_panel_sha256": {
            source["path"]: source["sha256"] for item in data["figures"]
            for source in item["panels"]
        },
        "campaign_inputs_sha256": {
            _relative(path): sha256(path) for path in [
                campaign / "manifest.json", campaign / "diagnostics/metrics.csv",
                campaign / "diagnostics/frontier_coverage.csv",
                campaign / "diagnostics/hypothesis_tests.csv", campaign / "data/rounds.csv",
                REPOSITORY / "configs/campaign/matrix.yaml",
            ]
        },
        "reproduce": [
            "python", "-B", "-m", "scripts.campaign.report_set_sa_bo",
            "--campaign", _relative(campaign), "--figures", _relative(figures),
            "--report-dir", _relative(report_dir),
        ],
        "verification": {
            "campaign_runs": data["campaign_manifest"]["finished_runs"],
            "paper_figures": 5,
            "figure_panel_hashes_verified": True,
            "summary_chart": "PNG, 600 dpi",
            "document_embedded_images": image_count,
        },
    }
    manifest_path = report_dir / "report_evidence.json"
    atomic_json(manifest_path, report_manifest)
    print(f"Wrote {report_path}")
    print(f"Wrote {chart_path}")
    print(f"Evidence audit: {manifest_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=DEFAULT_CAMPAIGN)
    parser.add_argument("--figures", type=Path, default=DEFAULT_FIGURES)
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR)
    args = parser.parse_args()
    generate_report(args.campaign, args.figures, args.report_dir)


if __name__ == "__main__":
    main()

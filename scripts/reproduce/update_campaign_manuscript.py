"""Update a retained Word manuscript from verified campaign comparisons and render its pages."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
import warnings
import zipfile
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches
from lxml import etree

from campaign.naming import method_label
from scripts._shared.io import atomic_json, sha256

METHOD_TEXT = (
    "At each round, the surrogate is fitted on all currently measured samples. Internal rehearsals "
    "hold out the top 10, 20 and 30% by property, each of five labelled-data k-means clusters, and "
    "each of five random folds. The model, preprocessing and severity reference are refitted on "
    "each internal training partition. Degenerate partitions are skipped with the original split "
    "identity recorded. Repeated held-out sample IDs are reduced to one record by averaging their "
    "predictions, raw spreads and severity coordinates. Unique IDs are divided into disjoint "
    "fitting and calibration halves. The one-sided correction fits a nonnegative, nondecreasing "
    "isotonic function b(r+) to max(0, y - mu), where r+ = max(0, mu - median(y_L))/d_y. The "
    "bidirectional correction instead fits a nondecreasing signed isotonic function to "
    "(r_signed, y - mu), with r_signed = (mu - median(y_L))/d_y; negative corrections lower "
    "overpredictions and positive corrections raise underpredictions. Predictions are corrected "
    "as mu_c = mu + b(r). Within the fitting half, three folds refit the bias curve and produce "
    "out-of-fold corrected residuals. Bounded Huber nonlinear least squares fits "
    "log(max(|y - mu_c,OOF|, epsilon)/sigma_bar) = a_scale + log(1 + lambda |r|), with "
    "0 <= lambda <= 10 and weak lambda shrinkage 10^-4. Here |r| is r+ for the one-sided "
    "method and |r_signed| for the bidirectional method; sigma_bar is the raw spread floored "
    "at 10^-6 d_y. One slope is fitted per campaign round and shared by all its candidates; "
    "the bias curve, severity value and resulting correction differ by candidate. The fitted "
    "intercept is a nuisance parameter for learning the slope; the final tail factors absorb "
    "overall scale. On the separate calibration half, s = sigma_bar(1 + lambda |r|); "
    "q_lo and q_hi are the finite-sample 95% order statistics of the nonnegative scaled lower "
    "and upper errors. If that order statistic is unavailable, the empirical maximum is used "
    "and recorded. Candidates receive [mu_c - q_lo s, mu_c + q_hi s] and are ranked by EI "
    "using mu_c and q_hi s/1.64485. The grid baseline retains the historical bias and tail "
    "calibration but chooses lambda from {0, 0.1, 0.25, 0.5, 1, 2, 5} by three-fold Winkler "
    "cross-validation. Neither overlapping internal training nor adaptive OOD selection provides "
    "a formal conformal coverage guarantee."
)


def field_snapshot(path: Path) -> dict[str, Any]:
    """Compare all Word field instructions and retained media, including citation fields."""
    fields: list[str] = []
    media: dict[str, str] = {}
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            if name.startswith("word/") and name.endswith(".xml"):
                root = etree.fromstring(archive.read(name))
                fields.extend(root.xpath("//w:instrText/text() | //w:fldSimple/@w:instr", namespaces=ns))
            if name.startswith("word/media/"):
                media[name] = hashlib.sha256(archive.read(name)).hexdigest()
    return {"field_instructions": fields, "field_count": len(fields), "media_sha256": media}


def replace_paragraph(paragraph: Any, text: str, *, retain_bold_prefix: bool = False) -> None:
    """Keep paragraph and run formatting while replacing only field-free text."""
    if paragraph._p.xpath(".//w:fldChar | .//w:instrText | .//w:fldSimple | .//w:drawing | .//w:hyperlink"):
        raise ValueError("Refusing to flatten a paragraph with fields, drawings or hyperlinks")
    runs = list(paragraph.runs)
    if not runs:
        paragraph.add_run(text)
        return
    start = 0
    if retain_bold_prefix:
        while start < len(runs) and runs[start].bold:
            start += 1
    if start >= len(runs):
        raise ValueError("No plain-text run available after the preserved bold prefix")
    runs[start].text = text
    for run in runs[start + 1:]:
        run.text = ""


def _insert_paragraph(after: Any, text: str, template: Any, style: str | None = None) -> Any:
    from docx.text.paragraph import Paragraph

    element = OxmlElement("w:p")
    if template._p.pPr is not None:
        element.append(deepcopy(template._p.pPr))
    after.addnext(element)
    paragraph = Paragraph(element, template._parent)
    if style is not None:
        paragraph.style = style
    run = paragraph.add_run(text)
    if style is None and template.runs and template.runs[0]._r.rPr is not None:
        run._r.insert(0, deepcopy(template.runs[0]._r.rPr))
    return paragraph


def _table_after(
    document: Any, after: Any, headings: list[str], rows: list[list[str]], *,
    keep_together: bool = False,
) -> Any:
    table = document.add_table(rows=1, cols=len(headings))
    if document.tables and document.tables[0].style is not None:
        table.style = document.tables[0].style
    for cell, heading in zip(table.rows[0].cells, headings, strict=True):
        run = cell.paragraphs[0].add_run(heading)
        run.bold = True
    for values in rows:
        cells = table.add_row().cells
        for cell, value in zip(cells, values, strict=True):
            cell.paragraphs[0].add_run(value)
    table.autofit = True
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(repeat)
    for index, row in enumerate(table.rows):
        no_split = OxmlElement("w:cantSplit")
        row._tr.get_or_add_trPr().append(no_split)
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = (
                    index == 0 or (keep_together and index < len(table.rows) - 1))
    after.addnext(table._tbl)
    return table


def render_word(path: Path, directory: Path) -> dict[str, Any]:
    """Render a copy with native Word on Windows, preserving the editable original."""
    if os.name != "nt":
        raise RuntimeError("This retained manuscript uses the installed Windows Word renderer")
    import fitz
    import pywintypes
    import win32com.client

    directory.mkdir(parents=True, exist_ok=True)
    pdf = directory / "manuscript_layout.pdf"
    word = document = None
    fields = 0
    try:
        word = win32com.client.DispatchEx("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        document = word.Documents.Open(str(path.resolve()), ReadOnly=True, AddToRecentFiles=False)
        document.Repaginate()
        fields = document.Fields.Count
        document.ExportAsFixedFormat(str(pdf.resolve()), 17)
    finally:
        if document is not None:
            try:
                document.Close(SaveChanges=False)
            except pywintypes.com_error as error:
                warnings.warn(f"Word document cleanup failed after rendering: {error}", stacklevel=2)
        if word is not None:
            try:
                word.Quit()
            except pywintypes.com_error as error:
                warnings.warn(f"Word application cleanup failed after rendering: {error}", stacklevel=2)
    page_paths, empty = [], []
    with fitz.open(pdf) as rendered:
        for number, page in enumerate(rendered, 1):
            output = directory / f"page-{number}.png"
            page.get_pixmap(dpi=150).save(output)
            page_paths.append(str(output))
            if not page.get_text().strip() and not page.get_images():
                empty.append(number)
    if empty:
        raise ValueError(f"Rendered manuscript has unexpected empty pages: {empty}")
    return {"renderer": "native_Word_COM", "word_fields": fields,
            "pages": page_paths, "page_count": len(page_paths), "visual_review": "pending"}


def update_manuscript(
    campaign: Path, manuscript: Path, input_manifest: Path, *, render: bool = True,
) -> dict[str, Any]:
    expected_input = json.loads(input_manifest.read_text(encoding="utf-8"))
    if manuscript.resolve() != Path(expected_input["path"]).resolve():
        raise ValueError("Manuscript identity differs from its recorded source")
    comparison = campaign / "reported/calibration_comparison"
    comparison_manifest = comparison / "manifest.json"
    manifest_path = campaign / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence = json.loads(comparison_manifest.read_text(encoding="utf-8"))
    if (manifest.get("status") != "complete" or evidence.get("status") != "complete"
            or evidence["campaign_fingerprint"] != manifest["fingerprint"]):
        raise ValueError("Manuscript requires completed, matching campaign comparison evidence")
    consumed = [
        "discovery_summary.csv", "selected_prediction_summary.csv",
        "paired_discovery_summary.csv", "calibration_comparison.png",
    ]
    for filename in consumed:
        if sha256(comparison / filename) != evidence.get("artifacts_sha256", {}).get(filename):
            raise ValueError(f"Manuscript comparison source changed: {filename}")
    output = comparison / "manuscript_update"
    output.mkdir(parents=True, exist_ok=True)
    update_manifest = output / "manifest.json"
    if update_manifest.is_file():
        previous = json.loads(update_manifest.read_text(encoding="utf-8"))
        if (previous.get("campaign_fingerprint") == manifest["fingerprint"]
                and previous.get("output_sha256") == sha256(manuscript)):
            if render and previous.get("status") in {"updated", "updated_render_failed"}:
                previous["layout"] = render_word(manuscript, output / "rendered")
                previous["status"] = "rendered_pending_visual_review"
                atomic_json(update_manifest, previous)
            return previous
        raise ValueError("A different manuscript update already exists; preserve it for inspection")
    if sha256(manuscript) != expected_input["sha256"]:
        raise ValueError("Manuscript changed since continuation began; refusing to overwrite later edits")
    before = field_snapshot(manuscript)
    backup_dir = output / "backup"
    backup_dir.mkdir(exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    backup = backup_dir / f"{manuscript.stem}_{stamp}.docx"
    shutil.copy2(manuscript, backup)
    document = Document(manuscript)
    paragraphs = list(document.paragraphs)

    def find(prefix: str) -> Any:
        matches = [paragraph for paragraph in paragraphs if paragraph.text.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"Expected one retained manuscript paragraph starting with {prefix!r}")
        return matches[0]

    normal = find("Each round: 13 rehearsals")
    scope = find("How to read this draft.")
    _insert_paragraph(scope._p,
        "Evidence scope of this update. Historical Phase A and ingredient-ablation counts, "
        "tables and figures retain their original data and definitions. The expanded "
        "fifteen-task, eleven-strategy comparison is identified separately in Section 2.5. "
        "Current calibration Methods distinguish the preserved grid baseline from continuous "
        "one-sided and signed bidirectional fits. Added Matbench replays are retrospective "
        "benchmark extensions and do not establish untouched prospective confirmation.", normal)
    method_text = METHOD_TEXT
    recoveries = manifest.get("execution_recovery_sources", [])
    if recoveries:
        count = sum(item["recovered_fits"] for item in recoveries)
        budgets = sorted({item["identity"]["retry_max_nfev"] for item in recoveries})
        budget_text = " or ".join(f"{value:,}" for value in budgets)
        method_text += (
            f" In {count} scale fits, the initial solver call exhausted its default evaluation "
            f"budget and was retried from the same initial point with a limit of {budget_text} "
            "evaluations. "
            "The objective, data, bounds, Huber loss, random seeds and convergence tolerances "
            "were unchanged. Successful original fits and committed runs were retained. "
            "Separate recovery fingerprints, adapter snapshots and individual fit events "
            "are preserved with the original execution provenance.")
    replace_paragraph(normal, method_text)
    find("Severity correction (Set Ry, as run)").runs[0].text = "Severity correction: grid and continuous Set Ry"
    box = find("Box 3 | Set Ry in one round.")
    replace_paragraph(box,
        " (1) Fit on all measured samples and predict the pool. (2) Rehearse frontier, cluster "
        "and random holdouts. (3) Average repeated sample IDs and divide fitting and calibration "
        "IDs. (4) On fitting IDs, learn one-sided positive or bidirectional signed isotonic bias; "
        "refit the bias inside three folds to obtain out-of-fold corrected residuals. "
        "(5) Fit the continuous severity slope by bounded log-scale Huber regression, or retain "
        "seven-point Winkler CV for the grid baseline. (6) Estimate lower and upper tail factors "
        "on separate calibration IDs; correct every candidate and rank by EI. (7) Measure the "
        "whole chosen batch, return its true labels to the training set, and refit next round.",
        retain_bold_prefix=True)
    historical = find("The severity correction (Set Ry) corrects")
    text = historical.text.replace("The severity correction (Set Ry)",
                                    "The historical grid severity correction (now set_ry_grid)", 1)
    text += (" The expanded replay comparison below retains this grid result unchanged and "
             "compares it with continuously fitted directional and signed bidirectional calibration.")
    replace_paragraph(historical, text)
    severity = find("Target severity of a candidate:")
    severity.add_run(
        " In the expanded comparison, the bidirectional coordinate is r_signed = "
        "(mu - median(y_L))/d_y. Its sign is retained by the mean-correction fit. Only its "
        "magnitude enters the nonnegative uncertainty scale. The saved coverage tables use "
        "two-sided realized r_y, pooled within task and model across all eleven strategies. "
        "Historical one-sided severity tables retain their original definition.")
    methods = find("Comparison rules")
    _insert_paragraph(methods._p,
        "The expanded matrix contains Random, Greedy, standard EI, UCB, global recalibration, "
        "set_ry_grid, continuous one-sided set_ry, continuous bidirectional set_ry_bidir, "
        "adaptive Set Rx, fixed Set Rx, and Full Set-SA-BO. Both Set Ry strategies rank the "
        "whole pool with zero spatial weight. Full Set-SA-BO uses the continuous one-sided "
        "correction and the existing adaptive spatial coverage term. The seven unaffected "
        "baselines and historical grid calibration are preserved; only set_ry, set_ry_bidir "
        "and Full Set-SA-BO were rerun.", normal)
    statistical = find("Discovery score: area under the curve")
    _insert_paragraph(statistical._p,
        "For the expanded grid-versus-continuous comparisons, hidden cases are first averaged "
        "within each task, model, scenario and seed. The two contrasts are continuous one-sided "
        "Set Ry minus grid Set Ry, and bidirectional Set Ry minus continuous one-sided Set Ry. "
        "Paired Wilcoxon tests use the 20 seeds. Benjamini-Hochberg adjustment covers every "
        "task, model and scenario cell separately for each contrast and endpoint. Mean-gain "
        "intervals use 10,000 paired-seed bootstrap resamples with seed 20261205. OOD summaries "
        "weight task and scenario cells equally; the random control remains separate. "
        "Prediction MAE reduction is 100(1 - MAE_corrected/MAE_raw) on the same selected "
        "samples within a strategy. Negative values mean correction worsened error. "
        "Different strategies select different samples, so their prediction-score difference "
        "also reflects selection.", normal)
    discovery = pd.read_csv(comparison / "discovery_summary.csv")
    scores = pd.read_csv(comparison / "selected_prediction_summary.csv")
    paired = pd.read_csv(comparison / "paired_discovery_summary.csv")
    count_tasks = len(manifest["cases"])
    count_cases = sum(len(item["cases"]) for item in manifest["cases"])
    count_seeds = len(manifest.get("seeds", [])) or int(paired.n_paired_seeds.max())
    count_models = len(manifest.get("models", [])) or discovery.model_id.nunique()
    count_policies = len(manifest.get("method_names", {})) or len(evidence["policies"])
    total = manifest["finished_runs"]
    section = find("Everything above is development:")
    section.add_run(
        " The expanded retrospective replay below has now examined the added Matbench datasets; "
        "it is a benchmark extension and does not constitute untouched prospective confirmation.")
    anchor = _insert_paragraph(section._p,
        "Expanded replay benchmark: continuous and bidirectional calibration", normal,
        style="Heading 3")
    anchor = _insert_paragraph(anchor._p,
        f"The expanded experiment contains {count_tasks} tasks, {count_cases} task/scenario cases, "
        f"{count_seeds} shared initial seeds, {count_models} surrogate models and "
        f"{count_policies} selection strategies, for "
        f"{total:,} complete campaigns. The original grid strategy is retained as set_ry_grid "
        "in the same bundle. Initial sample IDs, model specifications, seeds, measurement budgets "
        "and the seven unaffected baselines are preserved. The random scenario samples starting "
        "data from non-top materials; S1 excludes values at or above the 80th percentile, S2 "
        "also withholds a top-containing input cluster, and S3 combines both restrictions. "
        "Each starting set samples 30% of its eligible records. All newly measured labels "
        "return to the training set after the whole batch is selected, and the model and "
        "calibrators are refitted at the next round.", normal)
    result_rows, statements = [], []
    abstract_results = []
    for model in sorted(discovery.model_id.unique()):
        auc = discovery.loc[discovery.model_id.eq(model)].set_index("policy")
        abstract_results.append(
            f"For {model}, mean OOD discovery AUC was {auc.loc['set_ry_grid', 'mean']:.3f} "
            f"with grid calibration, {auc.loc['set_ry', 'mean']:.3f} with continuous "
            f"one-sided calibration and {auc.loc['set_ry_bidir', 'mean']:.3f} with "
            "signed bidirectional calibration.")
        for policy in ("set_ry_grid", "set_ry", "set_ry_bidir"):
            score = scores.loc[scores.model_id.eq(model) & scores.policy.eq(policy)].set_index("metric")
            result_rows.append([
                model, method_label(policy), f"{auc.loc[policy, 'mean']:.4f}",
                f"{score.loc['mae_reduction_percent', 'mean']:.2f}",
                f"{100 * score.loc['coverage_90', 'mean']:.1f}",
                f"{score.loc['mean_normalized_width', 'mean']:.3f}",
            ])
        contrast = paired.loc[paired.model_id.eq(model) & paired.scenario.ne("random")]
        for target, baseline in (("set_ry", "set_ry_grid"), ("set_ry_bidir", "set_ry")):
            part = contrast.loc[contrast.strategy.eq(target) & contrast.baseline.eq(baseline)]
            wins = int((part.mean_gain.gt(0) & part.q_value.lt(0.05)).sum())
            losses = int((part.mean_gain.lt(0) & part.q_value.lt(0.05)).sum())
            statements.append(
                f"For {model}, {method_label(target)} minus {method_label(baseline)} had a "
                f"mean OOD discovery-AUC difference of {part.mean_gain.mean():+.4f}, with "
                f"{wins} adjusted wins and {losses} adjusted losses across {len(part)} "
                "task/scenario cells.")
    abstract = find("Bayesian optimization (BO) chooses each next material")
    abstract.add_run(
        f" In a separate expanded retrospective benchmark of {total:,} campaigns across "
        f"{count_tasks} tasks, we retain grid calibration and compare continuously fitted "
        "one-sided and signed bidirectional corrections. Their discovery and prediction "
        "effects are reported using shared starting sets, without a prespecified direction "
        "of improvement. " + " ".join(abstract_results))
    discussion = find("Whether correction speeds discovery depends on the surrogate.")
    discussion.add_run(
        " The expanded comparison separately tests continuous scale fitting and signed "
        "bias correction against the preserved grid result. " + " ".join(statements)
        + " These retrospective differences describe the configured tasks and do not "
        "establish a prospective coverage guarantee or a universal benefit of calibration.")
    anchor = _insert_paragraph(anchor._p, " ".join(statements), normal)
    anchor = _insert_paragraph(anchor._p,
        "The table reports OOD averages over task/scenario cells after hidden-case averaging. "
        "MAE reduction compares corrected and raw predictions on the same samples selected by "
        "each strategy, and does not isolate a fixed-pool effect of the correction. Coverage "
        "and width are reported together because a wide interval can achieve high coverage "
        "without a useful point prediction. The learned isotonic bias changes the mean; "
        "the continuously fitted slope changes how interval width grows with severity.", normal)
    table = _table_after(document, anchor._p,
        ["Model", "Strategy", "OOD AUC", "MAE reduction (%)", "Coverage (%)", "Width / d_y"],
        result_rows, keep_together=True)
    anchor = _insert_paragraph(table._tbl,
        "Expanded calibration results. Discovery AUC and prediction scores are read from "
        f"the verified calibration-comparison source tables; all {count_seeds} paired seeds are "
        "retained. Width is normalized by the labelled target-distance scale.", normal)
    picture = _insert_paragraph(anchor._p, "", normal)
    picture.add_run().add_picture(str(comparison / "calibration_comparison.png"), width=Inches(6.3))
    anchor = _insert_paragraph(picture._p,
        "Expanded calibration comparison. Left, OOD discovery curves for the preserved grid, "
        "continuous one-sided and signed bidirectional strategies. Centre, within-strategy "
        "MAE reduction. Right, empirical interval coverage on the selected samples. Shading "
        "and error bars show 95% intervals over seed averages. These figures use the current "
        "expanded experiment; historical Phase A and ablation figures retain their original "
        "data and scope.", normal)
    data_rows = []
    for item in manifest["cases"]:
        settings = item.get("campaign", {})
        data_rows.append([item["task_id"], str(settings.get("unique_rows", "")),
                          str(settings.get("feature_count", "")), str(len(item["cases"]))])
    data_para = find("Ti (233 alloys; UTS and elongation)")
    current_data = _insert_paragraph(data_para._p,
        "Expanded task matrix. The table gives deduplicated sample counts, numeric feature "
        "counts and eligible task/scenario cases for the current experiment. Matbench "
        "representation and sample boundaries follow the saved task configurations and input "
        "hashes. A task with unavailable target values or an infeasible starting set is not "
        "silently substituted.", normal)
    _table_after(document, current_data._p, ["Task", "Samples", "Features", "Cases"], data_rows)
    scenario = find("All alloys are clustered once by k-means")
    scenario.add_run(
        f" The expanded matrix uses {count_cases} cases across {count_tasks} tasks and eleven "
        f"rules, giving {total:,} campaigns; it includes a non-top random initial-sampling control. "
        "Its acquisition cap is the smaller of 15 batches of five and floor(0.5 |U0|), so "
        "small tasks can end before 75 acquisitions. The final partial batch is retained.")
    overview = find("Where we are. Four bodies of work are done.")
    overview.add_run(
        f" A further expanded comparison now contains {total:,} complete campaigns over "
        f"{count_tasks} tasks with eleven strategies, including the retained grid calibration "
        "and continuously fitted one-sided and signed bidirectional Set Ry. Its results "
        "are reported separately below to retain the scientific scope of Phase A and the "
        "ingredient ablations.")
    availability = find("[Repository for the campaign code,")
    replace_paragraph(availability,
        "The current experiment retains the effective matrix, task configurations, initial "
        "sample IDs and hashes, source-data CSV tables, 600 dpi PNG figures and per-run "
        "source mapping. The result-bundle identity and original execution fingerprints are "
        "recorded separately. The preserved raw source bundles retain resumable SQLite "
        "checkpoints and original source archives; the merged comparison bundle links to "
        "those sources rather than claiming a new raw execution. Public repository and "
        "archival identifiers remain to be supplied before submission.")
    temporary = manuscript.with_name(manuscript.stem + ".campaign-update.tmp.docx")
    document.save(temporary)
    after = field_snapshot(temporary)
    if before["field_instructions"] != after["field_instructions"]:
        raise ValueError("Manuscript field instructions changed during the scoped update")
    if any(after["media_sha256"].get(name) != digest
           for name, digest in before["media_sha256"].items()):
        raise ValueError("A retained manuscript image changed")
    if sha256(manuscript) != expected_input["sha256"]:
        raise ValueError("Manuscript changed while staging its update")
    os.replace(temporary, manuscript)
    result = {
        "schema_version": 1, "status": "updated", "campaign_fingerprint": manifest["fingerprint"],
        "input_sha256": expected_input["sha256"], "output_sha256": sha256(manuscript),
        "manuscript": str(manuscript.resolve()), "backup": str(backup.resolve()),
        "field_count_before": before["field_count"], "field_count_after": after["field_count"],
        "retained_images_unchanged": True,
        "historical_result_scope": "Phase A and ingredient ablations retained; current comparison added",
        "comparison_manifest_sha256": sha256(comparison_manifest),
        "execution_recovery_sources": recoveries,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(update_manifest, result)
    if render:
        try:
            result["layout"] = render_word(manuscript, output / "rendered")
        except Exception as error:
            result["status"] = "updated_render_failed"
            result["render_error"] = str(error)
            atomic_json(update_manifest, result)
            raise
        else:
            result["status"] = "rendered_pending_visual_review"
    atomic_json(update_manifest, result)
    print(f"Updated manuscript; backup: {backup}; field instructions preserved", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--manuscript", required=True, type=Path)
    parser.add_argument("--input-manifest", type=Path,
                        default=Path("output/campaign/_continuation/manuscript_input.json"))
    parser.add_argument("--no-wait-for-review", action="store_true",
                        help="Return after rendering; retain the pending visual-review status")
    args = parser.parse_args()
    result = update_manuscript(args.campaign, args.manuscript, args.input_manifest)
    if not args.no_wait_for_review:
        review_manifest = args.campaign / "reported/calibration_comparison/manuscript_update/manifest.json"
        print("Rendered pages await agent visual review before completion.", flush=True)
        while result.get("status") != "complete":
            time.sleep(30)
            result = json.loads(review_manifest.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

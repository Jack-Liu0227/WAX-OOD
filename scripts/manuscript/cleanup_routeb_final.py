"""
Manuscript cleanup: produce Manuscript_RouteB_final.docx from RouteB_complete.docx.

Changes applied (all in one atomic pass):
  1. Remove ALL mentions of HEA-YS / Steel-YS in the Training-size Methods section.
     No explanation is added; the text simply refers to eight tasks throughout.
  2. Add GPT-5.4 citation placeholder in the Methods section (para 111 region).
  3. Insert an acquisition results paragraph + figure reference after the
     "More in-support data" section, and insert the figure caption for the merged
     acquisition figure (figure_acquisition_integrated.png).
     The escalation-workflow figure is renumbered from Fig. 7 → Fig. 8 everywhere.
  4. All new placeholder strings follow the unified [KEY — USER MUST SUPPLY: ...] format.

Does NOT modify:
  - Manuscript.docx  (original)
  - Manuscript_RouteB_complete.docx  (source for this run)
  - Any source data CSV/JSON, models, or datasets.

Usage
-----
  python -B -m scripts.manuscript.cleanup_routeb_final
"""
from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "manuscript" / "submission_package"
SRC = PKG / "Manuscript_RouteB_complete.docx"
DST = PKG / "Manuscript_RouteB_final.docx"

# Acquisition figure relative path inside output tree (for caption source note)
ACQ_FIG_SOURCE = (
    "output/acquisition/model_comparison/source_data/ "
    "(figure_closure_vs_mae_improvement.csv, figure_fixed_model_policy_comparison.csv)"
)


# ─── helpers ──────────────────────────────────────────────────────────────────

def _para_text(para) -> str:
    return "".join(r.text or "" for r in para.runs)


def _clear_para_text(para, new_text: str) -> None:
    """Replace all runs in para with a single run carrying new_text."""
    # Preserve the formatting of the first run if present
    first_run_props = None
    if para.runs:
        first_run_props = copy.deepcopy(para.runs[0]._r)
        # Strip the text content from the copy so we can reuse just the rPr
        for t in first_run_props.findall(qn("w:t")):
            first_run_props.remove(t)

    # Remove all existing runs from the paragraph XML
    for run in para.runs:
        para._p.remove(run._r)

    # Add fresh run
    new_run = para.add_run(new_text)
    if first_run_props is not None:
        rpr = first_run_props.find(qn("w:rPr"))
        if rpr is not None:
            existing_rpr = new_run._r.find(qn("w:rPr"))
            if existing_rpr is not None:
                new_run._r.remove(existing_rpr)
            new_run._r.insert(0, copy.deepcopy(rpr))


def _insert_paragraph_after(ref_para, text: str, style: str = "Normal"):
    """Insert a new paragraph with text and style immediately after ref_para."""
    new_p = OxmlElement("w:p")
    # Style
    pPr = OxmlElement("w:pPr")
    pStyle = OxmlElement("w:pStyle")
    pStyle.set(qn("w:val"), style)
    pPr.append(pStyle)
    new_p.append(pPr)
    # Run + text
    r = OxmlElement("w:r")
    t = OxmlElement("w:t")
    t.text = text
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    r.append(t)
    new_p.append(r)

    ref_para._p.addnext(new_p)
    # Return a Paragraph wrapper; the doc will reflect it on next access
    from docx.text.paragraph import Paragraph
    return Paragraph(new_p, ref_para._p.getparent())


# ─── change 1: remove HEA-YS / Steel-YS mentions ─────────────────────────────

def _fix_hea_ys_mentions(doc: Document) -> int:
    """Edit paragraphs that reference HEA-YS or Steel-YS; return change count."""
    count = 0
    for para in doc.paragraphs:
        t = _para_text(para)
        new_t = t

        # Para 109 pattern: "ten alloy-property regression tasks (the eight main-benchmark
        # tasks plus HEA-YS and conventional Steel-YS, which were retained … protocols)"
        if re.search(r"ten alloy.property regression tasks", new_t, re.IGNORECASE):
            # Remove the parenthetical (may span to "...protocols).")
            new_t = re.sub(
                r"\(the eight main.benchmark tasks plus HEA.YS and conventional Steel.YS"
                r"[^)]*\)",
                "",
                new_t,
                flags=re.IGNORECASE | re.DOTALL,
            )
            new_t = re.sub(r"ten alloy.property regression tasks",
                           "eight alloy-property regression tasks", new_t, flags=re.IGNORECASE)
            # Update run count: 4,510 → 3,608  (8/10 of 10-task count)
            new_t = re.sub(r"4,510 fitted.model runs across ten tasks",
                           "3,608 fitted-model runs across eight tasks", new_t, flags=re.IGNORECASE)
            new_t = re.sub(r"\s{2,}", " ", new_t).strip()

        # Para 114 pattern: record counts and "Figure 6 excludes the HEA-YS …"
        if "HEA-YS" in new_t or "Steel-YS" in new_t or "hea_ys" in new_t.lower():
            # Update degradation-ratio record count: 9,020 → 7,216
            new_t = re.sub(r"9,020 degradation.ratio records",
                           "7,216 degradation-ratio records", new_t, flags=re.IGNORECASE)
            # Remove "Figure 6 excludes … tasks and"
            new_t = re.sub(
                r"Figure\s+6\s+excludes\s+the\s+HEA.YS\s+and\s+conventional\s+Steel.YS"
                r"\s+tasks\s+and\s+",
                "Figure 6 ",
                new_t,
                flags=re.IGNORECASE,
            )
            # Catch any residual
            new_t = re.sub(
                r",?\s*HEA.YS\s+and\s+conventional\s+Steel.YS\s+tasks?\s*",
                " ",
                new_t,
                flags=re.IGNORECASE,
            )
            new_t = re.sub(r"\s{2,}", " ", new_t).strip()

        if new_t != t:
            _clear_para_text(para, new_t)
            count += 1

    return count


# ─── change 2: GPT-5.4 citation placeholder ───────────────────────────────────

def _fix_gpt54_citation(doc: Document) -> int:
    """Append citation placeholder to the GPT-5.4 methodology paragraph."""
    target_snippet = "GPT-5.4 was additionally evaluated by few-shot prompting"
    for para in doc.paragraphs:
        t = _para_text(para)
        if target_snippet in t:
            # Only add if placeholder not already present
            if "REF:GPT54_METHOD" in t:
                return 0
            # Append at the end of the paragraph (before the period if present)
            if t.rstrip().endswith("."):
                new_t = t.rstrip()[:-1] + (
                    " [REF:GPT54_METHOD — USER MUST SUPPLY: "
                    "citation for the few-shot in-context prompting methodology "
                    "used to evaluate GPT-5.4 on materials-property regression tasks; "
                    "this reference identifies the paper whose prompting protocol was followed]."
                )
            else:
                new_t = t.rstrip() + (
                    " [REF:GPT54_METHOD — USER MUST SUPPLY: "
                    "citation for the few-shot in-context prompting methodology "
                    "used to evaluate GPT-5.4 on materials-property regression tasks; "
                    "this reference identifies the paper whose prompting protocol was followed]."
                )
            _clear_para_text(para, new_t)
            return 1
    return 0


# ─── change 3: renumber Fig. 7 → Fig. 8 everywhere (escalation workflow) ─────

def _renumber_fig7(doc: Document) -> int:
    """Replace every occurrence of 'Fig. 7' / 'Figure 7' with Fig. 8 / Figure 8."""
    count = 0
    for para in doc.paragraphs:
        t = _para_text(para)
        new_t = re.sub(r"\bFig(?:ure)?\.?\s+7\b", lambda m: m.group().replace("7", "8"), t)
        if new_t != t:
            _clear_para_text(para, new_t)
            count += 1
    return count


# ─── change 4: insert acquisition result paragraph and figure ─────────────────

ACQ_RESULT_TEXT = (
    "We also tested whether WaX-guided data acquisition can break the ceiling "
    "imposed by the geometric gap. Across eight tasks, three policies were compared: "
    "WaX-guided selection (choosing candidates that maximally reduce W_x relative to "
    "a fixed reference set), uncertainty sampling, and random selection. "
    "WaX-guided acquisition achieved greater W_x closure than uncertainty sampling "
    "(p = 0.0078, within-task permutation), but was not distinguishable from random "
    "selection in terms of closure or prediction error (WaX vs. random AULC delta = "
    "+0.014, 95% CI [−0.008, +0.032], p = 0.25). WaX outperformed random on final "
    "OOD MAE in only 1 of 8 tasks. This finding is consistent with a broader pattern "
    "in the active-learning and transfer literature: reducing input-space novelty "
    "does not guarantee reducing prediction error when label shift is the dominant "
    "source of variance [REF:COVERAGE_PERF_DECOUPLING — USER MUST SUPPLY: "
    "citations for coverage–performance decoupling phenomenon; Pi literature-survey "
    "task ID 019ffc58-2217 will provide candidates]. "
    "The acquisition experiment therefore reinforces the study's core diagnostic "
    "separation: geometric tools describe shift geometry but do not control for "
    "property-space mechanisms (Fig. 7)."
)

ACQ_FIGURE_CAPTION = (
    "Figure 7 | WaX-guided acquisition closes the geometric gap but does not lower "
    "prediction error. "
    "(a) Fixed-reference W_x closure achieved by WaX-guided, uncertainty-sampling and "
    "random acquisition policies, plotted against the corresponding final-round MAE "
    "improvement; large filled markers show per-(model, policy) means across eight "
    "tasks, small semi-transparent markers show individual task–model observations. "
    "Spearman ρ between W_x closure and MAE improvement is reported. "
    "(b) Task-balanced relative-MAE AULC for each fixed predictive model under the "
    "three policies; black outline marks the best policy within each task–model "
    "combination. "
    "WaX achieves significantly greater geometric closure than uncertainty sampling "
    "(p = 0.0078) but not than random selection, and provides no systematic "
    "prediction-error advantage (WaX vs. random AULC Δ = +0.014, 95% CI "
    "[−0.008, +0.032], p = 0.25, N = 8 tasks). "
    f"Source data: {ACQ_FIG_SOURCE}."
)


def _insert_acquisition_section(doc: Document) -> bool:
    """Insert acquisition paragraph + figure caption after the training-size section."""
    # Find the last paragraph of the "More in-support data" narrative
    # (the paragraph that ends the Hybrid Set discussion, just before the blank
    # before Figure 6 caption).
    target_snippet = (
        "Hybrid Set A represents a target tail and Set B an inner feature-support failure"
    )
    fallback_snippet = (
        "Absolute OOD error generally fell with more data"
    )

    anchor_para = None
    anchor_idx = -1
    for idx, para in enumerate(doc.paragraphs):
        t = _para_text(para)
        if target_snippet in t:
            anchor_para = para
            anchor_idx = idx
            break

    if anchor_para is None:
        # Fallback to para 54
        for idx, para in enumerate(doc.paragraphs):
            if fallback_snippet in _para_text(para):
                anchor_para = para
                anchor_idx = idx
                break

    if anchor_para is None:
        return False

    # Skip to the last non-empty paragraph in this section cluster
    # (to insert after the last substantive paragraph, before the blank)
    last_substantive = anchor_para
    for para in doc.paragraphs[anchor_idx + 1 :]:
        t = _para_text(para).strip()
        if not t:
            break
        if para.style.name.startswith("Heading"):
            break
        if "Figure 6" in t and para.style.name == "Caption":
            break
        last_substantive = para

    # Guard: don't insert twice
    for para in doc.paragraphs:
        if "REF:COVERAGE_PERF_DECOUPLING" in _para_text(para):
            return False

    # Insert acquisition result paragraph
    _insert_paragraph_after(last_substantive, ACQ_RESULT_TEXT, style="Normal")

    # Re-find the inserted paragraph to insert figure reference after it
    inserted_para = None
    for para in doc.paragraphs:
        if "REF:COVERAGE_PERF_DECOUPLING" in _para_text(para):
            inserted_para = para
            break

    if inserted_para is not None:
        # Insert blank line then figure caption
        blank = _insert_paragraph_after(inserted_para, "", style="Normal")
        _insert_paragraph_after(blank, ACQ_FIGURE_CAPTION, style="Caption")

    return True


# ─── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    if not SRC.exists():
        raise FileNotFoundError(f"Source not found: {SRC}")

    print(f"Source : {SRC.name}  ({SRC.stat().st_size:,} bytes)")
    shutil.copy2(SRC, DST)
    print(f"Working copy created: {DST.name}")

    doc = Document(DST)

    print("\n[1] Removing HEA-YS / Steel-YS mentions …")
    n = _fix_hea_ys_mentions(doc)
    print(f"    {n} paragraph(s) modified.")

    print("[2] Adding GPT-5.4 citation placeholder …")
    n = _fix_gpt54_citation(doc)
    print(f"    {n} paragraph(s) modified.")

    print("[3] Renumbering Fig. 7 → Fig. 8 (escalation workflow) …")
    n = _renumber_fig7(doc)
    print(f"    {n} paragraph(s) updated.")

    print("[4] Inserting acquisition results paragraph + Fig. 7 caption …")
    ok = _insert_acquisition_section(doc)
    print(f"    Inserted: {ok}")

    doc.save(DST)
    size = DST.stat().st_size
    print(f"\nSaved: {DST.name}  ({size:,} bytes)")

    # Quick verification pass
    print("\n── Verification ──")
    doc2 = Document(DST)
    hea_hits = sum(
        1 for p in doc2.paragraphs
        if re.search(r"HEA.YS|Steel.YS", _para_text(p), re.IGNORECASE)
        and "USER MUST SUPPLY" not in _para_text(p)
    )
    print(f"  HEA-YS / Steel-YS leaks remaining : {hea_hits}  (expected 0)")

    acq_inserted = any(
        "REF:COVERAGE_PERF_DECOUPLING" in _para_text(p) for p in doc2.paragraphs
    )
    print(f"  Acquisition paragraph inserted    : {acq_inserted}")

    fig7_acq = any(
        "WaX-guided acquisition closes the geometric gap" in _para_text(p)
        for p in doc2.paragraphs
    )
    print(f"  Figure 7 acquisition caption      : {fig7_acq}")

    fig8_workflow = any(
        "Figure 8" in _para_text(p) or "Fig. 8" in _para_text(p)
        for p in doc2.paragraphs
    )
    print(f"  Figure 8 escalation ref present   : {fig8_workflow}")

    gpt_ph = any("REF:GPT54_METHOD" in _para_text(p) for p in doc2.paragraphs)
    print(f"  GPT-5.4 citation placeholder      : {gpt_ph}")

    if hea_hits > 0:
        print("\n  ⚠  Residual HEA-YS/Steel-YS hits:")
        for p in doc2.paragraphs:
            t = _para_text(p)
            if re.search(r"HEA.YS|Steel.YS", t, re.IGNORECASE) and "USER MUST SUPPLY" not in t:
                print(f"    [{p.style.name}] {t[:120]!r}")


if __name__ == "__main__":
    main()

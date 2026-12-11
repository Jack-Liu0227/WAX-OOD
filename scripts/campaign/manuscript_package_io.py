"""Shared self-contained Figure/Table bundle packaging utilities matching plot_GPT55/Figure_2."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import pandas as pd
import yaml
from PIL import Image

try:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    _HAS_OPENPYXL = True
except ImportError:
    _HAS_OPENPYXL = False

from scripts._shared.io import atomic_csv, atomic_json, json_ready, sha256

REPOSITORY = Path(__file__).resolve().parents[2]
DISALLOWED_FIGURE_EXTENSIONS = {".pdf", ".svg", ".tif", ".tiff", ".eps"}


def portable_path(path: Path) -> str:
    """Return a repository-relative POSIX path when inside the repo, else name/string."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPOSITORY).as_posix()
    except ValueError:
        return resolved.as_posix()


def atomic_yaml(path: Path, payload: Any) -> None:
    """Atomically write YAML with UTF-8 encoding and deterministic key preservation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        yaml.safe_dump(json_ready(payload), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _col_ref(idx: int) -> str:
    letters = ""
    while idx > 0:
        idx, rem = divmod(idx - 1, 26)
        letters = chr(65 + rem) + letters
    return letters


def _write_minimal_xlsx(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    """Fallback stdlib OpenXML workbook writer when openpyxl is unavailable."""
    sheet_names = [name[:31] for name in sheets]
    temporary = path.with_name(path.name + ".tmp.xlsx")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as zf:
        overrides = "\n".join(
            f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            for i in range(1, len(sheet_names) + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"{overrides}</Types>",
        )
        zf.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
            'Target="xl/workbook.xml"/></Relationships>',
        )
        wb_sheets = "\n".join(
            f'<sheet name="{xml_escape(name)}" sheetId="{i}" r:id="rId{i}"/>'
            for i, name in enumerate(sheet_names, 1)
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{wb_sheets}</sheets></workbook>",
        )
        wb_rels = "\n".join(
            f'<Relationship Id="rId{i}" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{i}.xml"/>'
            for i in range(1, len(sheet_names) + 1)
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{wb_rels}</Relationships>",
        )
        for s_idx, (_, frame) in enumerate(sheets.items(), 1):
            all_rows = [[str(c) for c in frame.columns]]
            for row in frame.itertuples(index=False, name=None):
                all_rows.append([None if pd.isna(v) else (v.item() if hasattr(v, "item") else v) for v in row])
            xml_rows = []
            for r_idx, r_vals in enumerate(all_rows, 1):
                cells = []
                for c_idx, v in enumerate(r_vals, 1):
                    ref = f"{_col_ref(c_idx)}{r_idx}"
                    if v is None:
                        continue
                    if isinstance(v, bool):
                        cells.append(f'<c r="{ref}" t="b"><v>{1 if v else 0}</v></c>')
                    elif isinstance(v, (int, float)):
                        cells.append(f'<c r="{ref}"><v>{v}</v></c>')
                    else:
                        cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{xml_escape(str(v))}</t></is></c>')
                xml_rows.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
            zf.writestr(
                f"xl/worksheets/sheet{s_idx}.xml",
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f'<sheetData>{"".join(xml_rows)}</sheetData></worksheet>',
            )
    os.replace(temporary, path)


def write_excel_workbook(
    path: Path,
    sheets: dict[str, pd.DataFrame],
    *,
    styled: bool = True,
) -> None:
    """Write a multi-sheet Excel workbook with clean header styling and auto column widths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not _HAS_OPENPYXL:
        _write_minimal_xlsx(path, sheets)
        return
    workbook = Workbook()
    workbook.remove(workbook.active)
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for raw_name, frame in sheets.items():
        sheet_name = raw_name[:31]
        sheet = workbook.create_sheet(sheet_name)
        headers = [str(col) for col in frame.columns]
        sheet.append(headers)
        for row in frame.itertuples(index=False, name=None):
            cleaned = [None if pd.isna(val) else (val.item() if hasattr(val, "item") else val) for val in row]
            sheet.append(cleaned)
        if styled:
            for col_idx in range(1, len(headers) + 1):
                cell = sheet.cell(1, col_idx)
                cell.font = Font(bold=True)
                cell.fill = header_fill
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            for row_idx in range(2, sheet.max_row + 1):
                for col_idx in range(1, len(headers) + 1):
                    sheet.cell(row_idx, col_idx).alignment = Alignment(vertical="top", wrap_text=True)
            sheet.freeze_panes = "A2"
            if sheet.max_row >= 1 and sheet.max_column >= 1:
                sheet.auto_filter.ref = sheet.dimensions
        for col_idx in range(1, sheet.max_column + 1):
            values = [str(sheet.cell(r, col_idx).value or "") for r in range(1, min(sheet.max_row, 300) + 1)]
            width = min(max(max((len(v) for v in values), default=10) + 2, 11), 44)
            sheet.column_dimensions[get_column_letter(col_idx)].width = width
    temporary = path.with_name(path.name + ".tmp.xlsx")
    workbook.save(temporary)
    os.replace(temporary, path)


def build_provenance(
    source_dir: Path,
    *,
    bundle_id: str,
    upstream_paths: list[Path],
    tables_map: dict[str, pd.DataFrame],
    extra_meta: dict[str, Any] | None = None,
) -> Path:
    """Write source_data/provenance.json recording upstream hashes and table dimensions."""
    source_files = [
        {"path": portable_path(path), "sha256": sha256(path)}
        for path in upstream_paths
        if path.is_file()
    ]
    tables_info: dict[str, Any] = {}
    for filename, frame in tables_map.items():
        csv_path = source_dir / filename
        tables_info[filename] = {
            "output_csv": filename,
            "output_sha256": sha256(csv_path),
            "rows": len(frame),
            "columns": len(frame.columns),
            "header": [str(col) for col in frame.columns],
        }
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "bundle_id": bundle_id,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "source_files": source_files,
        "tables": tables_info,
    }
    if extra_meta:
        payload.update(extra_meta)
    provenance_path = source_dir / "provenance.json"
    atomic_json(provenance_path, json_ready(payload))
    return provenance_path


def build_source_manifest(
    package_dir: Path,
    *,
    id_key: str,
    item_id: str,
    active_key: str,
    active_meta: dict[str, Any],
) -> Path:
    """Write source_manifest.yaml mirroring plot_GPT55/Figure_2/source_manifest.yaml."""
    source_dir = package_dir / "source_data"
    entries = []
    for path in sorted(source_dir.iterdir()):
        if path.is_file():
            entries.append({
                "path": f"source_data/{path.name}",
                "sha256": sha256(path),
            })
    payload = {
        id_key: item_id,
        "schema_version": 1,
        "source_data": entries,
        active_key: json_ready(active_meta),
    }
    manifest_path = package_dir / "source_manifest.yaml"
    atomic_yaml(manifest_path, payload)
    return manifest_path


def _run_standalone(script_path: Path, args: list[str], *, cwd: Path) -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [sys.executable, "-B", str(script_path.resolve()), *args],
        cwd=cwd.resolve(),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Standalone script {script_path} failed ({completed.returncode}):\n"
            f"{completed.stdout}\n{completed.stderr}"
        )


def _check_no_disallowed_exports(directory: Path) -> None:
    bad = [p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in DISALLOWED_FIGURE_EXTENSIONS]
    if bad:
        raise ValueError(f"Disallowed figure export extensions found: {bad}")


def package_figure_bundle(
    package_dir: Path,
    *,
    figure_id: str,
    yaml_config: dict[str, Any],
    script_source: str,
    readme_text: str,
    caption_text: str,
    source_tables: dict[str, pd.DataFrame],
    workbook_sheets: dict[str, pd.DataFrame],
    upstream_paths: list[Path],
    provenance_extra: dict[str, Any] | None = None,
    dpi: int = 600,
) -> dict[str, Any]:
    """Create and verify one self-contained Figure/FigureS bundle."""
    package_dir.mkdir(parents=True, exist_ok=True)
    source_dir = package_dir / "source_data"
    reproduced_dir = package_dir / "reproduced"
    source_dir.mkdir(exist_ok=True)
    reproduced_dir.mkdir(exist_ok=True)

    for filename, frame in source_tables.items():
        atomic_csv(source_dir / filename, frame)
    workbook_path = source_dir / f"{figure_id}_source_data.xlsx"
    write_excel_workbook(workbook_path, workbook_sheets, styled=True)
    build_provenance(
        source_dir,
        bundle_id=figure_id,
        upstream_paths=upstream_paths,
        tables_map=source_tables,
        extra_meta={
            "workbook": f"source_data/{workbook_path.name}",
            "workbook_sha256": sha256(workbook_path),
            **(provenance_extra or {}),
        },
    )

    yaml_path = package_dir / f"{figure_id}.yaml"
    atomic_yaml(yaml_path, yaml_config)
    (package_dir / "README.md").write_text(readme_text.strip() + "\n", encoding="utf-8")
    (package_dir / "caption.md").write_text(caption_text.strip() + "\n", encoding="utf-8")

    slug = figure_id.lower()
    script_path = package_dir / f"plot_{slug}.py"
    script_path.write_text(script_source.rstrip() + "\n", encoding="utf-8")

    # Execute standalone from parent root without PYTHONPATH to prove portability
    _run_standalone(script_path, ["--dpi", str(dpi)], cwd=package_dir.parent.parent)
    reproduced_png = reproduced_dir / f"{figure_id}.png"
    if not reproduced_png.is_file() or reproduced_png.stat().st_size == 0:
        raise FileNotFoundError(f"Expected reproduced PNG missing or empty: {reproduced_png}")

    root_png = package_dir / f"{figure_id}.png"
    shutil.copy2(reproduced_png, root_png)
    shutil.copy2(reproduced_png, source_dir / f"{figure_id}.png")
    _check_no_disallowed_exports(package_dir)

    with Image.open(root_png) as img:
        width_px, height_px = img.size
        img_dpi = img.info.get("dpi", (dpi, dpi))

    active_meta = {
        "figure": f"{figure_id}.png",
        "reproduced_figure": f"reproduced/{figure_id}.png",
        "figure_sha256": sha256(root_png),
        "dpi": dpi,
        "reported_dpi": [round(float(x), 1) for x in img_dpi],
        "dimensions": [int(width_px), int(height_px)],
        "configuration": yaml_path.name,
        "configuration_sha256": sha256(yaml_path),
        "renderer": script_path.name,
        "renderer_sha256": sha256(script_path),
        "workbook": f"source_data/{workbook_path.name}",
        "workbook_sha256": sha256(workbook_path),
    }
    manifest_path = build_source_manifest(
        package_dir,
        id_key="figure_id",
        item_id=figure_id,
        active_key="active_render",
        active_meta=active_meta,
    )
    return {"id": figure_id, "kind": "figure", "dir": str(package_dir), "manifest": str(manifest_path), **active_meta}


def package_table_bundle(
    package_dir: Path,
    *,
    table_id: str,
    yaml_config: dict[str, Any],
    script_source: str,
    readme_text: str,
    markdown_text: str,
    raw_tables: dict[str, pd.DataFrame],
    workbook_sheets: dict[str, pd.DataFrame],
    upstream_paths: list[Path],
    provenance_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create and verify one self-contained Table/TableS bundle."""
    package_dir.mkdir(parents=True, exist_ok=True)
    source_dir = package_dir / "source_data"
    reproduced_dir = package_dir / "reproduced"
    source_dir.mkdir(exist_ok=True)
    reproduced_dir.mkdir(exist_ok=True)

    for filename, frame in raw_tables.items():
        atomic_csv(source_dir / filename, frame)
    workbook_path = source_dir / f"{table_id}_source_data.xlsx"
    write_excel_workbook(workbook_path, workbook_sheets, styled=True)
    build_provenance(
        source_dir,
        bundle_id=table_id,
        upstream_paths=upstream_paths,
        tables_map=raw_tables,
        extra_meta={
            "workbook": f"source_data/{workbook_path.name}",
            "workbook_sha256": sha256(workbook_path),
            **(provenance_extra or {}),
        },
    )

    yaml_path = package_dir / f"{table_id}.yaml"
    atomic_yaml(yaml_path, yaml_config)
    (package_dir / "README.md").write_text(readme_text.strip() + "\n", encoding="utf-8")
    (package_dir / f"{table_id}.md").write_text(markdown_text.strip() + "\n", encoding="utf-8")

    slug = table_id.lower()
    script_path = package_dir / f"build_{slug}.py"
    script_path.write_text(script_source.rstrip() + "\n", encoding="utf-8")

    _run_standalone(script_path, [], cwd=package_dir.parent.parent)
    repro_csv = reproduced_dir / f"{table_id}.csv"
    repro_xlsx = reproduced_dir / f"{table_id}.xlsx"
    if not repro_csv.is_file() or not repro_xlsx.is_file():
        raise FileNotFoundError(f"Expected reproduced table outputs missing in {reproduced_dir}")

    root_csv = package_dir / f"{table_id}.csv"
    root_xlsx = package_dir / f"{table_id}.xlsx"
    shutil.copy2(repro_csv, root_csv)
    shutil.copy2(repro_xlsx, root_xlsx)
    built = pd.read_csv(root_csv)

    active_meta = {
        "table_csv": f"{table_id}.csv",
        "table_xlsx": f"{table_id}.xlsx",
        "table_md": f"{table_id}.md",
        "csv_sha256": sha256(root_csv),
        "xlsx_sha256": sha256(root_xlsx),
        "rows": len(built),
        "columns": len(built.columns),
        "configuration": yaml_path.name,
        "configuration_sha256": sha256(yaml_path),
        "builder": script_path.name,
        "builder_sha256": sha256(script_path),
        "workbook": f"source_data/{workbook_path.name}",
        "workbook_sha256": sha256(workbook_path),
    }
    manifest_path = build_source_manifest(
        package_dir,
        id_key="table_id",
        item_id=table_id,
        active_key="active_table",
        active_meta=active_meta,
    )
    return {"id": table_id, "kind": "table", "dir": str(package_dir), "manifest": str(manifest_path), **active_meta}

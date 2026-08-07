import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";

const [payloadPath, outputDir, previewDir] = process.argv.slice(2);
if (!payloadPath || !outputDir) {
  throw new Error("usage: export_severity_workbooks.mjs PAYLOAD_JSON OUTPUT_DIR [PREVIEW_DIR]");
}

const nodeModules = process.env.ARTIFACT_TOOL_NODE_MODULES;
if (!nodeModules) {
  throw new Error("ARTIFACT_TOOL_NODE_MODULES must point to the bundled node_modules directory");
}
const require = createRequire(path.join(nodeModules, "package.json"));
const { SpreadsheetFile, Workbook } = require("@oai/artifact-tool");
const payload = JSON.parse(await fs.readFile(payloadPath, "utf8"));

const border = { preset: "all", style: "thin", color: "#C9C9C9" };

function taskGroups(records) {
  const groups = [];
  for (const record of records) {
    const previous = groups.at(-1);
    if (!previous || previous.task_id !== record.task_id) {
      groups.push({ task_id: record.task_id, records: [record] });
    } else {
      previous.records.push(record);
    }
  }
  return groups;
}

function styleSheetBase(sheet) {
  sheet.showGridLines = false;
  sheet.freezePanes.freezeRows(1);
}

function addLongSheet(workbook, definition, methodColors, secondaryKey) {
  const sheet = workbook.worksheets.add(definition.name);
  styleSheetBase(sheet);
  const groups = taskGroups(definition.records);
  const rows = [["Task", "Protocol", null, "Ry", secondaryKey]];
  for (const group of groups) {
    for (const [index, record] of group.records.entries()) {
      rows.push([
        index === 0 ? group.task_id : null,
        null,
        record.method_short,
        record.Ry,
        record[secondaryKey],
      ]);
    }
  }
  const used = sheet.getRangeByIndexes(0, 0, rows.length, 5);
  used.values = rows;
  used.format = {
    font: { name: "Arial", size: 10, color: "#222222" },
    borders: border,
    verticalAlignment: "center",
  };
  sheet.mergeCells("B1:C1");
  sheet.getRange("A1:E1").format = {
    fill: "#F2F2F2",
    font: { name: "Arial", size: 10, bold: true, color: "#222222" },
    borders: border,
    horizontalAlignment: "center",
    verticalAlignment: "center",
  };
  sheet.getRange("A1:E1").format.rowHeightPx = 28;
  sheet.getRange(`D2:E${rows.length}`).format.numberFormat = "0.000";
  sheet.getRange(`D2:E${rows.length}`).format.horizontalAlignment = "right";

  let row = 2;
  for (const group of groups) {
    const start = row;
    const end = row + group.records.length - 1;
    if (start !== end) sheet.mergeCells(`A${start}:A${end}`);
    sheet.getRange(`A${start}:A${end}`).format = {
      fill: "#F7F7F7",
      font: { name: "Arial", size: 10, bold: true, color: "#222222" },
      borders: border,
      verticalAlignment: "center",
      horizontalAlignment: "left",
    };
    for (const record of group.records) {
      sheet.getRange(`B${row}`).format.fill = methodColors[record.method_short] ?? "#777777";
      if (record.method_short === "RandCV") {
        sheet.getRange(`C${row}:E${row}`).format.font = {
          name: "Arial",
          size: 10,
          bold: true,
          color: "#222222",
        };
      }
      row += 1;
    }
  }
  sheet.getRange(`A2:E${rows.length}`).format.rowHeightPx = 22;
  sheet.getRange(`A1:A${rows.length}`).format.columnWidthPx = 190;
  sheet.getRange(`B1:B${rows.length}`).format.columnWidthPx = 34;
  sheet.getRange(`C1:C${rows.length}`).format.columnWidthPx = 115;
  sheet.getRange(`D1:E${rows.length}`).format.columnWidthPx = 92;
  return sheet;
}

function addWideSheet(workbook, definition, secondaryKey) {
  const sheet = workbook.worksheets.add(definition.name);
  styleSheetBase(sheet);
  const groups = taskGroups(definition.records);
  const header = ["Task", "Space", ...definition.wide_methods];
  const rows = [header];
  for (const group of groups) {
    const byMethod = new Map(group.records.map((record) => [record.method_short, record]));
    rows.push([
      group.task_id,
      secondaryKey,
      ...definition.wide_methods.map((method) => byMethod.get(method)?.[secondaryKey] ?? null),
    ]);
    rows.push([
      null,
      "Ry",
      ...definition.wide_methods.map((method) => byMethod.get(method)?.Ry ?? null),
    ]);
  }
  const used = sheet.getRangeByIndexes(0, 0, rows.length, header.length);
  used.values = rows;
  used.format = {
    font: { name: "Arial", size: 10, color: "#222222" },
    borders: border,
    verticalAlignment: "center",
  };
  sheet.getRangeByIndexes(0, 0, 1, header.length).format = {
    fill: "#D9EAF7",
    font: { name: "Arial", size: 10, bold: true, color: "#222222" },
    borders: border,
    horizontalAlignment: "center",
    verticalAlignment: "center",
  };
  sheet.getRangeByIndexes(0, 0, 1, header.length).format.rowHeightPx = 28;
  if (rows.length > 1 && header.length > 2) {
    sheet.getRangeByIndexes(1, 2, rows.length - 1, header.length - 2).format.numberFormat =
      "0.000";
    sheet.getRangeByIndexes(1, 2, rows.length - 1, header.length - 2).format.horizontalAlignment =
      "right";
  }
  sheet.getRange(`B2:B${rows.length}`).format = {
    font: { name: "Arial", size: 10, italic: true, color: "#222222" },
    borders: border,
    horizontalAlignment: "center",
    verticalAlignment: "center",
  };
  let row = 2;
  for (const group of groups) {
    sheet.mergeCells(`A${row}:A${row + 1}`);
    sheet.getRange(`A${row}:A${row + 1}`).format = {
      fill: "#F7F7F7",
      font: { name: "Arial", size: 10, bold: true, color: "#222222" },
      borders: border,
      verticalAlignment: "center",
      horizontalAlignment: "left",
    };
    row += 2;
  }
  sheet.getRangeByIndexes(1, 0, rows.length - 1, header.length).format.rowHeightPx = 22;
  sheet.getRange(`A1:A${rows.length}`).format.columnWidthPx = 190;
  sheet.getRange(`B1:B${rows.length}`).format.columnWidthPx = 72;
  if (header.length > 2) {
    sheet.getRangeByIndexes(0, 2, rows.length, header.length - 2).format.columnWidthPx = 92;
  }
  return sheet;
}

async function buildWorkbook(kind, secondaryKey) {
  const workbook = Workbook.create();
  for (const definition of payload.sheets) {
    if (kind === "long") {
      addLongSheet(workbook, definition, payload.method_colors, secondaryKey);
    } else {
      addWideSheet(workbook, definition, secondaryKey);
    }
  }
  return workbook;
}

await fs.mkdir(outputDir, { recursive: true });
for (const [spaceName, secondaryKey] of [["YX", "Rx"], ["YZ", "Rz"]]) {
  for (const kind of ["long", "wide"]) {
    const workbook = await buildWorkbook(kind, secondaryKey);
    const filename = `${spaceName}_Severity_Summary_${kind === "long" ? "Long" : "Wide"}.xlsx`;
    const output = await SpreadsheetFile.exportXlsx(workbook);
    const outputPath = path.join(outputDir, filename);
    await output.save(outputPath);
    await fs.rm(`${outputPath}.inspect.ndjson`, { force: true });

    if (previewDir) {
      await fs.mkdir(previewDir, { recursive: true });
      for (const definition of payload.sheets) {
        const preview = await workbook.render({
          sheetName: definition.name,
          autoCrop: "all",
          scale: 1.25,
          format: "png",
        });
        const safeName = definition.name.replace(/[^A-Za-z0-9._-]+/g, "_");
        await fs.writeFile(
          path.join(previewDir, `${spaceName}_${kind}_${safeName}.png`),
          new Uint8Array(await preview.arrayBuffer()),
        );
      }
    }
  }
}

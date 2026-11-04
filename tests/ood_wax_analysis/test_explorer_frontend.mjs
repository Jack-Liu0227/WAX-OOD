import assert from "node:assert/strict";
import test from "node:test";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const frontend = require("../../wax_error_relationship/web/app.js");


test("feature-level detail rejects mixed models and mixed splits", () => {
  const mixedModels = [
    { model_id: "catboost", split_id: "fold_0" },
    { model_id: "xgboost", split_id: "fold_0" },
  ];
  const mixedSplits = [
    { model_id: "catboost", split_id: "fold_0" },
    { model_id: "catboost", split_id: "fold_1" },
  ];
  const exact = [{ model_id: "catboost", split_id: "fold_0" }];

  assert.equal(frontend.detailRunSelection(mixedModels).ok, false);
  assert.match(frontend.detailRunSelection(mixedModels).message, /one Model/i);
  assert.equal(frontend.detailRunSelection(mixedSplits).ok, false);
  assert.match(frontend.detailRunSelection(mixedSplits).message, /one split/i);
  assert.equal(frontend.detailRunSelection(exact).ok, true);
});


test("ranked feature views show every row by default and only truncate explicitly", () => {
  const rows = Array.from({ length: 31 }, (_, index) => ({
    feature: `f_${index}`,
    spearman_r: (index - 15) / 50,
  }));

  const allRows = frontend.rankMetricRows(rows, "spearman_r");
  const topTwenty = frontend.rankMetricRows(rows, "spearman_r", 20);

  assert.equal(allRows.length, 31);
  assert.equal(topTwenty.length, 20);
  assert.equal(new Set(allRows.map((row) => row.feature)).size, 31);
});


test("feature-level preparation refuses duplicate categorical bars", () => {
  const rows = [
    { feature: "Mn", spearman_r: 0.35 },
    { feature: "Mn", spearman_r: 0.32 },
  ];

  assert.deepEqual(frontend.duplicateValues(rows, "feature"), ["Mn"]);
});


test("formula notes use rendered MathML instead of ASCII pseudo-formulas", () => {
  const formula = frontend.formulaHtml("sample_wax_error");

  assert.match(formula, /<math[\s>]/);
  assert.match(formula, /<mfrac>/);
  assert.doesNotMatch(formula, /sum_j|\*/);
});


test("hybrid overview maps Set A to extrapolation and Set B to inner OOD", () => {
  assert.equal(frontend.overviewScopeLabel("combined"), "Combined");
  assert.equal(frontend.overviewScopeLabel("extrapolation"), "Set A · Extrapolation");
  assert.equal(frontend.overviewScopeLabel("inner_ood"), "Set B · Inner OOD");
  assert.equal(frontend.overviewScopeSlug("hybrid_ood", "extrapolation"), "hybrid_set_a");
  assert.equal(frontend.overviewScopeSlug("hybrid_ood", "inner_ood"), "hybrid_set_b");
});


test("overview rows preserve mode and selected scope", () => {
  const rows = [
    { ood_mode: "pure_ood", scope: "combined", value: 1 },
    { ood_mode: "hybrid_ood", scope: "combined", value: 2 },
    { ood_mode: "hybrid_ood", scope: "extrapolation", value: 3 },
    { ood_mode: "hybrid_ood", scope: "inner_ood", value: 4 },
  ];

  assert.deepEqual(
    frontend.filterOverviewRows(rows, "hybrid_ood", "extrapolation").map((row) => row.value),
    [3],
  );
  assert.deepEqual(
    frontend.filterOverviewRows(rows, "pure_ood", "inner_ood").map((row) => row.value),
    [1],
  );
});

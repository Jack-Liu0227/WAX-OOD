# Acquisition Strategies and Design Campaigns

Use `src/campaign/` and `scripts.campaign.run` to run reproducible, closed-loop active-learning and Bayesian-optimization campaigns across multiple tasks, models, OOD scenarios (`random`, `S1`, `S2`, `S3`), and acquisition strategies. At each round, a policy selects an entire batch from the unlabelled pool using only the currently revealed labels before ground-truth values are disclosed for the next training round.

## Prerequisites and Installation

Use Python 3.10 or newer. Install core dependencies and `models-boosting` when running
`catboost_ensemble`. Add `reproduction` for Word reports and manuscript updates:

```powershell
python -m pip install -e ".[dev,models-boosting,reproduction]"
```

For remote TabPFN campaign runs, install `.[models-tabpfn]` and export `TABPFN_API_KEY`
or `PRIORLABS_API_KEY`. Run all commands from the repository root. On Windows, set
`$env:PYTHONPATH='src;.'` to give the local `regression` package precedence over any
unrelated module installed under that name. The retained manuscript renderer requires
Microsoft Word on Windows and `pywin32` plus `PyMuPDF`; these are optional local tools.

## Quickstart

Run a lightweight 1-task, 1-seed, 1-round validation campaign into an isolated directory and audit the saved predictions and training IDs:

```powershell
$env:PYTHONPATH='src;.'
python -B -m scripts.campaign.run `
  --config configs/campaign/matrix.yaml `
  --tasks Ti-UTS `
  --models rf `
  --seeds 1 `
  --rounds 1 `
  --output output/campaign/validation_ti_uts

python -B -m scripts.campaign.validate_bundle --campaign output/campaign/validation_ti_uts
```

## Concepts and Options

### Acquisition strategies registered in `src/campaign/`

| Family | Strategy key | Display name | Selection / calibration rule |
| --- | --- | --- | --- |
| Baselines | `random` | Random | Uniform sampling without replacement from unlabelled pool $U_t$ |
| Baselines | `greedy` | Greedy | Top-$b$ by predicted mean $\mu(x)$ |
| Baselines | `ucb` | UCB | Top-$b$ by $\mu(x) + \kappa\sigma(x)$ (default $\kappa=1.0$) |
| Baselines | `ei` | Standard BO | Expected Improvement $\operatorname{EI}(x;\sigma)$ using raw surrogate $\sigma(x)$ |
| Coverage-aware | `regime_aware` | Regime-aware | Main design-protocol policy (`configs/simulation/simulation.yaml`): uncovered exploration ranked by $\mu$ with max 1 per fixed cluster, covered UCB, remaining-pool UCB refill |
| Coverage-aware | `state_aware` | Coverage-aware batch acquisition | Covered UCB + uncovered $\mu$-ranked cluster-capped exploration |
| Ablation | `state_aware_nn` | Nearest-neighbor distance ablation | Covered UCB + uncovered exploration prioritizing farthest neighbor from $L_t$ |
| SA-BO (pointwise) | `ei_global` | Global recalibration | Global scale factor $c_g$ calibrated via internal random CV folds, then $\operatorname{EI}(x;c_g\bar\sigma)$ |
| SA-BO (pointwise) | `ei_severity` | Severity calibration | Dual-severity ($R_x$, $\hat{r}_y$) Huber error-law calibration $\sigma_{\mathrm{cal}}$, then $\operatorname{EI}(x;\sigma_{\mathrm{cal}})$ |
| SA-BO (pointwise) | `ei_gate_raw` | Gate only | Spearman $\rho_h$ informativeness gate: EI with raw $\sigma$ in supported region, cluster-capped $\mu$ exploration outside |
| SA-BO (pointwise) | `ei_gate_severity` | Full SA-BO | Informativeness gate combined with severity-calibrated $\sigma_{\mathrm{cal}}$ |
| Conformal | `ei_shift_weighted` | Shift-weighted conformal | 75%/25% split calibration weighted by pool-vs-train density ratio $\hat{w}(x)$ with fallback for unbounded intervals |
| Set-SA-BO | `set_ry_grid` | Set Ry (grid CV) | Legacy 7-point `lambda_grid` Winkler-CV directional target-severity calibration baseline |
| Set-SA-BO | `set_ry` | Set Ry calibration | Set-level directional target-severity bias and continuous-slope uncertainty calibration |
| Set-SA-BO | `set_ry_bidir` | Set Ry bidirectional | Set-level bidirectional signed target-severity bias and continuous-slope uncertainty calibration |
| Set-SA-BO | `set_rx` | Set Rx batch coverage | Set-level covariate coverage batch selection |
| Set-SA-BO | `set_rx_fixed` | Set Rx fixed diversity | Fixed-weight (`fixed_weight`) diversity variant |
| Set-SA-BO | `set_sa_bo` | Full Set-Level SA-BO | Combined prototype coverage + severity calibration + adaptive exploration gate |

Sensitivity analysis over acquisition scoring rules is supported via `--acquisitions ei pi pessimistic_20` for EI-family strategies.

## API and CLI Reference

### CLI (`scripts.campaign.run`)

```powershell
python -B -m scripts.campaign.run --config configs/campaign/matrix.yaml [--resume]
```

| Flag | Description |
| --- | --- |
| `--config` | Required campaign matrix YAML (e.g. [configs/campaign/matrix.yaml](../../configs/campaign/matrix.yaml) or [configs/simulation/simulation.yaml](../../configs/simulation/simulation.yaml)) |
| `--output` | Override output root declared in the YAML config |
| `--tasks`, `--models`, `--policies`, `--scenarios`, `--seeds`, `--rounds` | Filter subsets of tasks, models, policies, scenarios, seeds, or maximum rounds |
| `--acquisitions` | Choices `{ei, pi, pessimistic_20}` |
| `--kappa`, `--rho`, `--coverage-quantile`, `--batch-cluster-limit` | Override UCB weight, exploration quota fraction, coverage quantile, or per-cluster cap |
| `--jobs` | Parallel worker count (default: `10` across `scripts.campaign.run`, `scripts.campaign.fixed_pool`, and `scripts.reproduce.update_campaign`) |
| `--resume` | Resume incomplete runs from SQLite/CSV checkpoints using the identical configuration |

### Update, validate, and compare campaign bundles

| Module | Options and behavior |
| --- | --- |
| `scripts.reproduce.update_campaign` | `--config`, `--figures-config`, `--supplementary-config`, `--jobs` (default `10`), `--resume`, `--figures-only`, `--extra-delta DIR ...`, `--report-python`. Validates full run identities, merges complete source runs, and regenerates figures and the report. Source bundles are retained. |
| `scripts.campaign.validate_bundle` | Required `--campaign`; optional `--config`. Verifies schema-4 artifact hashes, initial sample identities, complete round budgets, metrics, and source maps. Supports raw and merged Set-SA-BO bundles. |
| `scripts.campaign.compare_calibration` | Required `--campaign`; optional `--output`. Compares `set_ry_grid`, `set_ry`, and `set_ry_bidir` on paired seeds and writes source tables, a report, and a 600 dpi PNG. |
| `scripts.campaign.plot_iteration_residual_width` | `--campaign` (default `output/campaign/strategy_comparison`), `--output` (default `output/campaign/iteration_residual_width`), `--config`, `--policies`, `--tasks`, `--chunksize`, `--jobs`. Streams `selections.csv` and writes per-strategy CSV summaries plus 600 dpi control charts comparing `actual_y - mu` against raw and calibrated 90% prediction intervals across iterations. |
| `scripts.reproduce.prepare_campaign_grid_reference` | Required `--reference` and `--output`. Verifies an existing historical `set_ry` table split against its source and writes the `set_ry_grid` provenance manifest. It does not change table values. |
| `scripts.reproduce.continue_campaign` | `--config`, `--delta`, `--grid-delta`, `--campaign`, `--state-dir`, `--jobs` (default `12`), `--postprocess-jobs` (default `4`), optional `--manuscript` and `--solver-max-nfev` (integer above `200`, disabled by default). Resumes the three changed strategies, halves workers after explicit allocation errors, then merges, compares, and optionally updates the manuscript. An OS lock prevents concurrent supervisors in the same state directory. |
| `scripts.reproduce.update_campaign_manuscript` | Required `--campaign` and `--manuscript`; `--input-manifest` defaults to `output/campaign/_continuation/manuscript_input.json`. Verifies the recorded manuscript hash, preserves historical results and fields, adds current methods and results, backs up the input, and renders pages. `--no-wait-for-review` returns with visual review pending. |
| `scripts.campaign.export_manuscript_sa_bo` | `--campaign` (default `output/campaign/strategy_comparison`), `--figures` (default `output/paper/set_sa_bo`), `--fixed-pool` (default `output/campaign/fixed_pool`), `--output` (default `output/campaign/manuscript_SA_BO`). Packages self-contained `Figure/`, `FigureS/`, `Table/`, and `TableS/` bundles (`Figure_6`, `Figure_S3`–`Figure_S7`, `Table_5`–`Table_7`, `Table_S14`–`Table_S18`) with YAML configs, standalone reproduction scripts, `source_data/`, Excel workbooks, SHA-256 `source_manifest.yaml` files, and `reproduce_all.py`. |
| `scripts.reproduce.update_v12_manuscript` | `--source`, `--output`, `--assets` (default `output/campaign/manuscript_SA_BO`), `--campaign` (default `output/campaign/strategy_comparison`), `--no-render`. Backs up the source `.docx`, preserves prior Phase A/ablation evidence, Word fields, and embedded images, inserts Section 2.5 (`Table 5`, `Table 6`, `Fig. 6`), Methods `Table 7`, SI `Figs. S3`–`S7` & `Tables S14`–`S18`, and renders PNG pages into `manuscript_render/` for visual review. |

The continuation's `status.json` records its stage, process IDs, committed run count,
commands, and logs. The manuscript stage waits for an agent to inspect the rendered
pages and mark its update manifest complete. A running or rendered-but-unreviewed
stage does not establish completion of the scientific deliverables.

### Python API (`src/campaign/`)

Key exports in [src/campaign/__init__.py](../../src/campaign/__init__.py):
- `create_policy(name, **kwargs)` — instantiates `RandomPolicy`, `GreedyPolicy`, `UCBPolicy`, `EIPolicy`, `StateAwarePolicy`, `StateAwareNNPolicy`, or `RegimeAwarePolicy`
- `select_set_batch(...)` — executes Set-SA-BO batch selection (`set_ry_grid`, `set_ry`, `set_ry_bidir`, `set_rx`, `set_rx_fixed`, `set_sa_bo`)
- `fit_asymmetric_calibration(...)`, `fit_bidirectional_calibration(...)`, `CalibrationSettings` (`scale_fit_mode` defaults to `"oof_huber"`)
- `simulate(...)`, `CampaignSettings`, `SetLevelSettings`, `UncertaintySettings`
- `summarize_campaign(...)`, `error_diagnostics(...)`, `paired_comparisons(...)`

## Inputs, Configuration, and Outputs

- **Configuration files**:
  - [configs/campaign/matrix.yaml](../../configs/campaign/matrix.yaml): Set-SA-BO 15-task (6 alloy + 9 Matbench regression), 2-model, 4-scenario (`random`, `S1`, `S2`, `S3`), 20-seed matrix (`protocol: set_sa_bo`).
  - [configs/simulation/simulation.yaml](../../configs/simulation/simulation.yaml): Design-campaign protocol (`random`, `greedy`, `ucb`, `ei`, `regime_aware`).
  - Curated single-record task configs under `configs/campaign/tasks/curated/` enforce `duplicate_policy: forbid` and snapshot evidence hashes.

The current matrix contains eleven strategies. It retains the original grid result
as `set_ry_grid`, refits directional `set_ry` continuously, and adds signed
`set_ry_bidir`. Calibration settings are nested under `uncertainty.calibration`:
`scale_fit_mode` accepts `oof_huber` (default), `oof_winkler_continuous`, or `grid_cv`;
`lambda_max` defaults to `10.0` and `lambda_prior_strength` to `0.0001`. The grid arm
uses `lambda_grid` independently of the default continuous fit. One slope is fitted
per round; candidate severity and isotonic bias determine each candidate's correction.

Task data requires a unique identity after the declared duplicate policy, a finite
numeric target, and ordered feature roles. Input targets remain hidden from selection
until the entire batch has been chosen. New measured labels join the labelled set
before the next round's model and calibrators are fitted. The acquisition budget is
`min(rounds * batch_size, floor(pool_budget_fraction * |U0|))`, so small tasks may
finish before fifteen full batches.
- **Output directory layout**:
  - `data/selections.csv` — per-selection `mu`, `mu_used`, raw and calibrated spreads, `bias_correction`, acquisition scores, `actual_y`, `absolute_error`, `absolute_error_used`, and `train_ids_sha256`
  - `data/campaign.sqlite` — raw-bundle per-run evidence (full-pool snapshots saved for the first seed by default)
  - `diagnostics/` — interval coverage, width, and paired statistical comparisons
  - `reported/campaign_report_zh.md` — automated summary report generated by `scripts.campaign.report` (reference layout in [campaign_report_template.md](campaign_report_template.md))
  - `curation_evidence/` — verified input/decision/reference snapshots for curated tasks

Merged bundles retain `data/run_sources.csv`, `merge_sources.json`, `provenance.json`,
and `sources/<source-number>/` snapshots. Result-manifest fingerprints and original
execution fingerprints are separate fields. Raw SQLite checkpoints stay in the
preserved source bundles; the merged bundle is not itself a resumable raw execution.
Selection and fit rows are replaced by complete run identity rather than mixed across
old and new rounds. Incomplete sources or changed artifact hashes are rejected.

Calibration comparisons write `reported/calibration_comparison/` containing
`paired_discovery_by_seed.csv`, `paired_discovery_summary.csv`,
`selected_prediction_scores_by_run.csv`, `selected_prediction_summary.csv`,
`slope_summary.csv`, `calibration_comparison.md`, `manifest.json`, and
`calibration_comparison.png`. Prediction MAE reduction compares raw and corrected
predictions on the same selected samples within a strategy. Differences between
strategies also reflect their different selections. Coverage uses stored two-sided
`realized_r_y` bins; this differs from historical one-sided manuscript tables.

Per-strategy iteration control charts write to `output/campaign/iteration_residual_width/`
(separate from the hashed `strategy_comparison/` bundle) containing `manifest.json`,
aggregated tables under `data/` (`representative_replicates.csv`,
`round_summary_20seeds.csv`, `cross_task_normalized_summary.csv`), and one subdirectory
per policy under `strategies/<policy>/` holding `data/representative_75points.csv`,
`data/round_summary_20seeds.csv`, and one 600 dpi PNG control chart per dataset under
`figures/`.

## End-to-End Workflows

### Run full Set-SA-BO matrix with resumable execution

```powershell
python -B -m scripts.campaign.run --config configs/campaign/matrix.yaml --resume
python -B -m scripts.campaign.validate_bundle --campaign output/campaign/strategy_comparison
python -B -m scripts.campaign.report_set_sa_bo --campaign output/campaign/strategy_comparison
```

### Preserve the grid baseline and complete a continuous-calibration delta

Keep the historical campaign and paper bundles in their existing backup directories.
After splitting the historical `set_ry` tables under the renamed `set_ry_grid` key,
verify them before merging. Resume uses the original run's exact source, data,
configuration, environment, and output identity; worker count can change.

```powershell
python -B -m scripts.reproduce.prepare_campaign_grid_reference --reference output/campaign/strategy_comparison_grid_cv_baseline --output output/campaign/_delta_set_ry_grid
python -B -m scripts.campaign.run --config configs/campaign/matrix.yaml --policies set_ry set_ry_bidir set_sa_bo --output output/campaign/_delta_oof_huber --resume --jobs 12
python -B -m scripts.reproduce.update_campaign --figures-only --extra-delta output/campaign/_delta_set_ry_grid output/campaign/_delta_oof_huber --jobs 4
python -B -m scripts.campaign.compare_calibration --campaign output/campaign/strategy_comparison
```

The configured fifteen-task matrix resolves to 103 task/scenario cases, twenty seeds,
two models, and eleven strategies, or 45,320 runs. Its three-strategy recalculation is
12,360 runs. These numbers describe the configured matrix; completion must be checked
against the actual artifacts. `--figures-only` never establishes completion when runs
are missing.

If replay confirms that a bounded OOF Huber scale fit exhausted SciPy's default
200 evaluations, the continuation can retry that specific failure without editing
the fingerprinted run sources:

```powershell
python -B -m scripts.reproduce.continue_campaign --jobs 12 --postprocess-jobs 4 --solver-max-nfev 2000
```

Every fit first executes the original solver call. Only an unsuccessful bounded
OOF Huber scale fit with solver status `0` is retried, from the original initial point.
The objective, observations, loss, bounds, seeds and convergence tolerances remain
the same. Existing successful fits and committed runs are retained. The original
execution fingerprint is preserved, and a separate recovery fingerprint records
the adapter hash and increased evaluation budget. Raw sources retain
`execution_recovery/manifest.json`, `recovery_adapter.py`, and individual fit events.
Merged `sources/` snapshots retain this ledger; `data/run_sources.csv` identifies
each affected run with `execution_recovery_fingerprint` and `solver_recovery_fits`.
Comparison reports and manuscript Methods disclose the adjustment. A retry that
still fails raises the original error and stops the continuation for diagnosis.

To update a retained manuscript, record its absolute path and SHA-256 in a JSON input
manifest before the campaign continues. The updater rejects later user edits rather
than overwriting them. It preserves prior Phase A and ablation evidence, inserts the
expanded experiment separately, backs up the source, checks field instructions and
retained images, and renders every page for visual review.

## Troubleshooting

- **`Unknown policy` error**: Check whether your config protocol matches the requested strategy keys (`set_*` belongs to `set_sa_bo`).
- **Slow full matrix runtime**: Run a 1-task, 1-seed, 1-round check in an isolated output and validate it with `scripts.campaign.validate_bundle` before launching 20-seed runs.
- **`bad allocation` or `MemoryError`**: Reduce `--jobs` and resume the same raw checkpoint. The continuation retries only explicit memory failures, halves the worker count, and preserves committed runs. Other exceptions require inspection of the stage log.
- **`Continuous severity slope fit failed: The maximum number of function evaluations is exceeded`**: Replay the failing fit to verify the cause. For confirmed evaluation exhaustion, use the continuation's optional `--solver-max-nfev 2000`; inspect the recorded fit events and preserve both execution identities. Do not edit fingerprinted calibration sources or replace checkpoint metadata.
- **`Another supervisor owns this continuation directory`**: Inspect the recorded PID and live workers. Leave the existing supervisor running; the OS lock releases when its process exits.
- **Schema-4 bundle validation**: Use `scripts.campaign.validate_bundle` (legacy schema-3 `audit.py` has been archived under `archive/code/`).
- **Changed source or partial merge input**: Verify the source manifest and complete every model/case/seed/policy run. The merge refuses changed table hashes and unfinished round schedules.
- **Manuscript changed since continuation began**: Preserve the changed manuscript and resolve its new input identity explicitly. Do not replace the input hash to bypass an unresolved edit.

## Related Documentation

- [Set-Rx, Set-Ry, and Full Set-SA-BO explained in Word](../theory/set_sa_bo_explained.docx)
- [Usage index](README.md)
- [Density confidence and OOD severity](confidence_and_severity.md)
- [Design campaign protocol](../development/design_campaign.md)
- [Set-SA-BO execution specification](../development/set_sa_bo_execution.md)
- [SA-BO A0–A6 formulas (`src/campaign/SA_BO_METHODS.md`)](../../src/campaign/SA_BO_METHODS.md)
- [Set-SA-BO strategy theory](../theory/set_sa_bo_nine_strategies.md)

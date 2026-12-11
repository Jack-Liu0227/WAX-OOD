# Paper Reproduction and Publication Plotting

Use `scripts.reproduce.data` and `scripts.reproduce.paper` to verify immutable released input archives (`Model_Results/v1/`) and render all publication figures defined in [configs/paper.yaml](../../configs/paper.yaml). All generated figures are exported strictly as **600 dpi PNG files** alongside their staged source tables and provenance manifests; PDF, SVG, TIFF, and EPS exports are rejected.

## Prerequisites and Installation

Install base dependencies plus the `reproduction` extra from the repository root (see [Installation](installation.md)):

```powershell
python -m pip install -e ".[dev,reproduction]"
```

Optional: R is only required if passing `--resample-taskwise` to recompute taskwise R resampling instead of replaying the published draws.

## Quickstart

Verify the immutable release inputs and render a two-figure subset into an isolated reproduction directory:

```powershell
python -B -m scripts.reproduce.data --root Model_Results --verify
python -B -m scripts.reproduce.paper `
  --config configs/paper.yaml `
  --figures Figure_2 Figure_3 `
  --output output/reproduction
```

## Concepts and Options

- **Immutable inputs (`Model_Results/v1/`)**: Never modify or write new outputs inside `Model_Results/v1/`. Always inspect checksums with `--verify` before reproducing paper figures.
- **Registry-driven reproduction (`configs/paper.yaml`)**: Stages source CSV/JSON tables, derives downstream tables marked `derived`, invokes YAML-styled renderers under `scripts/plotting/figures/`, enforces 600 dpi PNG metadata, and forbids non-PNG figure formats.
- **Clean-environment release verification (`scripts.reproduce.verify_release`)**: Maintainer harness that copies code, configs, and release ZIPs into an isolated virtual environment under `output/release_check/`.

## API and CLI Reference

### `scripts.reproduce.data`

```powershell
python -B -m scripts.reproduce.data --root Model_Results --verify
python -B -m scripts.reproduce.data --root Model_Results --package   # Maintainer only: creates deterministic ZIP under Model_Results/releases/
```

| Flag | Default | Description |
| --- | --- | --- |
| `--root` | `Model_Results` | Root directory containing `v1/` and `releases/` |
| `--verify` | — | Verify checksums and integrity of local release inputs |
| `--package` | — | Package `Model_Results/v1` into a deterministic local ZIP archive |

### `scripts.reproduce.paper`

```powershell
python -B -m scripts.reproduce.paper --config configs/paper.yaml [--figures ...] [--output output/reproduction]
```

| Flag | Default | Description |
| --- | --- | --- |
| `--config` | `configs/paper.yaml` | Publication figure and source-table registry YAML |
| `--inputs` | from config (`Model_Results/v1`) | Override input bundle root |
| `--output` | from config (`output/reproduction`) | Target output directory (must not overlap `datasets/`, `models/`, `Model_Results/`, `src/`, `scripts/`, `configs/`, or `manuscript/`) |
| `--figures` | all registered (`Figure_2`..`Figure_S21`) | Subset of figure IDs to render |
| `--verify-inputs` | `false` | Run release-input verification prior to rendering |
| `--skip-variants` | `false` | Omit complete S20 pages and the additional protocol figure |
| `--resample-taskwise` | `false` | Diagnostic mode: run fresh R resampling via `scripts/analysis/taskwise_r2.R` instead of exact replay |
| `--jobs` | `10` | Parallel worker count for 600 dpi figure rendering |

## Inputs, Configuration, and Outputs

- **Configuration files**:
  - [configs/paper.yaml](../../configs/paper.yaml) — master registry (`Figure_2`, `Figure_3`, `Figure_5`, `Figure_6`, `Figure_7`, `Figure_S2`–`Figure_S21`), `dpi: 600`, regression `blocks`, and model ranking candidates.
  - `configs/figures/Figure_*.yaml` — per-figure layout and typography settings synchronized by `figure_id`.
- **Outputs under `--output` (default `output/reproduction/`)**:
  - 600 dpi `.png` figure files
  - staged source CSV/JSON tables and derived summary tables needed to audit every panel
  - provenance metadata and verification manifests

## End-to-End Workflows

### Full publication reproduction with input verification

```powershell
python -B -m scripts.reproduce.paper `
  --config configs/paper.yaml `
  --verify-inputs `
  --output output/reproduction
```

### Confirm PNG-only policy on output directory

```powershell
Get-ChildItem -Recurse output\reproduction -Include *.pdf,*.svg,*.tif,*.tiff,*.eps
```

The command above must return zero matches.

## Troubleshooting

- **Checksum or missing-input failure during `--verify`**: Confirm `Model_Results/v1/` is intact and unmodified; never run data-preparation scripts directly into `Model_Results/v1/`.
- **Output path rejected**: `paper.py` forbids pointing `--output` at `datasets/`, `models/`, `Model_Results/`, `src/`, `scripts/`, `configs/`, or `manuscript/`. Write to `output/reproduction` or a custom directory under `output/`.
- **Missing `Pillow` or `python-docx`**: Install the `reproduction` extra (`python -m pip install -e ".[reproduction]"`).

## Related Documentation

- [Usage index](README.md)
- [Regression models and attribution](regression_models.md)
- [Workflow commands](../development/workflows.md)
- [WaX results review](../reported/wax_results_review.md)

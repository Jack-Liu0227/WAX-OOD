# Installation and Environment Setup

This guide explains how to install `alloy-wax` and its optional dependency groups for Python `>=3.10`, configure external API credentials safely, and verify your local checkout before running scientific workflows. It covers environment setup only; see [WaX and U-WaX analysis](wax_analysis.md) or the [usage index](README.md) for specific workflows.

## Prerequisites and Installation

- **Python**: `>=3.10` (declared in [pyproject.toml](../../pyproject.toml)).
- **Core dependencies** (installed automatically): `matplotlib>=3.8`, `numpy>=1.26`, `pandas>=2.0`, `POT>=0.9.5`, `scikit-learn>=1.4`, `scipy>=1.11`, `torch>=2.1`, and `PyYAML>=6.0`.
- **R** (optional): Only required if using `--resample-taskwise` in [paper_reproduction_and_plotting.md](paper_reproduction_and_plotting.md).

Run all installation commands from the repository root:

```powershell
python -m pip install -e ".[dev]"
```

### uv-managed environment

This checkout is developed and tested with [uv](https://docs.astral.sh/uv/)
(`>=0.10`). [`.python-version`](../../.python-version) pins the interpreter
(`3.11`) and the tracked [`uv.lock`](../../uv.lock) pins every resolved version,
including which PyTorch build is used:

| Platform | PyTorch index | Resolved wheel |
| --- | --- | --- |
| Windows | `https://download.pytorch.org/whl/cu130`, declared in `[tool.uv.sources]` | `torch==2.13.0+cu130` |
| Other | default index (PyPI) | `torch==2.13.0` |

`[tool.uv] constraint-dependencies` holds both builds at the same PyTorch
version, so CPU and CUDA runs share identical semantics. Create or refresh the
environment with:

```powershell
uv sync --extra dev --extra reproduction --extra hea-tools --extra ood-tools --extra models-tabpfn
```

That extra set is the minimum required to collect and run the whole test suite;
add `--extra models-boosting`, `--extra materials-representations`, or
`--extra explorer` when a workflow needs them. Run commands through the locked
environment instead of activating it:

```powershell
uv run python -B -m scripts.analysis.run --help
uv run python -m pytest -q
```

`uv sync` is exact: it removes packages absent from `uv.lock`. Never run
`pip install` inside the `uv`-managed `.venv`. After editing dependencies or
extras in [pyproject.toml](../../pyproject.toml), run `uv lock` (without
`--upgrade`) and commit `uv.lock` in the same change.

## Quickstart

Verify that your installation can import `wax`, run core unit tests, and pass documentation validation:

```powershell
python -c "import wax; print(wax.__version__)"
python -m pytest -q tests/documentation/test_documentation.py
python -B .claude/skills/manage-docs/scripts/validate_docs.py --repo-root .
```

## Concepts and Options

Install optional dependency groups (`extras`) only when your chosen workflow requires them:

| Extra | Command | Installed packages | Required by |
| --- | --- | --- | --- |
| `dev` | `pip install -e ".[dev]"` | `pytest`, `pytest-cov`, `ruff` | Testing and linting |
| `models-boosting` | `pip install -e ".[models-boosting]"` | `xgboost`, `lightgbm`, `catboost` | Boosting regressors and `catboost_ensemble` |
| `models-tabpfn` | `pip install -e ".[models-tabpfn]"` | `tabpfn-client` | Remote TabPFN regression adapters |
| `materials-representations` | `pip install -e ".[materials-representations]"` | `pymatgen`, `matminer`, `sentence-transformers`, `transformers` | OFM and text-embedding representations |
| `ood-tools` | `pip install -e ".[ood-tools]"` | `pyarrow`, `PyYAML` | Parquet/bundle I/O in OOD split generation |
| `hea-tools` | `pip install -e ".[hea-tools]"` | `pymatgen` | HEA composition/structure utilities |
| `reproduction` | `pip install -e ".[reproduction]"` | `PyYAML`, `Pillow`, `python-docx` | Publication figure reproduction |
| `explorer` | `pip install -e ".[explorer]"` | `duckdb`, `fastapi`, `PyYAML`, `uvicorn` | Interactive result explorer |

Sync `dev`, `reproduction`, `hea-tools`, `ood-tools`, and `models-tabpfn`
together to run the complete local test suite; the remaining extras are needed
only by their own workflows.

## API and CLI Reference

Combine multiple extras in a single install command using comma-separated names inside brackets:

```powershell
python -m pip install -e ".[dev,ood-tools,reproduction]"
```

Always invoke repository scripts as modules from the repository root (`python -B -m ...`) so `src/` and `scripts/` resolve consistently without modifying `PYTHONPATH`.

## Inputs, Configuration, and Outputs

Runtime credentials and workspace settings must be supplied via environment variables rather than committed into YAML configs:

| Variable | Purpose | Required by |
| --- | --- | --- |
| `TABPFN_API_KEY` or `PRIORLABS_API_KEY` | Authentication token for remote TabPFN inference | `tabpfn_api_2_5`, `tabpfn_numeric`, `tabpfn_text` |
| `OPENAI_API_KEY` | API key for OpenAI-compatible LLM endpoints (configurable via `api_key_env`) | `FewShotRegressor` (`mock=False`) |
| `OPENAI_BASE_URL` | Fallback base URL when `llm.api_base` is `null` | `FewShotRegressor` (`mock=False`) |

## End-to-End Workflows

### Dedicated representation environment

If you keep `matminer`, `pymatgen`, `sentence-transformers`, and `transformers` isolated in a separate Conda environment (for example `llm`), invoke module commands and tests directly with that interpreter:

```powershell
$llm = "C:\Users\HK\miniconda3\envs\llm\python.exe"
& $llm -m pytest -q tests/data_processing/test_representations.py
```

### Full checkout verification

```powershell
python -m pytest -q
python -m ruff check src scripts tests
python -B .claude/skills/manage-docs/scripts/validate_docs.py --repo-root .
```

## Troubleshooting

- **`ModuleNotFoundError: No module named 'wax'`**: Install the editable package from the repository root (`python -m pip install -e ".[dev]"`), or ensure commands run from the repository root where `pyproject.toml` configures `pythonpath`.
- **`uv lock --check` reports the lockfile is out of date**: `pyproject.toml`
  gained dependencies, extras, or wheel-package changes. Run `uv lock` (without
  `--upgrade`) and commit both files together.
- **`torch.cuda.is_available()` is `False` on Windows**: The lock pins
  `torch==2.13.0+cu130`, which needs a driver supporting CUDA 13.0
  (`nvidia-smi` reports the UMD version). Re-run `uv sync` inside the repository;
  a manual `pip install torch` in that environment replaces the CUDA wheel with
  the CPU-only PyPI build.
- **Missing optional backend errors (`xgboost`, `catboost`, `matminer`, `tabpfn_client`)**: Install the matching extra listed in the table above rather than altering core requirements.
- **CUDA unavailable for Sinkhorn OT or PyTorch models**: Pass `device="cpu"` to `WaxPipeline` or set `device: cpu` in [configs/wax.yaml](../../configs/wax.yaml). Exact OT (`solver="exact"`) runs on CPU by default.

## Related Documentation

- [Usage index](README.md)
- [WaX and U-WaX analysis](wax_analysis.md)
- [Documentation index](../README.md)
- [Repository layout](../development/repository_layout.md)

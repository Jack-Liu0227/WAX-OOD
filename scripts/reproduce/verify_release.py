"""Install and reproduce the public release in a fresh virtual environment."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import venv
from pathlib import Path

from scripts._shared.io import atomic_json, sha256

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    base = ROOT / "output/release_check"
    base.mkdir(parents=True, exist_ok=True)
    report = base / "validation_report.json"
    atomic_json(report, {"status": "running"})
    environment = {
        k: v
        for k, v in os.environ.items()
        if k
        not in {
            "PYTHONPATH",
            "PYTHONHOME",
            "R_PROFILE",
            "R_PROFILE_USER",
            "R_ENVIRON",
            "R_ENVIRON_USER",
            "R_LIBS",
            "R_LIBS_USER",
        }
    }
    environment.update(
        PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1", LC_ALL="C", LANG="C"
    )
    try:
        with tempfile.TemporaryDirectory(prefix=".workspace-", dir=base) as temporary:
            workspace = Path(temporary)
            for group in ("src", "scripts", "configs", "requirements", "docs/reproduction"):
                for source in sorted((ROOT / group).rglob("*")):
                    if (
                        source.is_file()
                        and "__pycache__" not in source.parts
                        and source.suffix != ".pyc"
                    ):
                        target = workspace / source.relative_to(ROOT)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(source, target)
            for name in ("pyproject.toml", "README.md"):
                shutil.copy2(ROOT / name, workspace / name)
            release = workspace / "Model_Results/releases"
            release.mkdir(parents=True)
            for name in (
                "model_results_v1.zip",
                "model_results_v1.sha256",
                "model_results_support_v1.zip",
                "model_results_support_v1.sha256",
            ):
                shutil.copy2(ROOT / "Model_Results/releases" / name, release / name)
            for name in (
                "OOD",
                "datasets",
                "models",
                "manuscript",
                "archive",
                "output",
                "Model_Results/v1",
            ):
                if (workspace / name).exists():
                    raise ValueError(f"Unexpected pre-existing private input/output: {name}")
            if sorted(p.name for p in (workspace / "src").iterdir() if p.is_dir()) != ["wax"]:
                raise ValueError("Release contains a retired source package")
            environment["R_LIBS_USER"] = str(workspace / "empty-r-library")
            venv.EnvBuilder(with_pip=True, system_site_packages=False).create(workspace / ".venv")
            python = (
                workspace / ".venv/Scripts/python.exe"
                if os.name == "nt"
                else workspace / ".venv/bin/python"
            )
            uv = shutil.which("uv")
            install = (
                [uv, "pip", "install", "--python", str(python)]
                if uv
                else [str(python), "-m", "pip", "install"]
            )
            install += [
                "-r",
                "requirements/reproduction.txt",
                "-e",
                ".[dev,reproduction,ood-tools]",
            ]
            with (base / "execution.log").open("w", encoding="utf-8") as log:

                def run(command):
                    log.write("COMMAND " + repr(command) + "\n")
                    log.flush()
                    subprocess.run(
                        command,
                        cwd=workspace,
                        env=environment,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )

                print("Installing in a fresh virtual environment", flush=True)
                run(install)
                run([str(python), "-B", "-m", "scripts.reproduce.data"])
                forbidden = [
                    str(ROOT),
                    str(ROOT.parent / "BERT_ML"),
                    str(ROOT.parent / "fewshot-guided"),
                ]
                guard = """from pathlib import Path
import json, runpy, sys
workspace=Path(__file__).resolve().parent
forbidden=[Path(v).resolve() for v in FORBIDDEN]
denied=[]
def audit(event,args):
    if event=='open' and args and isinstance(args[0],(str,bytes)):
        path=Path(args[0]).resolve()
        if not path.is_relative_to(workspace) and any(path.is_relative_to(root) for root in forbidden):
            denied.append(str(path))
            raise RuntimeError('Read outside the public workspace: '+str(path))
sys.addaudithook(audit)
import wax
if not Path(wax.__file__).resolve().is_relative_to(workspace):
    raise RuntimeError('Imported original library')
sys.argv=['scripts.reproduce.paper']
try:
    runpy.run_module('scripts.reproduce.paper',run_name='__main__')
except SystemExit as error:
    if error.code not in (0,None): raise
(workspace/'guard.json').write_text(json.dumps({'denied_attempts':denied,'package_in_workspace':True,'system_site_packages':False}),encoding='utf-8')
""".replace("FORBIDDEN", repr(forbidden))
                script = workspace / "_guard.py"
                script.write_text(guard, encoding="utf-8")
                print("Reproducing all figures from the public ZIP", flush=True)
                run([str(python), "-B", str(script)])
                run([str(python), "-m", "pip", "freeze"])
            result = json.loads(
                (workspace / "output/reproduction/validation_report.json").read_text(
                    encoding="utf-8"
                )
            )
            if (
                result["status"] != "pass"
                or len(result["figures"]) != 25
                or len(result.get("variant_pngs", [])) != 4
            ):
                raise ValueError("Incomplete release reproduction")
            atomic_json(base / "figure_validation.json", result)
            payload = {
                "status": "pass",
                "figures": 25,
                "csv_tables": sum(len(r["tables"]) for r in result["figures"]),
                "variant_pngs": len(result["variant_pngs"]),
                "fresh_virtual_environment": True,
                "guard": json.loads((workspace / "guard.json").read_text()),
                "release_zip_sha256": sha256(release / "model_results_v1.zip"),
                "support_zip_sha256": sha256(release / "model_results_support_v1.zip"),
                "subprocess_scope": "R receives released CSV and staging output paths. Its inherited startup/library paths are cleared. Python audit hooks do not provide OS isolation for R.",
                "log": "output/release_check/execution.log",
            }
            atomic_json(report, payload)
            print(json.dumps(payload))
    except Exception as error:
        atomic_json(
            report,
            {
                "status": "fail",
                "error": f"{type(error).__name__}: {error}",
                "log": "output/release_check/execution.log",
            },
        )
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

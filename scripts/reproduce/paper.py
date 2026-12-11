from __future__ import annotations

import argparse
import json
import runpy
import shutil
import tempfile
from pathlib import Path

import yaml

from scripts._shared.contracts import InputBundle
from scripts._shared.io import atomic_json
from scripts._shared.parallel import DEFAULT_JOBS, add_jobs_argument
from scripts.analysis.paper import ROOT, PaperAnalysis
from scripts.reproduce._pipeline import reproduce, validate_png


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/paper.yaml")
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", nargs="+")
    parser.add_argument("--verify-inputs", action="store_true")
    parser.add_argument(
        "--skip-variants",
        action="store_true",
        help="Omit the complete S20 pages and the additional protocol figure",
    )
    parser.add_argument(
        "--resample-taskwise",
        action="store_true",
        help="Diagnostic: fresh R resampling instead of exact replay of published draws",
    )
    add_jobs_argument(parser, default=DEFAULT_JOBS)
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    if config.get("schema_version") != 2:
        parser.error("Unsupported reproduction configuration schema")
    figures = args.figures or config["figures"]
    if set(figures).difference(config["figures"]):
        parser.error("Requested figure is absent from the publication registry")
    bundle = InputBundle(args.inputs or ROOT / config["inputs"])
    if args.verify_inputs:
        print(json.dumps(bundle.verify()))
        return 0
    output = (args.output or ROOT / config["output"]).resolve()
    final_output = output
    if output == ROOT or (
        not output.is_relative_to(ROOT / "output")
        and any(
            output == (ROOT / n).resolve() or output.is_relative_to((ROOT / n).resolve())
            for n in (
                "OOD",
                "models",
                "datasets",
                "manuscript",
                "Model_Results",
                "archive",
                "src",
                "scripts",
                "configs",
            )
        )
    ):
        raise ValueError("Reproduction output overlaps protected inputs or source code")
    output.parent.mkdir(parents=True, exist_ok=True)
    workspace = tempfile.TemporaryDirectory(prefix=".reproduction-", dir=output.parent)
    output = Path(workspace.name)
    adapter = PaperAnalysis(bundle, config, output, resample_taskwise=args.resample_taskwise)
    try:
        result = reproduce(
            bundle=bundle,
            figures=figures,
            output=output,
            renderers={
                figure: ROOT / "scripts/plotting/figures" / config["registry"][figure]["renderer"]
                for figure in figures
            },
            configurations={
                figure: ROOT / config.get("figures_dir", "configs/figures") / f"{figure}.yaml"
                for figure in figures
            },
            derive=adapter,
            table_specs={figure: config["registry"][figure]["tables"] for figure in figures},
            dpi=config["dpi"],
            jobs=args.jobs,
        )
    except Exception as error:
        atomic_json(
            final_output.parent / (final_output.name + ".failure.json"),
            {"status": "fail", "error": f"{type(error).__name__}: {error}"},
        )
        workspace.cleanup()
        raise
    if "Figure_S20" in figures and config.get("include_s20_variants") and (not args.skip_variants):
        result["status"] = "running"
        atomic_json(output / "validation_report.json", result)
        try:
            caption_src = ROOT / "docs/reproduction/Figure_S20_caption.md"
            if caption_src.exists():
                shutil.copy2(caption_src, output / "Figure_S20/caption.md")
            print("Rendering complete S20 pages and the additional protocol figure", flush=True)
            directory = output / "Figure_S20/complete"
            directory.mkdir(parents=True, exist_ok=True)
            shutil.copy2(
                ROOT / "scripts/plotting/variants/complete_s20.py", directory / "render.py"
            )
            namespace = runpy.run_path(str(directory / "render.py"))
            paths = namespace["render"](output_dir=directory, dpi=config["dpi"])
            protocol = runpy.run_path(
                str(ROOT / "scripts/plotting/variants/protocol_robustness.py")
            )
            path = protocol["render"](
                output=output / "Figure_S20/protocol_robustness.png",
                dpi=config["dpi"],
                data_path=bundle.path("support/protocol_robustness/S7_source_data_with_PanelD.csv"),
            )
            paths.append(path)
            records = [
                dict(validate_png(path, config["dpi"]), path=path.relative_to(output).as_posix())
                for path in paths
            ]
            atomic_json(
                output / "Figure_S20/variant_manifest.json", {"status": "pass", "files": records}
            )
            result["status"] = "pass"
            result["variant_pngs"] = records
            manifest_path = output / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["variant_pngs"] = records
            atomic_json(manifest_path, manifest)
            atomic_json(output / "validation_report.json", result)
        except Exception as error:
            result.update(
                status="fail", error=f"Variant rendering failed: {type(error).__name__}: {error}"
            )
            atomic_json(output / "validation_report.json", result)
            atomic_json(
                output / "manifest.json",
                {"schema_version": 1, "status": "fail", "error": result["error"]},
            )
            atomic_json(final_output.parent / (final_output.name + ".failure.json"), result)
            workspace.cleanup()
            raise
    final_output.mkdir(parents=True, exist_ok=True)
    for source in sorted(output.iterdir()):
        target = final_output / source.name
        if target.exists():
            old = final_output.parent / ("." + final_output.name + "-previous")
            old.mkdir(exist_ok=True)
            previous = old / target.name
            index = 1
            while previous.exists():
                previous = old / (target.name + "." + str(index))
                index += 1
            previous.resolve().relative_to(old.resolve())
            target.replace(previous)
        source.replace(target)
    workspace.cleanup()
    print(
        json.dumps(
            {"status": result["status"], "figures": len(figures), "output": str(final_output)}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

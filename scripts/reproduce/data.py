from __future__ import annotations

import argparse
import os
import shutil
import zipfile
from pathlib import Path, PurePosixPath

from scripts._shared.contracts import InputBundle
from scripts._shared.io import sha256

ROOT = Path(__file__).resolve().parents[2]


def package(root: Path) -> Path:
    source = root / "v1"
    InputBundle(source).verify()
    target = root / "releases/model_results_v1.zip"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(
        temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9
    ) as archive:
        for path in sorted(source.rglob("*")):
            if path.is_file():
                info = zipfile.ZipInfo(
                    "v1/" + path.relative_to(source).as_posix(), date_time=(1980, 1, 1, 0, 0, 0)
                )
                info.compress_type = zipfile.ZIP_DEFLATED
                with path.open("rb") as reader, archive.open(info, "w", force_zip64=True) as writer:
                    shutil.copyfileobj(reader, writer, length=1024 * 1024)
    os.replace(temporary, target)
    target.with_suffix(".sha256").write_text(f"{sha256(target)}  {target.name}\n", encoding="ascii")
    print(f"Packaged {target.stat().st_size / 2**20:.1f} MiB: {target}")
    return target


def extract(root: Path) -> None:
    source = root / "releases/model_results_v1.zip"
    expected = source.with_suffix(".sha256").read_text(encoding="ascii").split()[0]
    if sha256(source) != expected:
        raise ValueError("Input release ZIP checksum mismatch")
    if (root / "v1").exists():
        InputBundle(root / "v1").verify()
        print("Existing v1 package verified; no files overwritten")
        return
    with zipfile.ZipFile(source) as archive:
        seen = set()
        for entry in archive.infolist():
            relative = PurePosixPath(entry.filename)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or (not relative.parts)
                or (relative.parts[0] != "v1")
                or ("\\" in entry.filename)
                or (entry.filename in seen)
            ):
                raise ValueError(f"Unsafe or duplicate ZIP entry: {entry.filename}")
            seen.add(entry.filename)
        archive.extractall(root)
    print(InputBundle(root / "v1").verify())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "Model_Results")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--package", action="store_true", help="Maintainer: create deterministic ZIP"
    )
    actions.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.package:
        package(args.root.resolve())
    elif args.verify:
        print(InputBundle(args.root / "v1").verify())
    else:
        extract(args.root.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

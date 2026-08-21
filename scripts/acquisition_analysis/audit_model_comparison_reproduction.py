from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd


KEYS = ["task_id", "model_name", "policy", "round", "budget_anchor"]
VALUES = ["mean_actual_budget_fraction", "mean_relative_mae"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_reproduction(
    reference: str | Path,
    candidate: str | Path,
    *,
    tolerance: float = 1e-6,
) -> dict[str, object]:
    reference_path = Path(reference).resolve()
    candidate_path = Path(candidate).resolve()
    old = pd.read_csv(reference_path)
    new = pd.read_csv(candidate_path)
    if "evaluation_split" in new:
        new = new[new["evaluation_split"].eq("ood_evaluation")].copy()
    required = set(KEYS + VALUES)
    for label, frame in (("reference", old), ("candidate", new)):
        missing = sorted(required.difference(frame.columns))
        if missing:
            raise ValueError(f"{label} trajectory source is missing columns: {missing}")
        if frame.duplicated(KEYS).any():
            raise ValueError(f"{label} trajectory source contains duplicate keys")
    merged = old[KEYS + VALUES].merge(
        new[KEYS + VALUES],
        on=KEYS,
        how="outer",
        suffixes=("_reference", "_candidate"),
        indicator=True,
        validate="one_to_one",
    )
    key_match = bool(merged["_merge"].eq("both").all())
    differences: dict[str, float] = {}
    if key_match:
        for value in VALUES:
            differences[value] = float(
                np.max(
                    np.abs(
                        merged[f"{value}_reference"].to_numpy(dtype=float)
                        - merged[f"{value}_candidate"].to_numpy(dtype=float)
                    )
                )
            )
    passed = key_match and all(value <= tolerance for value in differences.values())
    return {
        "status": "passed" if passed else "failed",
        "tolerance": tolerance,
        "reference_path": str(reference_path),
        "candidate_path": str(candidate_path),
        "reference_sha256": _sha256(reference_path),
        "candidate_sha256": _sha256(candidate_path),
        "reference_rows": len(old),
        "candidate_ood_rows": len(new),
        "key_match": key_match,
        "max_absolute_differences": differences,
        "reference_only_rows": int(merged["_merge"].eq("left_only").sum()),
        "candidate_only_rows": int(merged["_merge"].eq("right_only").sum()),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare rebuilt OOD acquisition trajectories with the retained reference."
    )
    parser.add_argument("--reference", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = audit_reproduction(
        args.reference,
        args.candidate,
        tolerance=args.tolerance,
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(result, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    temporary.replace(output)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())

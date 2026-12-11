"""Resume an unchanged campaign with an explicitly recorded solver evaluation retry."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sqlite3
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from campaign import calibration
from scripts._shared.io import atomic_json, json_ready, sha256
from scripts.campaign import run as campaign_run

_ORIGINAL_RUN = campaign_run._run_and_encode
ADJUSTMENT = (
    "Only unsuccessful bounded OOF Huber scale fits with status=0 are retried from the "
    "original initial point with a larger max_nfev. Objective, observations, bounds, loss, "
    "seeds, finite-difference method and convergence tolerances are unchanged. "
    "Successful original fits and committed checkpoint rows are unchanged."
)


def _solution_record(solution: Any) -> dict[str, Any]:
    return {
        "success": bool(solution.success), "status": int(solution.status),
        "message": str(solution.message), "nfev": int(solution.nfev),
        "cost": float(solution.cost), "optimality": float(solution.optimality),
        "x": np.asarray(solution.x).tolist(),
    }


@contextmanager
def severity_solver_recovery(
    max_nfev: int, *, event_sink: Callable[[dict[str, Any]], None] | None = None,
) -> Iterator[list[dict[str, Any]]]:
    """Intercept only the existing bounded log-scale fit in this worker process."""
    if type(max_nfev) is not int or max_nfev <= 200:
        raise ValueError("The recovery evaluation budget must be an integer above 200")
    original = calibration.least_squares
    events: list[dict[str, Any]] = []
    scale_calls = 0

    def solve(fun: Callable, *args: Any, **kwargs: Any) -> Any:
        nonlocal scale_calls
        is_scale = (
            getattr(fun, "__qualname__", "")
            == "_fit_scale_slope.<locals>._scale_residual"
            and Path(fun.__code__.co_filename).resolve() == Path(calibration.__file__).resolve()
            and kwargs.get("loss") == "huber" and kwargs.get("max_nfev") is None
        )
        if is_scale:
            scale_calls += 1
        initial = original(fun, *args, **kwargs)
        if not is_scale or initial.success or initial.status != 0:
            return initial
        recovered = original(fun, *args, **{**kwargs, "max_nfev": max_nfev})
        variables = dict(zip(fun.__code__.co_freevars,
                             (cell.cell_contents for cell in fun.__closure__), strict=True))
        event = json_ready({
            "schema_version": 1, "solver_call_index": scale_calls,
            "status": "recovered" if recovered.success else "exhausted",
            "original": _solution_record(initial), "retry": _solution_record(recovered),
            "retry_max_nfev": max_nfev, "x0": kwargs["x0"], "bounds": kwargs["bounds"],
            "loss": "huber", "r_mag": variables["r_mag"],
            "log_ratio": variables["log_ratio"], "prior_weight": variables["prior_weight"],
        })
        events.append(event)
        if event_sink is not None:
            event_sink(event)
        return recovered

    calibration.least_squares = solve
    try:
        yield events
    finally:
        calibration.least_squares = original


def run_with_recovery(
    run_key: str, data: Any, initial: Any, *, recovery_dir: str,
    recovery_fingerprint: str, base_fingerprint: str, max_nfev: int, **arguments: Any,
) -> tuple:
    """Use one event filename per run and scale call so workers never share a writer."""
    def record(event: dict[str, Any]) -> None:
        identity = json.dumps([json.loads(run_key), event["solver_call_index"]], sort_keys=True)
        name = hashlib.sha256(identity.encode()).hexdigest() + ".json"
        atomic_json(Path(recovery_dir) / "events" / name, {
            **event, "run_key": json.loads(run_key),
            "base_execution_fingerprint": base_fingerprint,
            "recovery_fingerprint": recovery_fingerprint,
        })
        print(f"[solver-recovery] {run_key} fit={event['solver_call_index']} "
              f"original_nfev={event['original']['nfev']} retry_nfev={event['retry']['nfev']} "
              f"status={event['status']}", flush=True)

    with severity_solver_recovery(max_nfev, event_sink=record):
        return _ORIGINAL_RUN(run_key, data, initial, **arguments)


def prepare_recovery(delta: Path, max_nfev: int) -> dict[str, Any]:
    provenance = json.loads((delta / "provenance.json").read_text(encoding="utf-8"))
    with sqlite3.connect((delta / "data/campaign.sqlite").resolve().as_uri() + "?mode=ro",
                         uri=True) as connection:
        base = connection.execute("SELECT fingerprint FROM metadata").fetchone()[0]
        keys = sorted(row[0] for row in connection.execute("SELECT run_key FROM runs"))
    if base != provenance["fingerprint"]:
        raise ValueError("Recovery checkpoint and original execution provenance disagree")
    identity = {
        "base_execution_fingerprint": base, "adapter_sha256": sha256(Path(__file__)),
        "retry_max_nfev": max_nfev, "adjustment": ADJUSTMENT,
    }
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    root = delta / "execution_recovery"
    path = root / "manifest.json"
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["identity"] != identity or previous["fingerprint"] != fingerprint:
            raise ValueError("Existing recovery identity differs; preserve it for explicit review")
        if sha256(root / "recovery_adapter.py") != identity["adapter_sha256"]:
            raise ValueError("The recorded recovery adapter snapshot changed")
        return previous
    root.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__), root / "recovery_adapter.py")
    record = {
        "schema_version": 1, "status": "running", "fingerprint": fingerprint,
        "identity": identity, "created_utc": datetime.now(timezone.utc).isoformat(),
        "preserved_committed_runs": len(keys),
        "preserved_run_keys_sha256": hashlib.sha256(json.dumps(keys).encode()).hexdigest(),
    }
    atomic_json(path, record)
    return record


def finalize_recovery(delta: Path) -> dict[str, Any]:
    root = delta / "execution_recovery"
    record = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    raw_path = delta / "manifest.json"
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    if (raw.get("status") != "complete" or raw.get("finished_runs") != raw.get("expected_runs")
            or raw["fingerprint"] != record["identity"]["base_execution_fingerprint"]):
        raise ValueError("Solver recovery requires the completed, unchanged raw execution")
    with sqlite3.connect((delta / "data/campaign.sqlite").resolve().as_uri() + "?mode=ro",
                         uri=True) as connection:
        committed = {row[0] for row in connection.execute("SELECT run_key FROM runs")}
    recovered: dict[str, int] = {}
    for path in sorted((root / "events").glob("*.json")):
        event = json.loads(path.read_text(encoding="utf-8"))
        key = json.dumps(event["run_key"])
        if (key not in committed or event["recovery_fingerprint"] != record["fingerprint"]
                or event["base_execution_fingerprint"] != raw["fingerprint"]
                or event["status"] != "recovered" or not event["retry"]["success"]
                or event["original"]["status"] != 0 or event["original"]["success"]):
            raise ValueError(f"Unresolved or mismatched solver recovery event: {path}")
        recovered[key] = recovered.get(key, 0) + 1
    record.update({
        "status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
        "committed_runs": len(committed), "recovered_fits": sum(recovered.values()),
        "recovered_runs": [{"run_key": json.loads(key), "fits": value}
                           for key, value in sorted(recovered.items())],
        "artifacts_sha256": {path.relative_to(root).as_posix(): sha256(path)
                             for path in sorted(root.rglob("*"))
                             if path.is_file() and path.name != "manifest.json"},
    })
    atomic_json(root / "manifest.json", record)
    raw["execution_recovery"] = {
        "manifest": "execution_recovery/manifest.json", "fingerprint": record["fingerprint"],
        "recovered_runs": len(recovered), "recovered_fits": record["recovered_fits"],
        "adjustment": ADJUSTMENT,
    }
    raw["artifacts_sha256"].update({path.relative_to(delta).as_posix(): sha256(path)
                                     for path in sorted(root.rglob("*")) if path.is_file()})
    atomic_json(raw_path, raw)
    return record


def read_recovery(delta: Path, manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Verify the auxiliary execution ledger before consuming a recovered result bundle."""
    summary = manifest.get("execution_recovery")
    if summary is None:
        return None
    if summary.get("manifest") != "execution_recovery/manifest.json":
        raise ValueError("Unexpected solver recovery manifest location")
    root = delta / "execution_recovery"
    path = root / "manifest.json"
    expected = manifest.get("artifacts_sha256", {}).get(summary["manifest"])
    if sha256(path) != expected:
        raise ValueError("Solver recovery manifest differs from its completed source bundle")
    record = json.loads(path.read_text(encoding="utf-8"))
    identity = record["identity"]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    provenance = json.loads((delta / "provenance.json").read_text(encoding="utf-8"))
    if (record.get("status") != "complete" or record["fingerprint"] != fingerprint
            or fingerprint != summary["fingerprint"]
            or identity["base_execution_fingerprint"] != provenance["fingerprint"]
            or identity["adapter_sha256"] != sha256(root / "recovery_adapter.py")):
        raise ValueError("Solver recovery identity or source snapshot is inconsistent")
    for name, expected_hash in record["artifacts_sha256"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or sha256(root / name) != expected_hash:
            raise ValueError(f"Solver recovery artifact changed: {name}")
    counts: dict[tuple, int] = {}
    for name in record["artifacts_sha256"]:
        if not name.startswith("events/"):
            continue
        event = json.loads((root / name).read_text(encoding="utf-8"))
        if (event["recovery_fingerprint"] != fingerprint or event["status"] != "recovered"
                or event["base_execution_fingerprint"] != provenance["fingerprint"]
                or event["original"]["status"] != 0 or event["original"]["success"]
                or not event["retry"]["success"]):
            raise ValueError("Solver recovery contains an unresolved or mismatched event")
        key = tuple(event["run_key"])
        counts[key] = counts.get(key, 0) + 1
    declared = {tuple(item["run_key"]): item["fits"] for item in record["recovered_runs"]}
    if (len(declared) != len(record["recovered_runs"]) or counts != declared
            or sum(counts.values()) != summary["recovered_fits"]
            or len(counts) != summary["recovered_runs"]):
        raise ValueError("Solver recovery run summary differs from its individual fit events")
    return {
        "fingerprint": fingerprint, "manifest_sha256": sha256(path), "identity": identity,
        "recovered_runs": record["recovered_runs"], "recovered_fits": sum(counts.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--solver-max-nfev", required=True, type=int)
    args, forwarded = parser.parse_known_args()
    if args.solver_max_nfev <= 200:
        raise ValueError("The recovery evaluation budget must exceed the default 200")
    if "--output" not in forwarded:
        raise ValueError("Recovery requires the original checkpoint's explicit --output")
    delta = Path(forwarded[forwarded.index("--output") + 1]).resolve()
    record = prepare_recovery(delta, args.solver_max_nfev)
    from scripts.reproduce._campaign_solver_recovery import run_with_recovery as worker

    previous, previous_argv = campaign_run._run_and_encode, sys.argv
    campaign_run._run_and_encode = partial(
        worker, recovery_dir=str(delta / "execution_recovery"),
        recovery_fingerprint=record["fingerprint"],
        base_fingerprint=record["identity"]["base_execution_fingerprint"],
        max_nfev=args.solver_max_nfev,
    )
    try:
        sys.argv = [sys.argv[0], *forwarded]
        campaign_run.main()
        finalized = finalize_recovery(delta)
        print(f"Recorded {finalized['recovered_fits']} recovered fits in "
              f"{len(finalized['recovered_runs'])} committed runs.", flush=True)
    finally:
        campaign_run._run_and_encode, sys.argv = previous, previous_argv


if __name__ == "__main__":
    main()

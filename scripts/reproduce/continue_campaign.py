"""Continue the calibrated campaign, then merge, compare, and update its manuscript."""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from scripts._shared.io import atomic_json

REPOSITORY = Path(__file__).resolve().parents[2]


@contextmanager
def supervisor_lock(directory: Path) -> Iterator[None]:
    """Hold an OS lock for the full supervisor lifetime, including postprocessing."""
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "supervisor.lock").open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another supervisor owns this continuation directory") from error
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another supervisor owns this continuation directory") from error
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def checkpoint_count(directory: Path) -> int:
    """Read only committed runs; never change the checkpoint or its identity."""
    database = directory / "data/campaign.sqlite"
    if not database.is_file():
        return 0
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0])


def memory_failure(log_path: Path) -> bool:
    """Limit retries to explicit allocation failures, preserving other errors."""
    with log_path.open("rb") as stream:
        stream.seek(max(0, log_path.stat().st_size - 32768))
        tail = stream.read().decode("utf-8", errors="replace").lower()
    return any(message in tail for message in (
        "bad allocation", "memoryerror", "unable to allocate", "out of memory",
        "terminatedworkererror",
    ))


def continue_campaign(args: argparse.Namespace) -> None:
    if args.jobs < 1 or args.postprocess_jobs < 1:
        raise ValueError("Worker counts must be positive")
    state_dir = args.state_dir.resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    delta = args.delta.resolve()
    state_path = state_dir / "status.json"
    prior = json.loads(state_path.read_text(encoding="utf-8")) if state_path.is_file() else {}
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(REPOSITORY / "src"), str(REPOSITORY)))
    state: dict = {
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "supervisor_pid": os.getpid(),
        "checkpoint": str(delta / "data/campaign.sqlite"),
        "stages": prior.get("stages", []),
    }
    if args.solver_max_nfev is not None:
        if args.solver_max_nfev <= 200:
            raise ValueError("The solver recovery evaluation budget must exceed 200")
        state["solver_recovery"] = {
            "retry_max_nfev": args.solver_max_nfev,
            "manifest": str(delta / "execution_recovery/manifest.json"),
        }
    attempt = len(state["stages"])

    def execute(stage: str, module: str, arguments: list[str], workers: int) -> int:
        nonlocal attempt
        attempt += 1
        log = state_dir / f"{stage}_{attempt}.log"
        command = [sys.executable, "-B", "-m", module, *arguments]
        record = {
            "stage": stage,
            "command": command,
            "log": str(log),
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "status": "running",
        }
        state["stages"].append(record)
        state["stage"] = stage
        local_env = {**env, "LOKY_MAX_CPU_COUNT": str(workers)}
        print("+", " ".join(command), flush=True)
        with log.open("xb") as stream:
            process = subprocess.Popen(
                command, cwd=REPOSITORY, env=local_env,
                stdout=stream, stderr=subprocess.STDOUT,
            )
            record["pid"] = process.pid
            while process.poll() is None:
                state["updated_utc"] = datetime.now(timezone.utc).isoformat()
                state["committed_runs"] = checkpoint_count(delta)
                atomic_json(state_path, state)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        record["exit_code"] = process.returncode
        record["status"] = "complete" if process.returncode == 0 else "failed"
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        state["committed_runs"] = checkpoint_count(delta)
        atomic_json(state_path, state)
        return int(process.returncode)

    try:
        workers = args.jobs
        while True:
            run_args = [
                "--config", str(args.config),
                "--policies", "set_ry", "set_ry_bidir", "set_sa_bo",
                "--output", str(args.delta), "--resume", "--jobs", str(workers),
            ]
            module = "scripts.campaign.run"
            if args.solver_max_nfev is not None:
                module = "scripts.reproduce._campaign_solver_recovery"
                run_args.extend(["--solver-max-nfev", str(args.solver_max_nfev)])
            code = execute("campaign", module, run_args, workers)
            if code == 0:
                break
            log_path = Path(state["stages"][-1]["log"])
            if workers == 1 or not memory_failure(log_path):
                raise RuntimeError(f"Campaign failed with exit code {code}; see {log_path}")
            workers = max(1, workers // 2)
            state["retry_reason"] = "allocation failure; resume committed runs with fewer workers"
            print(f"Allocation failed. Resuming with {workers} workers.", flush=True)

        post_jobs = args.postprocess_jobs
        update_args = [
            "--config", str(args.config), "--figures-only",
            "--extra-delta", str(args.grid_delta), str(args.delta),
            "--jobs", str(post_jobs),
        ]
        if execute("merge_and_figures", "scripts.reproduce.update_campaign", update_args,
                   post_jobs):
            raise RuntimeError("Merge or figure generation failed; see the stage log")
        compare_args = ["--campaign", str(args.campaign)]
        if execute("comparison", "scripts.campaign.compare_calibration", compare_args, 1):
            raise RuntimeError("Calibration comparison failed; see the stage log")
        if args.manuscript is not None:
            manuscript_args = [
                "--campaign", str(args.campaign), "--manuscript", str(args.manuscript),
            ]
            if execute("manuscript", "scripts.reproduce.update_campaign_manuscript",
                       manuscript_args, 1):
                raise RuntimeError("Manuscript update failed; see the stage log")
        state["status"] = "complete"
    except BaseException as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        state["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(state_path, state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/campaign/matrix.yaml"))
    parser.add_argument("--delta", type=Path, default=Path("output/campaign/_delta_oof_huber"))
    parser.add_argument("--grid-delta", type=Path,
                        default=Path("output/campaign/_delta_set_ry_grid"))
    parser.add_argument("--campaign", type=Path,
                        default=Path("output/campaign/strategy_comparison"))
    parser.add_argument("--state-dir", type=Path,
                        default=Path("output/campaign/_continuation"))
    parser.add_argument("--jobs", type=int, default=12)
    parser.add_argument("--postprocess-jobs", type=int, default=4)
    parser.add_argument("--solver-max-nfev", type=int,
                        help="Retry exhausted OOF Huber scale fits with recorded provenance")
    parser.add_argument("--manuscript", type=Path)
    args = parser.parse_args()
    with supervisor_lock(args.state_dir.resolve()):
        continue_campaign(args)


if __name__ == "__main__":
    main()

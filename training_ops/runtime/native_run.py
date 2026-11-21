"""Launch one native RL run on this host and write the records the reader needs.

The reader (`training_ops/runtime/watch_native_rollouts.py`) accepts a run only
when `<run>/launcher/ops/manifest.json` and `process.json` agree on the run name
and output directory, the manifest command contains `rl @`, and the recorded
process is alive with the same start ticks. This launcher takes one exclusive
lock per run, refuses a duplicate start while the recorded process group has
live members, and writes the records. If the child exits before it starts
training, the launcher writes `result.json` and removes the process record only
when no live group members remain.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

RUN_PATTERN = r"[A-Za-z0-9_-]+"


def process(pid: int | str) -> dict | None:
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "state": fields[0], "pgid": int(fields[2]),
                "start_ticks": fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def group_members(pgid: int) -> list[dict]:
    members = []
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            item = process(path.name)
            if item and item["pgid"] == pgid:
                members.append(item)
    return members


def alive(state: dict) -> bool:
    """Return True when the recorded pid is alive and still the same process."""
    try:
        current = process(state["pid"])
        return bool(current and current["state"] != "Z"
                    and current["start_ticks"] == str(state["start_ticks"]))
    except (OSError, ValueError, KeyError, IndexError):
        return False


def start_ticks(pid: int) -> str:
    return process(pid)["start_ticks"]


def safe_path(value: str, what: str) -> Path:
    path = Path(value)
    if (
        not path.is_absolute()
        or path == Path("/")
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise SystemExit(f"{what} is unsafe: {value!r}")
    return path


def write_result(ops: Path, returncode: int, error: str) -> None:
    (ops / "result.json").write_text(
        json.dumps({"returncode": returncode, "error": error}) + "\n"
    )


def read_record(process_path: Path) -> dict | None:
    if not process_path.exists():
        return None
    try:
        state = json.loads(process_path.read_text())
    except ValueError:
        return None
    return state if isinstance(state, dict) else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", required=True, help="absolute output base directory")
    parser.add_argument("--run", required=True, help="run name")
    parser.add_argument("--config", required=True, help="absolute rl.toml path")
    parser.add_argument("--cwd", required=True, help="absolute launch working directory")
    parser.add_argument("--launch-argv", required=True, help="JSON array")
    args = parser.parse_args(argv)

    if not re.fullmatch(RUN_PATTERN, args.run):
        raise SystemExit(f"run name is unsafe: {args.run!r}")
    runs = safe_path(args.runs, "runs path")
    cwd = safe_path(args.cwd, "working directory")
    config = safe_path(args.config, "config path")
    try:
        launch = json.loads(args.launch_argv)
    except ValueError as error:
        raise SystemExit(f"launch argv is not JSON: {error}") from error
    if (
        not isinstance(launch, list)
        or not launch
        or not all(isinstance(arg, str) and arg for arg in launch)
    ):
        raise SystemExit("launch argv must be a non-empty list of strings")

    root = runs / args.run
    ops = root / "launcher" / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    process_path = ops / "process.json"

    # One lock per run, taken before the record check, so two launchers cannot
    # both pass the liveness check and spawn a child.
    lock_path = ops / "start.lock"
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"another start for run {args.run} is in progress", file=sys.stderr)
            return 2
        state = read_record(process_path)
        if state is not None and alive(state):
            print(
                f"run {args.run} is already running with pid {state['pid']}",
                file=sys.stderr,
            )
            return 2
        if state is not None and any(
            item["state"] != "Z" for item in group_members(int(state["pgid"]))
        ):
            print(
                f"run {args.run} still has live members in process group {state['pgid']}; "
                "start refused",
                file=sys.stderr,
            )
            return 2
        process_path.unlink(missing_ok=True)

        if not config.is_file():
            write_result(ops, 2, f"config is missing: {config}")
            print(f"config is missing: {config}", file=sys.stderr)
            return 2
        command = launch + [str(config)]
        log_path = root / "logs" / "launcher.out"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with log_path.open("ab") as log:
                child = subprocess.Popen(
                    command,
                    cwd=str(cwd),
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except OSError as error:
            write_result(ops, 2, f"cannot start launcher: {error}")
            print(f"cannot start launcher: {error}", file=sys.stderr)
            return 2

        state = {
            "pid": child.pid,
            "pgid": os.getpgid(child.pid),
            "start_ticks": start_ticks(child.pid),
            "started_at": time.time(),
            "run": args.run,
            "machine_id": Path("/etc/machine-id").read_text().strip(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        }
        manifest = {
            "run": args.run,
            "output_dir": str(root),
            "command": command,
        }
        (ops / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
        process_path.write_text(json.dumps(state, sort_keys=True) + "\n")

        # Recheck after publishing. Surviving workers still need this record.
        time.sleep(0.2)
        returncode = child.poll()
        if returncode is not None:
            if not any(item["state"] != "Z" for item in group_members(state["pgid"])):
                process_path.unlink(missing_ok=True)
            write_result(ops, returncode, "launcher exited before it started")
            print(
                f"launcher exited before it started with code {returncode}",
                file=sys.stderr,
            )
            return 1
        print(json.dumps({"run": args.run, "pid": child.pid, "output_dir": str(root)}))
        return 0
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


if __name__ == "__main__":
    sys.exit(main())

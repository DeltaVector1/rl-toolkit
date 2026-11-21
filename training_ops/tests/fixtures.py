"""Disposable run files and local process groups for operational tests."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from training_ops import probe
from training_ops.transport import probe_source


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def record_process(root, child, started_at=None):
    write_json(root / "launcher/ops/process.json", {
        "run": root.name, "pid": child.pid, "pgid": os.getpgid(child.pid),
        "start_ticks": probe.process(child.pid)["start_ticks"],
        "started_at": time.time() if started_at is None else started_at,
        **probe.identity(),
    })
    write_json(root / "launcher/ops/manifest.json", {
        "run": root.name, "output_dir": str(root),
        "command": ["rl", "@", str(root / "launcher/config/rl.toml")],
    })


@contextmanager
def running_run(command=None, started_at=None):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory) / "run1"
        child = subprocess.Popen(command or ["sleep", "120"], start_new_session=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            record_process(root, child, started_at)
            yield root, child
        finally:
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
            child.communicate(timeout=5)


def run_probe(action, **payload):
    result = subprocess.run([sys.executable, "-c", probe_source(),
                             json.dumps({"action": action, **payload})],
                            capture_output=True, text=True, timeout=15)
    value = json.loads(result.stdout)
    if result.returncode or not value.get("ok"):
        raise AssertionError(value)
    return value


def inventory(directory):
    return {
        "guard": {"blocked": ["blocked"]},
        "selection": {"active_node": "local"},
        "host": {"local": {
            "ssh_host": "fixture.invalid", "ssh_user": "tester", "ssh_port": 22,
            "ssh_identity_file": str(directory / "key"), "python": sys.executable,
            "runs_dir": str(directory / "runs"), "remote_repository": str(directory),
            **probe.identity(),
        }},
        "run": {"run1": {
            "trainer": {"host": "local", "root": str(directory / "runs/run1")},
            "policy": {"host": "local", "root": str(directory / "runs/run1"),
                       "api_url": "http://fixture.invalid/v1", "model": "policy"},
            "judge": {"host": "local", "root": str(directory / "runs"),
                      "api_url": "http://fixture.invalid/v1", "model": "judge"},
        }},
    }

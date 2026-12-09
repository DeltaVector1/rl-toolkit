"""Run argv locally and send the current probe source over SSH."""

import inspect
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess

from .nodes import host
from .runtime.reward_viewer import build_records, read_delta


class CannotMeasure(RuntimeError):
    pass


def execute(argv, timeout=30, input=None):
    child = subprocess.Popen(argv, stdin=subprocess.PIPE if input is not None else subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, start_new_session=True)
    try:
        stdout, stderr = child.communicate(input, timeout=timeout)
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.communicate()
        raise
    return subprocess.CompletedProcess(argv, child.returncode, stdout, stderr)


def connection(data, selected, copy=False):
    settings = host(data, selected)
    options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "IdentitiesOnly=yes",
               "-i", settings["ssh_identity_file"], "-P" if copy else "-p", str(settings["ssh_port"])]
    if settings.get("ssh_host_key_alias"):
        options += ["-o", "HostKeyAlias=" + settings["ssh_host_key_alias"]]
    address = settings["ssh_host"]
    if copy and ":" in address:
        address = "[" + address + "]"
    return options, settings["ssh_user"] + "@" + address


def ssh(data, selected, argv, timeout=30):
    options, destination = connection(data, selected)
    try:
        return execute(["ssh", *options, destination, shlex.join(argv)], timeout)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CannotMeasure(f"SSH to {selected} failed: {error}") from error


def probe_source():
    return (inspect.getsource(read_delta) + "\n" + inspect.getsource(build_records)
            + "\n" + Path(__file__).with_name("probe.py").read_text())


def request(data, selected, action, **payload):
    settings = host(data, selected)
    source = probe_source()
    result = ssh(data, selected, [settings["python"], "-c", source,
                                json.dumps({"action": action, **payload})], timeout=90 if action == "start" else 30)
    try:
        value = json.loads(result.stdout)
    except ValueError as error:
        raise CannotMeasure(f"{selected}: probe returned no JSON object: {result.stderr[-400:]} {result.stdout[-400:]}") from error
    if result.returncode or not isinstance(value, dict) or value.get("ok") is not True:
        raise CannotMeasure(f"{selected}: probe failed (exit {result.returncode}): {value}")
    return value


def copy_file(data, selected, source, destination):
    options, address = connection(data, selected, copy=True)
    result = execute(["scp", *options, str(Path(source).resolve()), address + ":" + destination], timeout=90)
    if result.returncode:
        raise CannotMeasure(f"copy to {selected} failed: {result.stderr[-400:]}")

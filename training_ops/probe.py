"""Stdlib-only node probe. Keep this file compatible with Python 3.9."""

import base64
from collections import Counter
import contextlib
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
from urllib.request import Request, urlopen


if __package__:
    from .runtime.reward_viewer import build_records, read_delta


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def identity():
    return {"machine_id": Path("/etc/machine-id").read_text().strip(),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip()}


def same_machine(expected):
    current = identity()
    if any(not expected.get(key) or expected[key] != value for key, value in current.items()):
        raise ValueError("machine-id or boot-id changed or is not pinned; action refused")
    return current


def root_path(value):
    root = Path(value)
    if not root.is_absolute() or root == Path("/") or ".." in root.parts:
        raise ValueError("run root must be an absolute non-root path")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", root.name):
        raise ValueError("run must be a single run name")
    return root


def read_json(path):
    with path.open() as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError("process record exceeds 1 MiB")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("process record is not an object")
    return result


def training_state(root):
    state = read_json(root / "launcher/ops/process.json")
    manifest = read_json(root / "launcher/ops/manifest.json")
    if state.get("run") != root.name or manifest.get("run") != root.name:
        raise ValueError("run does not match its process record")
    if Path(manifest.get("output_dir", "")).resolve() != root.resolve():
        raise ValueError("run does not match its output directory")
    command = manifest.get("command", [])
    if not isinstance(command, list) or not all(isinstance(arg, str) for arg in command):
        raise ValueError("invalid training command record")
    words = [word for arg in command for word in shlex.split(arg)]
    if not any(Path(a).name == "rl" and b == "@" and index + 2 < len(words)
               for index, (a, b) in enumerate(zip(words, words[1:]))):
        raise ValueError("process record is not a native RL training command")
    return state


def process(pid):
    try:
        fields = Path("/proc/{}/stat".format(int(pid))).read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "state": fields[0], "pgid": int(fields[2]),
                "start_ticks": fields[19]}
    except (FileNotFoundError, ProcessLookupError):
        return None


def group_members(pgid):
    members = []
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            item = process(path.name)
            if item and item["pgid"] == pgid:
                members.append(item)
    return members


def tail(path, limit=8 * 1024 * 1024):
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        stream.seek(max(0, stat.st_size - limit))
        if stat.st_size > limit:
            stream.readline()
        start = stream.tell()
        data = stream.read(limit)
    if not data.endswith(b"\n"):
        data = data[:data.rfind(b"\n") + 1]
    return data.decode("utf-8", errors="replace"), {
        "path": str(path), "size_bytes": stat.st_size, "age_seconds": time.time() - stat.st_mtime,
        "truncated": stat.st_size > limit, "offset": start + len(data)}


def rows(path):
    data, evidence = tail(path)
    records, invalid = [], 0
    for line in data.splitlines():
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("not an object")
            records.append(row)
        except ValueError:
            invalid += 1
    return records, dict(evidence, invalid=invalid)


def training(root, now):
    state = training_state(root)
    same_machine(state)
    pid, pgid = int(state["pid"]), int(state["pgid"])
    if pid <= 1 or pgid != pid:
        raise ValueError("invalid recorded process group")
    current = process(pid)
    members = group_members(pgid)
    result = {"pid": pid, "pgid": pgid, "process_age_seconds": now - float(state["started_at"]),
              "members": members, "state": "unknown"}
    if not current or current["state"] == "Z":
        return dict(result, state="unknown" if any(p["state"] != "Z" for p in members) else "stopped")
    if current["start_ticks"] != str(state["start_ticks"]) or current["pgid"] != pgid:
        return dict(result, error="recorded PID or process group changed")
    try:
        records, evidence = rows(root / "monitors/file/metrics.jsonl")
    except FileNotFoundError:
        return dict(result, state="starting", completed_steps=0, median_gap_seconds=None,
                    latest_step=None, steps_last_600_seconds=0, metrics={"missing": True})
    grouped, completion_times = {}, {}
    for row in records:
        step = row.get("step")
        if row.get("producer") == "trainer" and type(step) is int and step >= 0:
            grouped.setdefault(step, {}).update(row)
            if finite(row.get("time/forward_backward")):
                completion_times[step] = row.get("time")
    completed = sorted(step for step, row in grouped.items()
                       if finite(row.get("time/forward_backward"))
                       and not row.get("diagnostic/parity_guard_rejected"))
    result.update(metrics=evidence, completed_steps=0,
                  latest_step=None, median_gap_seconds=None,
                  steps_last_600_seconds=None)
    stamps = [completion_times.get(step) for step in completed]
    if any(not finite(stamp) or stamp > now for stamp in stamps):
        return dict(result, error="completed update timestamp is missing, invalid, or in the future")
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    if any(gap <= 0 for gap in gaps) or evidence["invalid"]:
        return dict(result, error="metrics contain invalid records or non-increasing update times")
    completed = [step for step in completed
                 if completion_times[step] >= float(state["started_at"])]
    result.update(completed_steps=len(completed), latest_step=completed[-1] if completed else None)
    if not completed:
        return dict(result, state="unknown" if evidence["truncated"] else "starting",
                    steps_last_600_seconds=0)
    stamps = [completion_times[step] for step in completed[-11:]]
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    age = now - stamps[-1]
    recent = sum(finite(completion_times.get(step)) and 0 <= now - completion_times[step] <= 600
                 for step in completed)
    return dict(result, state="advancing" if age <= 600 else "stalled",
                latest_update_age_seconds=age, steps_last_600_seconds=recent,
                median_gap_seconds=statistics.median(gaps) if gaps else None)


def rollouts(root):
    episodes, stream = rows(root / "monitors/file/traces/stream.index.jsonl")
    annotations, annotation_file = rows(root / "monitors/file/traces/annotations/orch.index.jsonl")
    records, conflicts = build_records(episodes, annotations)
    assigned = Counter(row["step"] for row in records if row["step"] is not None)
    unknown = sum(row["step"] is None for row in records)
    return {"state": "conflict" if conflicts else "unknown" if unknown or not records
            or stream["invalid"] or annotation_file["invalid"] else "logged",
            "episodes": len(records), "failed_episodes": sum(row["status"] == "failed" for row in records),
            "distinct_groups": len({str(row["group"]) for row in episodes if row.get("group") is not None}),
            "by_step": dict(assigned), "unknown_step": unknown, "conflicting_step": conflicts,
            "stream": stream, "annotations": annotation_file,
            "optimizer_consumption": "not proven"}


def status(root, role="trainer"):
    root = root_path(root)
    result = {"root": str(root), "identity": identity(), "role": role,
              "available": root.is_dir(), "measured_at": time.time()}
    if role != "trainer":
        return result
    for label, action in (("training", lambda: training(root, result["measured_at"])),
                          ("rollouts", lambda: rollouts(root))):
        try:
            result[label] = action()
        except (OSError, ValueError, KeyError, TypeError) as error:
            result[label] = {"state": "unknown", "error": str(error)}
    return result


def http(url, payload=None):
    try:
        request = Request(url, data=json.dumps(payload).encode() if payload is not None else None,
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=5) as reply:
            raw = reply.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("HTTP response exceeds 1 MiB")
        text = raw.decode()
        return {"available": True, "raw": text}
    except (OSError, ValueError) as error:
        return {"available": False, "error": str(error)}


def published(root, deep=False):
    candidates = []
    for path in (Path(root) / "broadcasts").glob("step_*"):
        match = re.fullmatch(r"step_(\d+)", path.name)
        if match and (path / "STABLE").is_file():
            candidates.append((int(match.group(1)), path))
    if not candidates:
        return {"step": None, "state": "unknown", "error": "no STABLE broadcast"}
    step, path = max(candidates)
    result = {"step": step, "state": "published", "path": str(path),
              "age_seconds": time.time() - (path / "STABLE").stat().st_mtime}
    if deep:
        result["files"] = []
        for file in sorted(path.iterdir()):
            if file.is_file() and file.name != "STABLE":
                digest = hashlib.sha256()
                with file.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                result["files"].append({"name": file.name, "size_bytes": file.stat().st_size,
                                        "sha256": digest.hexdigest()})
    return result


def serving(settings, probe=False):
    endpoint = settings["api_url"].rstrip("/")
    answer = http(endpoint + "/models")
    result = {"expected_model": settings["model"], "loaded": dict(answer, schema="UNCHECKED"),
              "state": "unknown", "measured_at": time.time()}
    if probe:
        base = settings.get("base_model")
        result["comparison"] = {"label": "signal-not-verdict", "answers": {}}
        if not base or base == settings["model"]:
            result["comparison"]["error"] = "distinct base_model and model alias are not configured"
        else:
            for model in (base, settings["model"]):
                result["comparison"]["answers"][model] = http(endpoint + "/chat/completions", {
                    "model": model, "messages": [{"role": "user", "content": "Reply with the word blue."}],
                    "temperature": 0, "max_tokens": 16})
    return result


def inference(root, settings=None, deep=False, probe=False):
    result = {"published": published(root, deep)}
    try:
        annotations, evidence = rows(Path(root) / "monitors/file/traces/annotations/orch.index.jsonl")
        result["per_rollout"] = {"state": "unknown", "adapter_version": None,
            "reason": "trace adapter-version field is not verified; ship.step is not an adapter version",
            "effective_shipping_annotations": sum(isinstance(row.get("info"), dict)
                and row["info"].get("effective") is True for row in annotations), "evidence": evidence}
    except OSError as error:
        result["per_rollout"] = {"state": "unknown", "error": str(error)}
    if settings:
        result["serving"] = serving(settings, probe)
    return result


def command(argv, timeout=10):
    child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        stdout, stderr = child.communicate(timeout=timeout)
    except BaseException:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.communicate()
        raise
    return {"returncode": child.returncode, "stdout": stdout, "stderr": stderr}


def check(settings, fingerprint):
    result = {"identity": identity(), "python": sys.version, "measured_at": time.time()}
    authorized = Path.home() / ".ssh/authorized_keys"
    answer = command(["ssh-keygen", "-lf", str(authorized)]) if authorized.is_file() else {"stdout": ""}
    result["authorized_key"] = fingerprint in [line.split()[1] for line in answer["stdout"].splitlines()
                                               if len(line.split()) >= 2]
    result["paths"] = {key: Path(settings[key]).exists()
                       for key in ("runs_dir", "remote_repository", "model_path") if settings.get(key)}
    result["gpu"] = command(["nvidia-smi", "--query-gpu=index,uuid,memory.total", "--format=csv,noheader"])
    result["ports"] = {url: http(url) for key in ("policy_health_urls", "judge_health_urls")
                       for url in settings.get(key, [])}
    result["remote_keys"] = []
    ssh_dir = Path.home() / ".ssh"
    if ssh_dir.is_dir():
        for key in sorted(ssh_dir.iterdir()):
            if not key.is_file() or key.stat().st_size > 64 * 1024:
                continue
            if b"PRIVATE KEY" not in key.read_bytes()[:128]:
                continue
            public = command(["ssh-keygen", "-y", "-P", "", "-f", str(key)])
            entry = {"name": key.name, "available": public["returncode"] == 0}
            if entry["available"]:
                blob = public["stdout"].split()[1]
                entry["fingerprint"] = "SHA256:" + base64.b64encode(hashlib.sha256(
                    base64.b64decode(blob)).digest()).decode().rstrip("=")
                entry["egress"] = {}
                for target in ("git@github.com", "git@hf.co"):
                    try:
                        entry["egress"][target] = command(["ssh", "-T", "-o", "BatchMode=yes",
                            "-o", "ConnectTimeout=5", "-o", "IdentitiesOnly=yes",
                            "-o", "StrictHostKeyChecking=yes", "-i", str(key), target], timeout=7)
                    except subprocess.TimeoutExpired:
                        entry["egress"][target] = {"state": "unknown", "error": "timed out"}
            result["remote_keys"].append(entry)
    result["state"] = "good" if result["authorized_key"] and all(result["paths"].values()) and (
        result["gpu"]["returncode"] == 0 and all(value["available"] for value in result["ports"].values())
    ) else "fault"
    result["egress_state"] = "unknown; raw SSH replies require review"
    return result


def logs(root, role, count=50, cursor=None):
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("line count must be between 1 and 10000")
    root = root_path(root)
    training_state(root)
    filename = {"train": "trainer.log", "orch": "orchestrator.log"}[role]
    candidates = [(int(path.parent.name.split("_")[-1]), path)
                  for path in root.glob("logs/attempt_*/" + filename)
                  if re.fullmatch(r"attempt_\d+", path.parent.name)]
    if not candidates:
        raise ValueError("no log found for " + role)
    path = max(candidates)[1]
    text, evidence = tail(path, 1024 * 1024)
    stat = path.stat()
    current = [str(path), stat.st_ino, evidence["offset"]]
    if cursor and cursor[:2] == current[:2] and 0 <= cursor[2] <= stat.st_size:
        with path.open("rb") as stream:
            stream.seek(max(cursor[2], stat.st_size - 1024 * 1024))
            start = stream.tell()
            raw = stream.read(1024 * 1024)
        complete = raw[:raw.rfind(b"\n") + 1]
        current[2] = start + len(complete)
        text = complete.decode(errors="replace")
    else:
        text = "\n".join(text.splitlines()[-count:])
    return {"lines": text.splitlines(), "cursor": current, "evidence": evidence}


def stop(root, expected, grace=5):
    same_machine(expected)
    root = root_path(root)
    ops = root / "launcher/ops"
    with (ops / "start.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = training_state(root)
        same_machine(state)
        pid, pgid = int(state["pid"]), int(state["pgid"])
        if pid <= 1 or pgid != pid or pgid == os.getpgrp():
            raise ValueError("unsafe process group")
        current = process(pid)
        before = group_members(pgid)
        if current and (current["start_ticks"] != str(state["start_ticks"]) or current["pgid"] != pgid):
            raise ValueError("PID or process group changed; stop refused")
        if not current and any(p["state"] != "Z" for p in before):
            raise ValueError("group leader is gone; cannot verify surviving workers")
        for sig in (signal.SIGTERM, signal.SIGKILL):
            same_machine(expected)
            if any(p["state"] != "Z" for p in group_members(pgid)):
                os.killpg(pgid, sig)
            deadline = time.monotonic() + grace
            while any(p["state"] != "Z" for p in group_members(pgid)) and time.monotonic() < deadline:
                time.sleep(0.05)
        after = group_members(pgid)
        survivors = [p for p in after if p["state"] != "Z"]
        return {"state": "fault" if survivors else "stopped", "pgid": pgid,
                "stopped": [p["pid"] for p in before if p["pid"] not in {v["pid"] for v in survivors}],
                "survived": survivors, "unreaped": [p["pid"] for p in after if p["state"] == "Z"]}


def start(request):
    same_machine(request["expected"])
    root = root_path(request["root"])
    if root.parent.resolve() != Path(request["runs_dir"]).resolve():
        raise ValueError("output directory is not directly under runs_dir")
    directory = Path(request["config_dir"])
    if not directory.is_absolute():
        raise ValueError("config directory is not absolute")
    directory.mkdir(parents=True, exist_ok=True)
    for name, content in request["files"].items():
        if Path(name).name != name:
            raise ValueError("config filename is unsafe")
        target = directory / name
        if target.exists() and target.read_text() != content:
            raise ValueError("refusing to replace an existing config: " + name)
        target.write_text(content)
    namespace = {"__name__": "native_run"}
    exec(compile(request["launcher_source"], "native_run.py", "exec"), namespace)
    output = io.StringIO()
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        code = namespace["main"](["--runs", request["runs_dir"], "--run", root.name,
            "--config", str(directory / "rl.toml"), "--cwd", request["cwd"],
            "--launch-argv", json.dumps(request["launch_argv"])])
    return {"state": "started" if code == 0 else "fault", "returncode": code,
            "output": output.getvalue(), "root": str(root)}


def dispatch(request):
    action = request["action"]
    if action == "identity":
        value = {"identity": identity()}
        if "expected" in request:
            same_machine(request["expected"])
    elif action == "status":
        value = status(request["root"], request.get("role", "trainer"))
    elif action == "check":
        value = check(request["settings"], request["fingerprint"])
    elif action == "logs":
        value = logs(request["root"], request["role"], request.get("count", 50), request.get("cursor"))
    elif action == "inference":
        value = inference(request["root"], request.get("settings"), request.get("deep", False), request.get("probe", False))
    elif action == "serving":
        value = serving(request["settings"], request.get("probe", False))
    elif action == "stop":
        value = stop(request["root"], request["expected"])
    elif action == "start":
        value = start(request)
    elif action == "viewer":
        value = read_delta(root_path(request["root"]), request["cursors"])
    else:
        raise ValueError("unknown probe action")
    return dict(value, ok=True)


def main():
    try:
        result = dispatch(json.loads(sys.argv[1]))
    except Exception as error:
        result = {"ok": False, "error": "{}: {}".format(type(error).__name__, error)}
    print(json.dumps(result, allow_nan=False))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

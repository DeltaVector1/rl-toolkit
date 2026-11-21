"""Serve native rollout rewards and recorded training metrics without dependencies."""

import argparse
import inspect
import json
import math
from pathlib import Path
import shlex
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit


def read_delta(root, cursors):
    """Read only complete appended index records. This function also runs remotely."""
    import json
    import math
    from pathlib import Path

    root = Path(root)
    if not root.is_dir():
        raise ValueError(f"Run directory does not exist: {root}")
    paths = {
        "episodes": "monitors/file/traces/stream.index.jsonl",
        "annotations": "monitors/file/traces/annotations/orch.index.jsonl",
        "metrics": "monitors/file/metrics.jsonl",
    }
    metric_keys = {
        "time/forward_backward", "time/wait_for_batch", "time/step", "time/broadcast_weights",
        "time/save_ckpt", "time/pack", "optim/grad_norm", "loss/mean", "masked_mismatch_kl/mean",
        "progress/input_tokens", "progress/output_tokens", "progress/total_tokens",
        "staleness/rollout/mean", "watcher/policy_version", "diagnostic/parity_guard_rejected",
    }
    result = {"files": {}, "bytes_read": 0}
    for name, relative in paths.items():
        path = root / relative
        old = cursors.get(name, {})
        if not path.exists():
            result["files"][name] = {"missing": True, "reset": bool(old), "rows": [], "cursor": {}}
            continue
        stat = path.stat()
        identity = [stat.st_dev, stat.st_ino]
        reset = old.get("identity") != identity or stat.st_size < old.get("offset", 0)
        offset = 0 if reset else old.get("offset", 0)
        rows, invalid = [], 0
        with path.open("rb") as stream:
            stream.seek(offset)
            while True:
                start = stream.tell()
                line = stream.readline()
                if not line or not line.endswith(b"\n"):
                    offset = start
                    break
                result["bytes_read"] += len(line)
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("record is not an object")
                    if name == "episodes":
                        row = {key: row[key] for key in ("kind", "env", "ok", "reward", "trace_ids") if key in row}
                        if not (type(row.get("reward")) in (int, float) and math.isfinite(row["reward"])):
                            row["reward"] = None
                    elif name == "annotations":
                        row = {"trace_id": row.get("trace_id"), "info": row.get("info")}
                    else:
                        if row.get("producer") not in ("trainer", "orch"):
                            continue
                        if type(row.get("step")) is not int and "watcher/policy_version" not in row:
                            continue
                        values = {key: value for key, value in row.items() if key in metric_keys
                                  and type(value) in (int, float) and math.isfinite(value)}
                        if not values:
                            continue
                        row = {"producer": row["producer"], "step": row.get("step"), **values}
                    rows.append(row)
                except (ValueError, TypeError):
                    invalid += 1
        if name == "metrics":
            grouped = {}
            for row in rows:
                grouped.setdefault((row["producer"], row["step"]), {}).update(row)
            rows = list(grouped.values())
        result["files"][name] = {"rows": rows, "reset": reset, "invalid": invalid,
            "cursor": {"identity": identity, "offset": offset}, "size": stat.st_size}
    links = root / "monitors/links.json"
    try:
        result["wandb_url"] = json.loads(links.read_text()).get("wandb", {}).get("links", {}).get("run")
    except (OSError, ValueError, AttributeError):
        result["wandb_url"] = None
    return result


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def build_records(episodes, annotations):
    mapping = {}
    for row in annotations:
        info = row.get("info") or {}
        if not isinstance(info, dict) or not isinstance(info.get("ship"), dict):
            continue
        step = info["ship"].get("step")
        trace = row.get("trace_id")
        if info.get("effective") is True and type(step) is int and step >= 0 and isinstance(trace, str):
            mapping.setdefault(trace, set()).add(step)
    records, conflicts = [], 0
    for row in episodes:
        if row.get("kind") != "train":
            continue
        traces = row.get("trace_ids", [])
        if not isinstance(traces, list):
            traces = []
        steps = set()
        complete = bool(traces)
        for trace in traces:
            found = mapping.get(trace, set()) if isinstance(trace, str) else set()
            complete = complete and bool(found)
            steps.update(found)
        step = next(iter(steps)) if complete and len(steps) == 1 else None
        conflicts += len(steps) > 1
        reward = row.get("reward")
        status = "failed" if row.get("ok") is False else (
            "valid" if row.get("ok") is True and finite(reward) else "unknown")
        records.append({"step": step, "reward": reward if finite(reward) else None,
                        "status": status, "env": str(row.get("env", "unknown"))})
    return records, conflicts


def select_records(records, start=None, end=None):
    return [row for row in records if start is None or (
        row["step"] is not None and start <= row["step"] < end)]


def metric_series(rows):
    fields = [
        ("trainer", "time/forward_backward", "Trainer compute and update", "seconds"),
        ("trainer", "time/wait_for_batch", "Trainer wait for batch", "seconds"),
        ("trainer", "time/step", "Trainer step time", "seconds"),
        ("trainer", "time/broadcast_weights", "Weight broadcast", "seconds"),
        ("trainer", "time/save_ckpt", "Save checkpoint", "seconds"),
        ("orch", "time/step", "Orchestrator pre-ship interval", "seconds"),
        ("orch", "time/pack", "Pack rollout", "seconds"),
        ("trainer", "optim/grad_norm", "Gradient norm", "norm"),
        ("trainer", "loss/mean", "Loss", "loss"),
        ("trainer", "masked_mismatch_kl/mean", "Masked KL", "KL"),
        ("orch", "progress/input_tokens", "Effective batch input tokens", "tokens"),
        ("orch", "progress/output_tokens", "Effective batch output tokens", "tokens"),
        ("orch", "progress/total_tokens", "Arrival window total tokens", "tokens"),
        ("orch", "staleness/rollout/mean", "Rollout staleness", "steps"),
    ]
    grouped = {}
    for row in rows:
        if type(row.get("step")) is not int:
            continue
        key = (row["producer"], row["step"])
        grouped.setdefault(key, {}).update(row)
    return [{"key": key, "producer": producer, "label": label, "unit": unit,
             "points": [{"step": step, "value": row[key]} for (actor, step), row in sorted(grouped.items())
                        if actor == producer and finite(row.get(key))]}
            for producer, key, label, unit in fields]


class RunData:
    def __init__(self, run_dir, node=None, cache_seconds=15):
        self.root = str(run_dir)
        self.node = node
        self.cache_seconds = cache_seconds
        self.cursors = {}
        self.rows = {"episodes": [], "annotations": [], "metrics": []}
        self.invalid = {key: 0 for key in self.rows}
        self.lock = threading.Lock()
        self.cached = None
        self.last_read = 0

    def read(self):
        if not self.node:
            return read_delta(self.root, self.cursors)
        # All remote reads use the existing repository transport and inventory.
        import training_ops
        from training_ops.runtime.node_registry import profile
        settings = profile(training_ops.nodes, self.node)
        if settings is None:
            raise ValueError(f"Node profile is not registered: {self.node}")
        training_ops._check_host(settings["ssh_host"])
        source = inspect.getsource(read_delta) + "\nimport json\nprint(json.dumps(read_delta(" + repr(self.root) + ", " + repr(self.cursors) + "), allow_nan=False))\n"
        command = shlex.join([settings.get("python", "python3"), "-c", source])
        code, output = training_ops._ssh(self.node, command, timeout=90)
        if code:
            raise ValueError(f"Read from {self.node} failed (exit {code}): {output[-400:]}")
        try:
            return json.loads(output)
        except ValueError as error:
            raise ValueError(f"Read from {self.node} did not return valid data") from error

    def snapshot(self, force=False):
        with self.lock:
            if self.cached is not None and not force and time.monotonic() - self.last_read < self.cache_seconds:
                return self.cached
            started = time.monotonic()
            delta = self.read()
            warnings = []
            for name, value in delta["files"].items():
                if value.get("reset"):
                    self.rows[name] = []
                    self.invalid[name] = 0
                self.rows[name].extend(value["rows"])
                self.cursors[name] = value["cursor"]
                self.invalid[name] += value.get("invalid", 0)
                if value.get("missing"):
                    warnings.append(f"The {name} file is not available.")
                if self.invalid[name]:
                    warnings.append(f"Skipped {self.invalid[name]} invalid {name} records.")
            records, conflicts = build_records(self.rows["episodes"], self.rows["annotations"])
            if conflicts:
                warnings.append(f"{conflicts} rollouts have conflicting steps and are shown only in the whole run.")
            grouped = {}
            for row in records:
                if row["status"] == "valid" and row["step"] is not None:
                    grouped.setdefault((row["step"], row["env"]), []).append(row["reward"])
            trend = [{"step": step, "env": env, "mean": math.fsum(values) / len(values), "count": len(values)}
                     for (step, env), values in sorted(grouped.items())]
            steps = [row["step"] for row in records if row["step"] is not None]
            completed = sorted({row["step"] for row in self.rows["metrics"]
                if row.get("producer") == "trainer" and type(row.get("step")) is int
                and finite(row.get("time/forward_backward")) and not row.get("diagnostic/parity_guard_rejected")})
            policies = [row["watcher/policy_version"] for row in self.rows["metrics"]
                        if row.get("producer") == "orch" and finite(row.get("watcher/policy_version"))]
            self.cached = {"run": Path(self.root).name, "node": self.node, "records": records,
                "trend": trend, "max_step": max(steps) if steps else None,
                "environments": sorted({row["env"] for row in records}),
                "unmapped": sum(row["step"] is None for row in records),
                "source": f"{self.root}/monitors/file/traces/stream.index.jsonl",
                "mapping": "Step source: trace_ids joined to annotations/orch.index.jsonl trace_id, with info.effective=true and info.ship.step. Ranges include their start and exclude their end.",
                "trend_source": "Mean of valid rollout rewards at each verified shipped training batch step.",
                "warnings": warnings, "updated_at": time.time(), "read_seconds": time.monotonic() - started,
                "bytes_read": delta["bytes_read"], "metrics": metric_series(self.rows["metrics"]),
                "completed_steps": completed, "policy_version": policies[-1] if policies else None,
                "wandb_url": delta.get("wandb_url")}
            self.last_read = time.monotonic()
            return self.cached


def make_handler(data):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlsplit(self.path)
            try:
                if parsed.path == "/":
                    body = Path(__file__).with_suffix(".html").read_bytes()
                    content_type, status = "text/html; charset=utf-8", 200
                elif parsed.path == "/api/data":
                    query = parse_qs(parsed.query)
                    body = json.dumps(data.snapshot(force=query.get("refresh") == ["1"]), allow_nan=False).encode()
                    content_type, status = "application/json; charset=utf-8", 200
                else:
                    body = json.dumps({"error": "Page not found"}).encode()
                    content_type, status = "application/json; charset=utf-8", 404
            except Exception as error:
                body = json.dumps({"error": str(error)}).encode()
                content_type, status = "application/json; charset=utf-8", 503
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--run-dir", required=True, help="Native training run directory")
    parser.add_argument("--node", help="Read-only source node from configs/nodes.toml")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.node:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    data = RunData(args.run_dir, args.node)
    try:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(data))
    except OSError as error:
        parser.exit(1, f"Cannot start the reward viewer: {error}\n")
    print(f"Reward viewer: http://{args.host}:{args.port}\nRun: {args.run_dir}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

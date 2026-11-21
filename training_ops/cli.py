"""Nine commands for the configured runs and nodes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import base64
from pathlib import Path
import sys
import time

from . import control, report
from .nodes import default_path, host, load, remove, run, save, update, use
from .transport import CannotMeasure, execute, request


def status(selected=None, path=default_path):
    data = load(path)
    selected, settings = run(data, selected)

    def measure(pair):
        role, target = pair
        try:
            result = request(data, target["host"], "status", root=target["root"], role=role)
        except CannotMeasure as error:
            result = {"available": False, "error": str(error)}
        return role, dict(result, host=target["host"])

    with ThreadPoolExecutor(max_workers=3) as workers:
        roles = dict(workers.map(measure, ((role, settings[role]) for role in ("trainer", "policy", "judge"))))
    return {"run": selected, "roles": roles, "measured_at": time.time(),
            "inventory_age_seconds": time.time() - Path(path).stat().st_mtime,
            "not_proven": ["optimizer consumption of logged rollouts", "serving adapter versions", "learning quality"]}


def check(selected=None, pin=False, path=default_path):
    data = load(path)
    selected = selected or data.get("selection", {}).get("active_run") or data.get("selection", {}).get("active_node")
    if selected in data.get("run", {}):
        _, settings = run(data, selected)
        selected_nodes = sorted({settings[role]["host"] for role in ("trainer", "policy", "judge")})
    else:
        selected_nodes = [selected]
    checks = {}
    for node in selected_nodes:
        settings = host(data, node)
        try:
            key = execute(["ssh-keygen", "-y", "-P", "", "-f", settings["ssh_identity_file"]])
            if key.returncode:
                checks[node] = {"state": "fault", "error": "local private key cannot be read: " + key.stderr.strip()}
                continue
            parts = key.stdout.split()
            if len(parts) < 2:
                raise ValueError("ssh-keygen returned no public key")
            fingerprint = "SHA256:" + base64.b64encode(hashlib.sha256(base64.b64decode(parts[1])).digest()).decode().rstrip("=")
            value = request(data, node, "check", settings=settings, fingerprint=fingerprint)
            checks[node] = dict(value, local_key_fingerprint=fingerprint)
            if pin:
                settings.update(value["identity"])
                save(data, path)
        except (CannotMeasure, OSError) as error:
            checks[node] = {"state": "unknown", "error": str(error)}
    return {"checks": checks}


def debug(data, selected, deep=False, probe=False):
    selected, settings = run(data, selected)
    trainer = settings["trainer"]
    try:
        result = request(data, trainer["host"], "inference", root=trainer["root"], deep=deep)
    except CannotMeasure as error:
        result = {"published": {"state": "unknown", "error": str(error)},
                  "per_rollout": {"state": "unknown", "error": str(error)}}
    result.update(run=selected, services={})
    for role in ("policy", "judge"):
        service = settings[role]
        try:
            result["services"][role] = request(data, service["host"], "serving", settings=service, probe=probe)
        except CannotMeasure as error:
            result["services"][role] = {"state": "unknown", "error": str(error)}
    return result


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--inventory", type=Path, default=default_path)
    commands = result.add_subparsers(dest="command", required=True)
    nodes = commands.add_parser("nodes", help="list, add, use, or remove hosts and select runs")
    nodes.add_argument("action", choices=("list", "add", "use", "rm"), nargs="?", default="list")
    nodes.add_argument("name", nargs="?")
    nodes.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                       help="TOML scalar or list; quote a string")
    nodes.add_argument("--json", action="store_true")
    preflight = commands.add_parser("check", help="measure login, keys, paths, GPU, and service ports")
    preflight.add_argument("target", nargs="?")
    preflight.add_argument("--pin", action="store_true")
    preflight.add_argument("--json", action="store_true")
    for name in ("status", "watch", "logs", "debug", "stop"):
        command = commands.add_parser(name)
        command.add_argument("--run")
        if name in ("status", "watch", "logs", "debug"):
            command.add_argument("--json", action="store_true")
        if name == "watch":
            command.add_argument("--every", type=float, default=15)
        elif name == "logs":
            command.add_argument("role", choices=("train", "orch"))
            command.add_argument("-n", type=int, default=50)
            command.add_argument("--follow", action="store_true")
        elif name == "debug":
            command.add_argument("kind", choices=("inference",))
            command.add_argument("--deep", action="store_true")
            command.add_argument("--probe", action="store_true")
    start = commands.add_parser("start")
    start.add_argument("run")
    start.add_argument("--config", required=True, type=Path)
    start.add_argument("--node")
    push = commands.add_parser("push")
    push.add_argument("file", type=Path)
    push.add_argument("--to")
    push.add_argument("--node")
    return result


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        data = load(args.inventory)
        if args.command == "nodes":
            if args.action == "list":
                value = data
            elif not args.name:
                raise ValueError("nodes add/use/rm needs a name")
            elif args.action == "add":
                import tomllib
                fields = {}
                for assignment in args.set:
                    key, separator, value = assignment.partition("=")
                    if not separator:
                        raise ValueError("--set needs KEY=VALUE")
                    fields[key] = tomllib.loads("value=" + value)["value"]
                value = update(args.name, fields, args.inventory)
            elif args.action == "use":
                value = use(args.name, args.inventory)
            else:
                value = remove(args.name, args.inventory)
            print(report.render(value, args.json))
            return 0
        if args.command == "status":
            value = status(args.run, args.inventory)
        elif args.command == "check":
            value = check(args.target, args.pin, args.inventory)
        elif args.command == "debug":
            value = debug(data, args.run, args.deep, args.probe)
        elif args.command == "start":
            value = control.start(data, args.run, args.config, args.node)
        elif args.command == "stop":
            value = control.stop(data, args.run)
            print(report.render(value))
            return 0 if value["state"] == "stopped" else report.exit_code(value)
        elif args.command == "push":
            value = control.push(data, args.file, args.to, args.node)
        elif args.command == "watch":
            if not 0 < args.every < float("inf"):
                raise ValueError("--every must be a positive finite number of seconds")
            previous = None
            while True:
                value = status(args.run, args.inventory)
                line, previous = report.tick(value, previous)
                print(report.render(value, True) if args.json else
                      datetime.now(timezone.utc).isoformat(timespec="seconds") + " " + line, flush=True)
                code = report.exit_code(value)
                if code:
                    return code
                time.sleep(args.every)
        else:
            _, settings = run(data, args.run)
            trainer, cursor = settings["trainer"], None
            while True:
                value = request(data, trainer["host"], "logs", root=trainer["root"], role=args.role,
                                count=args.n, cursor=cursor)
                cursor = value["cursor"]
                print(report.render(value, True) if args.json else "\n".join(value["lines"]), flush=True)
                if not args.follow:
                    return 0
                time.sleep(1)
        print(report.render(value, getattr(args, "json", False)))
        return report.exit_code(value)
    except CannotMeasure as error:
        print(f"unknown: {error}", file=sys.stderr)
        return 3
    except (ValueError, OSError, KeyError) as error:
        print(f"configuration error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130


def cli():
    raise SystemExit(main())

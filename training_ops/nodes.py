"""Read and atomically update the host and run inventory."""

import copy
import json
import os
from pathlib import Path
import re
import tempfile
import tomllib

default_path = Path(__file__).resolve().parents[1] / "configs/nodes.toml"


def name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", value):
        raise ValueError("name must contain only letters, digits, underscores, and hyphens")
    return value


def absolute(value):
    if not isinstance(value, str) or not value.startswith("/") or value == "/" or ".." in value.split("/"):
        raise ValueError(f"expected an absolute non-root path: {value!r}")
    if any(ord(char) < 32 for char in value):
        raise ValueError("path contains a control character")
    return value


def host(data, selected):
    name(selected)
    blocked = data.get("guard", {}).get("blocked", [])
    if selected in blocked:
        raise ValueError(f"blocked host: {selected}")
    value = data.get("host", {}).get(selected)
    if not isinstance(value, dict):
        raise ValueError(f"host is not registered: {selected}")
    if value.get("ssh_host") in blocked:
        raise ValueError(f"blocked host address: {value['ssh_host']}")
    return value


def required(settings, selected, field):
    value = settings.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"host {selected} needs {field}")
    return value


def run(data, selected=None):
    selected = selected or data.get("selection", {}).get("active_run")
    name(selected)
    value = data.get("run", {}).get(selected)
    if not isinstance(value, dict):
        raise ValueError(f"run is not registered: {selected}")
    for role in ("trainer", "policy", "judge"):
        host(data, value[role]["host"])
    return selected, value


def validate(data):
    blocked = data.get("guard", {}).get("blocked", [])
    if not isinstance(blocked, list) or not all(isinstance(item, str) for item in blocked):
        raise ValueError("guard.blocked must be a list of strings")
    for selected, value in data.get("host", {}).items():
        name(selected)
        if not isinstance(value, dict):
            raise ValueError("host must be a table")
        for field in ("ssh_host", "ssh_user", "ssh_identity_file", "python", "runs_dir"):
            item = value.get(field)
            if not isinstance(item, str) or not item or any(ord(char) < 32 for char in item):
                raise ValueError(f"{selected} needs a non-empty {field}")
        if not re.fullmatch(r"[A-Za-z0-9_.:%-]+", value["ssh_host"]) or value["ssh_host"].startswith("-"):
            raise ValueError("invalid SSH host")
        alias = value.get("ssh_host_key_alias")
        if alias is not None and (not isinstance(alias, str)
                                  or not re.fullmatch(r"[A-Za-z0-9_.:%-]+", alias)
                                  or alias.startswith("-")):
            raise ValueError("invalid ssh_host_key_alias")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", value["ssh_user"]) or value["ssh_user"].startswith("-"):
            raise ValueError("invalid SSH user")
        if type(value.get("ssh_port")) is not int or not 1 <= value["ssh_port"] <= 65535:
            raise ValueError("ssh_port must be between 1 and 65535")
        for field in ("runs_dir", "python", "ssh_identity_file"):
            absolute(value[field])
        for field in ("remote_repository", "deployment_root"):
            if field in value:
                absolute(value[field])
        if "launch_argv" in value:
            launch = value["launch_argv"]
            if not isinstance(launch, list) or not launch or not all(
                    isinstance(arg, str) and arg for arg in launch):
                raise ValueError(f"{selected} launch_argv must be a non-empty list of strings")
        for field in ("machine_id", "boot_id"):
            if field in value and (not isinstance(value[field], str) or not value[field]):
                raise ValueError(f"invalid {field}")
    for selected, value in data.get("run", {}).items():
        name(selected)
        for role in ("trainer", "policy", "judge"):
            settings = value.get(role)
            if not isinstance(settings, dict):
                raise ValueError(f"run {selected} needs role {role}")
            if settings.get("host") not in data.get("host", {}):
                raise ValueError(f"run {selected} has an unknown {role} host")
            absolute(settings.get("root"))
            if role != "trainer":
                if not isinstance(settings.get("model"), str) or not settings["model"]:
                    raise ValueError(f"run {selected} needs an expected {role} model")
                if not isinstance(settings.get("api_url"), str) or not settings["api_url"].startswith(("http://", "https://")):
                    raise ValueError(f"run {selected} needs a {role} api_url")
    selection = data.get("selection", {})
    for field, table in (("active_node", "host"), ("active_run", "run")):
        if field in selection and selection[field] not in data.get(table, {}):
            raise ValueError(f"{field} is not registered")
    return data


def load(path=default_path):
    return validate(tomllib.loads(Path(path).read_text()))


def encode(data):
    """Write TOML values without adding a serialization dependency."""
    lines = []

    def scalar(value):
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if isinstance(value, bool):
            return str(value).lower()
        if type(value) in (int, float):
            return repr(value)
        if isinstance(value, list):
            return "[" + ", ".join(scalar(item) for item in value) + "]"
        raise ValueError(f"unsupported TOML value: {type(value).__name__}")

    def table(value, prefix):
        if prefix:
            lines.extend(["", "[" + ".".join(json.dumps(item) for item in prefix) + "]"])
        for key, item in value.items():
            if not isinstance(item, dict):
                lines.append(json.dumps(key) + " = " + scalar(item))
        for key, item in value.items():
            if isinstance(item, dict):
                table(item, prefix + [key])

    table(data, [])
    return "\n".join(lines).lstrip() + "\n"


def save(data, path=default_path):
    path = Path(path)
    text = encode(validate(data))
    validate(tomllib.loads(text))
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        os.fchmod(descriptor, path.stat().st_mode & 0o777 if path.exists() else 0o600)
        with os.fdopen(descriptor, "w") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def update(selected, fields, path=default_path):
    data = load(path)
    name(selected)
    if selected in data.get("guard", {}).get("blocked", []):
        raise ValueError(f"blocked host: {selected}")
    changed = copy.deepcopy(data)
    changed.setdefault("host", {}).setdefault(selected, {}).update(fields)
    host(changed, selected)
    save(changed, path)
    return changed


def use(selected, path=default_path):
    data = load(path)
    if selected in data.get("run", {}):
        run(data, selected)
        data.setdefault("selection", {})["active_run"] = selected
    else:
        host(data, selected)
        data.setdefault("selection", {})["active_node"] = selected
    save(data, path)
    return data


def remove(selected, path=default_path):
    data = load(path)
    host(data, selected)
    if selected == data.get("selection", {}).get("active_node") or any(
        settings["host"] == selected for item in data.get("run", {}).values()
        for settings in (item["trainer"], item["policy"], item["judge"])
    ):
        raise ValueError("cannot remove a selected host or a host used by a run")
    del data["host"][selected]
    save(data, path)
    return data


def nodes(path=default_path):
    return load(path)

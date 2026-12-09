"""Validate live actions locally, then check node identity before changing it."""

from pathlib import Path
import tomllib

from .nodes import absolute, host, name, required, run
from .transport import copy_file, request


def pinned(settings):
    expected = {key: settings.get(key) for key in ("machine_id", "boot_id")}
    if not all(expected.values()):
        raise ValueError("node identity is not pinned; use check --pin before a live action")
    return expected


def start(data, selected, config, node=None):
    name(selected)
    _, registered = run(data, selected)
    trainer = registered["trainer"]["host"]
    if node is not None and node != trainer:
        raise ValueError("--node does not match the registered trainer host")
    node = trainer
    settings = host(data, node)
    repository = required(settings, node, "remote_repository")
    directory = Path(config).resolve()
    files = {path.name: path.read_text() for path in directory.glob("*.toml")}
    if "rl.toml" not in files:
        raise ValueError("config directory has no rl.toml")
    parsed = tomllib.loads(files["rl.toml"])
    output = parsed.get("output_dir")
    if not isinstance(output, str) or not output or ".." in Path(output).parts:
        raise ValueError("rl.toml needs a safe output_dir")
    cwd = Path(absolute(repository))
    root = Path(output) if Path(output).is_absolute() else cwd / output
    root = Path(absolute(str(root)))
    if root.name != selected:
        raise ValueError("RUN must equal the directory name in output_dir")
    if root.parent != Path(settings["runs_dir"]):
        raise ValueError("output_dir parent does not match the host runs_dir; start refused")
    if root != Path(registered["trainer"]["root"]):
        raise ValueError("output_dir does not match the registered trainer root; start refused")
    launch = settings.get("launch_argv")
    if not isinstance(launch, list) or not launch or not all(isinstance(arg, str) and arg for arg in launch):
        raise ValueError(f"host {node} needs launch_argv")
    if len(launch) < 2 or Path(launch[-2]).name != "rl" or launch[-1] != "@":
        raise ValueError("launch_argv must end with rl @")
    expected = pinned(settings)
    remote_config = str(root / "launcher/config")
    return request(data, node, "start", expected=expected, root=str(root),
                   runs_dir=settings["runs_dir"], cwd=str(cwd), config_dir=remote_config,
                   files=files, launch_argv=launch,
                   launcher_source=Path(__file__).with_name("runtime").joinpath("native_run.py").read_text())


def stop(data, selected=None):
    _, settings = run(data, selected)
    trainer = settings["trainer"]
    node = trainer["host"]
    return request(data, node, "stop", root=trainer["root"], expected=pinned(host(data, node)))


def push(data, file, destination=None, node=None):
    node = node or data.get("selection", {}).get("active_node")
    settings = host(data, node)
    source = Path(file).resolve()
    if not source.is_file():
        raise ValueError("push needs a regular local file")
    if destination is None:
        destination = str(Path(absolute(required(settings, node, "deployment_root"))) / source.name)
    destination = absolute(destination)
    request(data, node, "identity", expected=pinned(settings))
    copy_file(data, node, source, destination)
    return {"state": "copied", "node": node, "source": str(source), "destination": destination}

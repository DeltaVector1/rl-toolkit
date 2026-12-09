"""Keep refused inventory edits byte-identical and support atomic round trips."""

import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from training_ops.nodes import load, remove, required, save, update, use, validate
from training_ops.tests.fixtures import inventory


class NodesFileTests(unittest.TestCase):
    def test_add_use_remove_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "nodes.toml"
            data = inventory(directory)
            save(data, path)
            other = copy.deepcopy(data["host"]["local"])
            other["ssh_host"] = "second.invalid"
            update("second", other, path)
            use("second", path)
            self.assertEqual(load(path)["selection"]["active_node"], "second")
            use("local", path)
            remove("second", path)
            self.assertEqual(load(path), data)

    def test_invalid_and_blocked_edits_write_nothing_and_touch_no_network(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "nodes.toml"
            data = inventory(directory)
            save(data, path)
            before = path.read_bytes()
            with patch("training_ops.transport.ssh") as ssh:
                for selected, fields in [("blocked", data["host"]["local"]),
                                         ("local", {"ssh_port": 0}),
                                         ("local", {"runs_dir": "/"}),
                                         ("local", {"ssh_host": "-unsafe"}),
                                         ("local", {"ssh_host_key_alias": "bad alias"}),
                                         ("local", {"ssh_host_key_alias": "-unsafe"})]:
                    with self.subTest(selected=selected, fields=fields), self.assertRaises(ValueError):
                        update(selected, fields, path)
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(list(directory.iterdir()), [path])
                with self.assertRaises(ValueError):
                    use("blocked", path)
                ssh.assert_not_called()

    def test_required_rejects_truthy_non_strings(self):
        for value in (True, 123):
            with self.subTest(value=value), self.assertRaisesRegex(
                    ValueError, "host local needs deployment_root"):
                required({"deployment_root": value}, "local", "deployment_root")

    def test_validate_checks_optional_host_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            data = inventory(Path(directory))
            for field, value in (("remote_repository", 123), ("deployment_root", True),
                                 ("launch_argv", []), ("launch_argv", ["rl", 3])):
                changed = copy.deepcopy(data)
                changed["host"]["local"][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    validate(changed)

    def test_push_with_explicit_destination_ignores_missing_deployment_root(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "nodes.toml"
            save(inventory(directory), path)
            source = directory / "file.toml"
            source.write_text("x = 1\n")
            tools = directory / "bin"
            tools.mkdir()
            ssh = tools / "ssh"
            ssh.write_text("#!" + sys.executable + "\nimport json\nprint(json.dumps({'ok': True}))\n")
            ssh.chmod(0o700)
            scp = tools / "scp"
            scp.write_text("#!" + sys.executable + "\n")
            scp.chmod(0o700)
            env = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ["PATH"])
            result = subprocess.run(
                [sys.executable, "-m", "training_ops", "--inventory", str(path),
                 "push", str(source), "--to", "/root/file", "--node", "local"],
                capture_output=True, text=True, timeout=10, env=env,
                cwd=Path(__file__).resolve().parents[2])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('"destination": "/root/file"', result.stdout)

    def test_push_without_deployment_root_names_the_host_and_field(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            path = directory / "nodes.toml"
            save(inventory(directory), path)
            source = directory / "file.toml"
            source.write_text("x = 1\n")
            result = subprocess.run(
                [sys.executable, "-m", "training_ops", "--inventory", str(path),
                 "push", str(source), "--node", "local"],
                capture_output=True, text=True, timeout=10,
                cwd=Path(__file__).resolve().parents[2])
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("host local needs deployment_root", result.stderr)

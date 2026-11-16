"""Check the native inventory with remote process calls replaced by mocks."""

import contextlib
import io
import json
import shlex
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest import mock

import training_ops
from training_ops.runtime import node_registry


run_child = subprocess.run


class CurrentInventoryTest(unittest.TestCase):
    def setUp(self):
        self.host = "nanbeige_b300_replacement"
        self.config = "configs/nanbeige-decensor-r4-table"
        self.process = self.enterContext(mock.patch.object(
            training_ops, "_run_process", side_effect=AssertionError("remote process called")
        ))
        self.subprocess = self.enterContext(mock.patch.object(
            training_ops.subprocess, "run", side_effect=AssertionError("child process called")
        ))

    def cli(self, *arguments):
        output = io.StringIO()
        with mock.patch.object(sys, "argv", ["training-ops", *arguments]), \
                contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                result = training_ops.cli()
            except SystemExit as error:
                result = error.code
        return result or 0, output.getvalue()

    def test_help_and_list_work_without_legacy_tables(self):
        """Catch an import or local CLI failure after legacy tables are removed."""
        code, output = self.cli("--help")
        self.assertEqual(code, 0)
        self.assertIn(f"default selected node: {self.host}", output)
        code, output = self.cli("nodes", "list")
        self.assertEqual(code, 0)
        self.assertEqual(output.splitlines(), [
            "* nanbeige_b300_replacement 18.60.229.89",
            "  nanbeige_judge 103.175.197.21",
        ])
        self.process.assert_not_called()
        self.subprocess.assert_not_called()

    def test_retired_commands_fail_before_process_or_file_changes(self):
        """Catch an old action that uses a removed host or changes stored data."""
        commands = (
            "acceptance", "reward", "engines", "parity", "steps", "versions",
            "watch", "repair orchestrator", "remote all true", "archive fixture",
            "remove-adapter-cache", "qualify fixture", "load-policy0",
            "load-qualified-adapter", "prepare-policy0", "prepare-policy0-source",
            "mounts", "stop", "start fixture", "status --host h200",
        )
        with mock.patch.object(Path, "write_text") as write, \
                mock.patch.object(Path, "unlink") as unlink:
            for command in commands:
                with self.subTest(command=command):
                    code, output = self.cli(*command.split())
                    self.assertEqual(code, 2)
                    self.assertIn("legacy distributed inventory is not configured", output)
            write.assert_not_called()
            unlink.assert_not_called()
        self.process.assert_not_called()
        self.subprocess.assert_not_called()

    def test_retired_python_operations_fail_before_process_calls(self):
        """Catch callers that use the Python API instead of CLI dispatch."""
        calls = (
            lambda: training_ops.status(), lambda: training_ops.logs(),
            lambda: training_ops.stop(), lambda: training_ops.start("fixture"),
            lambda: training_ops.run_on_hosts("true"),
            lambda: training_ops.copy_file("configs/nodes.toml", "n82", "/tmp/file"),
        )
        for call in calls:
            with self.subTest(call=call), self.assertRaisesRegex(
                training_ops.Refused, "legacy distributed inventory is not configured"
            ):
                call()
        self.process.assert_not_called()
        self.subprocess.assert_not_called()

    def test_unknown_and_blocked_hosts_fail_before_ssh(self):
        """Catch fallback to an old SSH alias or loss of the n79 block rule."""
        for host in ("h100", "h200_replacement", "nanbeige", "h200b", "n82"):
            with self.subTest(host=host), self.assertRaisesRegex(
                training_ops.Refused, "not registered"
            ):
                training_ops._ssh(host, "true")
        with self.assertRaisesRegex(training_ops.Refused, "n79 is off limits"):
            training_ops._ssh("n79", "true")
        with mock.patch.dict(training_ops.nodes["single_node"], {
            "blocked_alias": {"ssh_host": "n79"}
        }):
            with self.assertRaisesRegex(training_ops.Refused, "n79 is off limits"):
                training_ops._ssh("blocked_alias", "true")
        self.process.assert_not_called()

    def test_registry_rejects_blocked_host_without_editing_inventory(self):
        """Catch registration of n79 under another profile name."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nodes.toml"
            original = training_ops.nodes_path.read_text()
            path.write_text(original)
            with contextlib.redirect_stderr(io.StringIO()):
                code = node_registry.cli([
                    "add", "blocked_alias", "--host", "n79", "--port", "22",
                    "--user", "root", "--identity", "/tmp/key", "--runs", "/tmp/runs",
                    "--python", "/usr/bin/python3",
                ], path=path)
            self.assertEqual(code, 2)
            self.assertEqual(path.read_text(), original)

    def test_registry_can_select_a_profile_in_a_disposable_inventory(self):
        """Catch local node selection that needs removed legacy tables."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nodes.toml"
            path.write_text(training_ops.nodes_path.read_text())
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(node_registry.cli(["use", "nanbeige_judge"], path), 0)
            self.assertEqual(tomllib.loads(path.read_text())["selection"]["active_node"],
                             "nanbeige_judge")

    def test_native_status_uses_selected_profile(self):
        """Catch a default status call that still selects the removed H200 host."""
        self.subprocess.side_effect = None
        self.subprocess.return_value = subprocess.CompletedProcess([], 0)
        code, output = self.cli("status")
        self.assertEqual(code, 0)
        self.assertIn(f"Node {self.host}", output)
        command = self.subprocess.call_args.args[0]
        self.assertIn("root@18.60.229.89", command)
        self.assertIn("20299", command)
        self.assertIn("--status", command[-1])
        self.assertIn("/root/nanbeige-rl/prime-rl/outputs/nanbeige-decensor", command[-1])
        self.process.assert_not_called()

    def test_native_config_and_deploy_destination_keep_profile_paths(self):
        """Catch native config reading or deployment falling back to old paths."""
        with (training_ops.repo_root / self.config / "rl.toml").open("rb") as stream:
            fixture = tomllib.load(stream)
        run = fixture["run"]["name"]
        profile = training_ops.nodes["single_node"][self.host]
        run_root = f"{profile['remote_repository']}/{fixture['output_dir']}"
        with mock.patch.dict(profile, {"runs": run_root}):
            selected = training_ops._config_dir(self.config, host=self.host)
            self.assertEqual(selected["kind"], "native_rl")
            self.assertEqual(selected["run"], run)
            self.assertEqual(selected["run_dir"], f"{run_root}/{run}")
            self.assertEqual(training_ops._deploy_destination(f"{self.config}/rl.toml", self.host),
                             f"/root/nanbeige-rl/deployment/{self.config}/rl.toml")
            with mock.patch.object(training_ops, "_ssh", return_value=(0, '{"pid": 123}')) as ssh:
                code, output = self.cli("start", selected["run"], "cold", self.config,
                                        "--host", self.host)
                self.assertEqual(code, 0, output)
                self.assertIn("started on nanbeige_b300_replacement with pid 123", output)
                self.assertEqual(ssh.call_args.args[0], self.host)
                remote = shlex.split(ssh.call_args.args[1])
                self.assertEqual(remote[remote.index("--config") + 1],
                                 f"/root/nanbeige-rl/deployment/{self.config}/rl.toml")
                self.assertEqual(remote[remote.index("--cwd") + 1], "/root/nanbeige-rl/prime-rl")
                self.assertEqual(json.loads(remote[remote.index("--launch-argv") + 1]),
                                 ["/usr/local/bin/uv", "run", "--no-sync", "rl", "@"])
                ssh.reset_mock()
                code, output = self.cli("start", selected["run"], "restart", self.config,
                                        "--host", self.host)
                self.assertEqual(code, 2)
                self.assertIn("native runs support only a cold start", output)
                ssh.assert_not_called()
        self.process.assert_not_called()

    def test_deploy_uses_native_root_and_rejects_missing_legacy_roots(self):
        """Catch a wrong deployment root before any remote file is changed."""
        # A child imports the real deploy even when an older suite replaces it.
        program = r'''
import contextlib, hashlib, io, json, subprocess, sys
from unittest import mock
import training_ops
path = "configs/nanbeige-decensor-r4-table/rl.toml"
commands = []
def process(command, **kwargs):
    commands.append(command)
    return subprocess.CompletedProcess(command, 0, "", "")
def ssh(host, script, **kwargs):
    commands.append(["ssh", host, script])
    return 0, hashlib.md5((training_ops.repo_root / path).read_bytes()).hexdigest()
with mock.patch.object(training_ops, "_run_process", side_effect=process), \
        mock.patch.object(training_ops, "_ssh", side_effect=ssh), \
        contextlib.redirect_stdout(io.StringIO()):
    try:
        result = training_ops.deploy(path, json.loads(sys.argv[1]))
        error = None
    except training_ops.Refused as caught:
        result, error = None, str(caught)
print(json.dumps({"result": result, "error": error, "commands": commands}))
'''
        for hosts in ([self.host], None, ["nanbeige_judge"]):
            with self.subTest(hosts=hosts):
                result = run_child([sys.executable, "-c", program, json.dumps(hosts)],
                                   cwd=training_ops.repo_root, capture_output=True,
                                   text=True, check=True, timeout=30)
                payload = json.loads(result.stdout)
                if hosts == [self.host]:
                    self.assertTrue(payload["result"])
                    copies = [command for command in payload["commands"] if command[0] == "scp"]
                    self.assertEqual(len(copies), 1)
                    self.assertEqual(copies[0][-1],
                                     f"root@18.60.229.89:/root/nanbeige-rl/deployment/"
                                     f"{self.config}/rl.toml")
                else:
                    self.assertIn("legacy distributed inventory is not configured", payload["error"])
                    self.assertEqual(payload["commands"], [])



if __name__ == "__main__":
    unittest.main()

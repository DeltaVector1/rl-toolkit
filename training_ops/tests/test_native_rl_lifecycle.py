"""Tests for the native rl.toml lifecycle path.

Each test names the failure it catches. The SSH and SCP boundary is mocked; the
native launcher and the native reader run for real.
"""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import tomllib
from types import SimpleNamespace
import unittest
from unittest import mock

import training_ops

ROOT = Path(__file__).resolve().parents[2]
NODES = tomllib.loads((ROOT / "configs/nodes.toml").read_text(encoding="utf-8"))
PROFILE = NODES["single_node"]["nanbeige_b300_replacement"]
HOST = "nanbeige_b300_replacement"
CONFIG_DIR = "configs/nanbeige-decensor-r2"
RL_CONFIG = tomllib.loads((ROOT / CONFIG_DIR / "rl.toml").read_text(encoding="utf-8"))
RUN = RL_CONFIG["run"]["name"]
RUN_DIR = f"{PROFILE['runs']}/{RUN}"
DEPLOYMENT_ROOT = PROFILE["deployment_root"]
GLM_ROOT = NODES["paths"]["remote_repository"]


def stop(pid):
    try:
        os.kill(int(pid), signal.SIGKILL)
    except (ProcessLookupError, ValueError):
        pass


class NativeStartTest(unittest.TestCase):
    def test_native_config_dir_starts_and_the_same_dir_without_profile_refuses(self):
        """Catches the reported start() refusal: one rl.toml must start natively."""
        captured = []

        def fake_ssh(host, script, timeout=120):
            # This replaces the SSH boundary only; the launcher script is not run.
            captured.append((host, script))
            return 0, json.dumps({"run": RUN, "pid": 4242, "output_dir": RUN_DIR})

        with mock.patch.object(training_ops, "_ssh", side_effect=fake_ssh), mock.patch(
            "builtins.print"
        ):
            training_ops.start(RUN, config_dir=CONFIG_DIR, host=HOST)
        self.assertEqual(len(captured), 1)
        host, script = captured[0]
        self.assertEqual(host, HOST)
        self.assertIn("--launch-argv", script)
        self.assertIn(f"--runs {PROFILE['runs']}", script)
        self.assertIn(f"--run {RUN}", script)
        self.assertIn(f"{DEPLOYMENT_ROOT}/{CONFIG_DIR}/rl.toml", script)

        with self.assertRaisesRegex(training_ops.Refused, "no trainer.toml"):
            training_ops.start(RUN, config_dir=CONFIG_DIR)
        with self.assertRaisesRegex(training_ops.Refused, "no native training launch"):
            training_ops.start(RUN, config_dir=CONFIG_DIR, host="nanbeige_judge")


class NativeDeployTest(unittest.TestCase):
    def test_deploy_to_the_native_host_lands_under_its_deployment_root(self):
        """Catches the wrong root: a native deploy must not go to the GLM root.

        A fresh interpreter runs the real deploy() with only the SSH and SCP
        boundary mocked, because the local test guard refuses deployment inside
        this process.
        """
        path = "environments/decensor/src/decensor_v1/taskset.py"
        program = f"""
import hashlib, json, subprocess
from unittest import mock
import training_ops
want = hashlib.md5(open({str(ROOT / path)!r}, "rb").read()).hexdigest()
commands = []
def fake_process(command, *, stdin, timeout):
    commands.append(list(command))
    return subprocess.CompletedProcess(command, 0, "", "")
def fake_ssh(host, script, timeout=120):
    commands.append(["ssh", host, script])
    if script.startswith("md5sum"):
        return 0, want + "\\n"
    return 0, ""
with mock.patch.object(training_ops, "_run_process", side_effect=fake_process), \
        mock.patch.object(training_ops, "_ssh", side_effect=fake_ssh), \
        mock.patch("builtins.print"):
    ok = training_ops.deploy({path!r}, [{HOST!r}])
scp = next(command for command in commands if command[0] == "scp")
print(json.dumps({{"ok": bool(ok), "remote": scp[-1].rsplit(":", 1)[1]}}))
"""
        result = subprocess.run(
            [sys.executable, "-c", program],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["remote"], f"{DEPLOYMENT_ROOT}/{path}")
        self.assertFalse(payload["remote"].startswith(GLM_ROOT))


class NativeLauncherTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.runs = self.base / "runs"
        self.config = self.base / "deployment" / CONFIG_DIR / "rl.toml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text((ROOT / CONFIG_DIR / "rl.toml").read_text())
        self.fake = self.base / "fake-rl"
        self.fake.write_text("#!/bin/sh\nsleep 30\n")
        self.fake.chmod(0o755)

    def launch(self):
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "training_ops/runtime/native_run.py"),
                "--runs", str(self.runs),
                "--run", RUN,
                "--config", str(self.config),
                "--cwd", str(self.base),
                "--launch-argv", json.dumps([str(self.fake), "rl", "@"]),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_launcher_records_round_trip_through_the_real_reader(self):
        """Catches launcher records the reader cannot read as a running run.

        The fake executable replaces the remote training process only; the real
        launcher writes the records and the real reader checks them.
        """
        first = self.launch()
        self.assertEqual(first.returncode, 0, first.stderr)
        root = self.runs / RUN
        from training_ops.runtime import watch_native_rollouts as reader

        state = reader.training_state(root)
        self.addCleanup(stop, state["pid"])
        self.assertTrue(reader.alive(state))
        manifest = json.loads((root / "launcher/ops/manifest.json").read_text())
        self.assertEqual(manifest["run"], RUN)
        self.assertEqual(manifest["output_dir"], str(root))
        self.assertEqual(manifest["command"], [str(self.fake), "rl", "@", str(self.config)])
        self.assertEqual(
            json.loads((root / "launcher/ops/process.json").read_text())["run"], RUN
        )

    def test_duplicate_start_is_refused_while_the_first_process_is_alive(self):
        """Catches a second launch that would race the first process."""
        first = self.launch()
        self.assertEqual(first.returncode, 0, first.stderr)
        from training_ops.runtime import watch_native_rollouts as reader

        state = reader.training_state(self.runs / RUN)
        self.addCleanup(stop, state["pid"])
        second = self.launch()
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("already running", second.stderr)
        self.assertTrue(reader.alive(state))


class NativeRoutingTest(unittest.TestCase):
    def test_status_and_logs_use_native_reader_only_when_host_is_given(self):
        """Catches a silent switch of the legacy status/logs behaviour."""
        native = []

        def fake_run(command, check=False, timeout=None):
            # This replaces the SSH process boundary for the native reader.
            native.append(command)
            return SimpleNamespace(returncode=0)

        with mock.patch.object(
            training_ops.subprocess, "run", side_effect=fake_run
        ), mock.patch("builtins.print"):
            training_ops.status(host=HOST)
            training_ops.logs(host=HOST, run=RUN, lines=25)
        self.assertEqual(len(native), 2)
        first = " ".join(native[0])
        second = " ".join(native[1])
        self.assertIn(f"--root {PROFILE['runs']}", first)
        self.assertIn("--status", first)
        self.assertIn(f"--run {RUN}", second)
        self.assertIn("--role trainer", second)
        self.assertIn("--lines 25", second)

        docker = []

        def fake_ssh(host, script, timeout=120):
            # This replaces the SSH boundary for the legacy container tail.
            docker.append(script)
            return 0, "legacy line\n"

        with mock.patch.object(training_ops, "_ssh", side_effect=fake_ssh), mock.patch(
            "builtins.print"
        ):
            training_ops.logs()
        self.assertIn("docker logs", docker[0])

        with mock.patch.object(
            training_ops, "current_run", return_value=RUN
        ), mock.patch.object(
            training_ops, "_trainer_mode", return_value="rl"
        ), mock.patch.object(
            training_ops,
            "_status_runtime_identity",
            side_effect=LookupError("legacy status path"),
        ):
            with self.assertRaisesRegex(LookupError, "legacy status path"):
                training_ops.status()


class NativeHostGuardTest(unittest.TestCase):
    def test_blocked_ssh_host_behind_a_permitted_alias_is_rejected(self):
        """Catches a blocked address reached through an allowed profile name."""
        patched = json.loads(json.dumps(training_ops.nodes))
        patched["single_node"]["alias-for-blocked"] = {"ssh_host": "n79"}
        with mock.patch.object(training_ops, "nodes", patched), mock.patch.object(
            training_ops, "blocked_hosts", {"n79"}
        ):
            with self.assertRaisesRegex(training_ops.Refused, "n79"):
                training_ops._check_host("alias-for-blocked")


class NativeCliTest(unittest.TestCase):
    def test_deploy_cli_passes_one_host_string_as_one_host(self):
        """Catches deploy receiving a host string and iterating its characters."""
        with mock.patch.object(training_ops, "deploy", return_value=True) as deploy:
            training_ops.run(
                "deploy environments/decensor/src/decensor_v1/taskset.py "
                + HOST
            )
        deploy.assert_called_once()
        args, _kwargs = deploy.call_args
        self.assertEqual(args[0], "environments/decensor/src/decensor_v1/taskset.py")
        self.assertEqual(args[1], [HOST])


if __name__ == "__main__":
    unittest.main()

"""Tests for the native rl.toml lifecycle path.

Each test names the failure it catches. The SSH and SCP boundary is mocked; the
native launcher and the native reader run for real.
"""

import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
from types import SimpleNamespace
import unittest
from unittest import mock

import training_ops

ROOT = Path(__file__).resolve().parents[2]
NODES = tomllib.loads((ROOT / "configs/nodes.toml").read_text(encoding="utf-8"))
PROFILE = NODES["single_node"]["nanbeige_b300_replacement"]
H100 = NODES["single_node"]["h100"]
HOST = "nanbeige_b300_replacement"
CONFIG_DIR = "configs/nanbeige-decensor-r2"
RL_CONFIG = tomllib.loads((ROOT / CONFIG_DIR / "rl.toml").read_text(encoding="utf-8"))
RUN = RL_CONFIG["run"]["name"]
RUN_DIR = f"{PROFILE['runs']}/{RUN}"
DEPLOYMENT_ROOT = PROFILE["deployment_root"]
GLM_ROOT = NODES["paths"]["remote_repository"]

DEPLOY_PROGRAM = r'''
import hashlib, json, subprocess
from pathlib import Path
from unittest import mock
import training_ops
training_ops.repo_root = Path(__REPO__)
commands = []
def fake_process(command, *, stdin, timeout):
    commands.append(list(command))
    return subprocess.CompletedProcess(command, 0, "", "")
def fake_ssh(host, script, timeout=120):
    commands.append(["ssh", host, script])
    if script.startswith("md5sum"):
        handle = training_ops.repo_root / Path(__REL__)
        return 0, hashlib.md5(handle.read_bytes()).hexdigest()
    return 0, ""
payload = {}
with mock.patch.object(training_ops, "_run_process", side_effect=fake_process), \
        mock.patch.object(training_ops, "_ssh", side_effect=fake_ssh), \
        mock.patch("builtins.print"):
    try:
        training_ops.deploy(__PATH__, __HOSTS__)
        payload = {"refused": None, "commands": commands}
    except training_ops.Refused as error:
        payload = {"refused": str(error), "commands": commands}
print(json.dumps(payload))
'''


def stop(pid):
    try:
        os.kill(int(pid), signal.SIGKILL)
    except (ProcessLookupError, ValueError):
        pass


def deploy_in_child(repo, relative, path, hosts):
    """Run the real deploy in a fresh interpreter with only SSH/SCP mocked.

    The local guard refuses deployment inside the guarded process, so a child
    interpreter runs it; the child mocks only the SSH and SCP boundary.
    """
    program = (
        DEPLOY_PROGRAM.replace("__REPO__", repr(str(repo)))
        .replace("__REL__", repr(relative))
        .replace("__PATH__", repr(path))
        .replace("__HOSTS__", repr(hosts))
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return json.loads(result.stdout.strip().splitlines()[-1])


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
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.repo = self.base / "repo"
        (self.repo / "configs").mkdir(parents=True)

    def test_deploy_to_the_native_host_lands_under_its_deployment_root(self):
        """Catches the wrong root: a native deploy must not go to the GLM root."""
        path = "environments/decensor/src/decensor_v1/taskset.py"
        (self.repo / Path(path).parent).mkdir(parents=True)
        (self.repo / path).write_text("x")
        payload = deploy_in_child(self.repo, path, path, [HOST])
        self.assertIsNone(payload["refused"])
        scp = next(command for command in payload["commands"] if command[0] == "scp")
        remote = scp[-1].rsplit(":", 1)[1]
        self.assertEqual(remote, f"{DEPLOYMENT_ROOT}/{path}")
        self.assertFalse(remote.startswith(GLM_ROOT))

    def test_deploy_refuses_unsafe_paths_before_any_transfer(self):
        """Catches a deploy that accepts a path outside the repository."""
        outside = self.base / "outside.txt"
        outside.write_text("secret")
        (self.repo / "configs" / "link.txt").symlink_to(outside)
        (self.repo / "configs" / "inside.txt").write_text("x")
        cases = [
            ("dot-dot segment", "configs/../../outside.txt"),
            ("absolute path", str(self.repo / "configs" / "inside.txt")),
            ("symlink escape", "configs/link.txt"),
        ]
        for name, path in cases:
            with self.subTest(name):
                payload = deploy_in_child(self.repo, "configs/inside.txt", path, [HOST])
                self.assertIsNotNone(payload["refused"], name)
                self.assertEqual(payload["commands"], [], name)

    def test_deploy_quotes_the_checksum_argument_for_odd_file_names(self):
        """Catches a checksum command that lets a shell read the file name."""
        names = ["configs/a b.txt", "configs/x;echo INJECTED.txt"]
        for name in names:
            (self.repo / name).write_text("x")
            payload = deploy_in_child(self.repo, name, name, [HOST])
            self.assertIsNone(payload["refused"])
            scripts = [
                command[2] for command in payload["commands"]
                if command[0] == "ssh" and command[2].startswith("md5sum")
            ]
            self.assertEqual(len(scripts), 1)
            remote = f"{DEPLOYMENT_ROOT}/{name}"
            self.assertIn(shlex.quote(remote), scripts[0])
            self.assertNotIn(f"md5sum {remote} |", scripts[0])

    def test_mixed_deploy_uses_each_host_profile_tree(self):
        """Catches a mixed deploy that sends every file to the global root."""
        path = "configs/x.toml"
        (self.repo / path).write_text("x")
        payload = deploy_in_child(self.repo, path, path, [HOST, "h100"])
        self.assertIsNone(payload["refused"])
        remotes = {
            command[-1].rsplit(":", 1)[1]
            for command in payload["commands"]
            if command[0] == "scp"
        }
        self.assertIn(f"{DEPLOYMENT_ROOT}/{path}", remotes)
        self.assertIn(f"{H100['remote_repository']}/{path}", remotes)
        self.assertNotIn(f"{GLM_ROOT}/{path}", remotes)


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
        self.fake.write_text("#!/bin/sh\necho $$ >> " + str(self.base / "child-pids") + "\nsleep 30\n")
        self.fake.chmod(0o755)

    def launch(self, run=RUN, argv=None, wait=True):
        command = [
            sys.executable,
            str(ROOT / "training_ops/runtime/native_run.py"),
            "--runs", str(self.runs),
            "--run", run,
            "--config", str(self.config),
            "--cwd", str(self.base),
            "--launch-argv", json.dumps(argv or [str(self.fake), "rl", "@"]),
        ]
        if not wait:
            return subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        return subprocess.run(command, capture_output=True, text=True, timeout=30)

    def child_pids(self):
        path = self.base / "child-pids"
        if not path.exists():
            return []
        return [line for line in path.read_text().splitlines() if line.strip()]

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
        self.assertIsInstance(state["started_at"], float)
        manifest = json.loads((root / "launcher/ops/manifest.json").read_text())
        self.assertEqual(manifest["run"], RUN)
        self.assertEqual(manifest["output_dir"], str(root))
        self.assertEqual(manifest["command"], [str(self.fake), "rl", "@", str(self.config)])
        self.assertEqual(
            json.loads((root / "launcher/ops/process.json").read_text())["run"], RUN
        )

    def test_concurrent_starts_leave_exactly_one_child(self):
        """Catches two launchers that both pass the record check before the lock.

        The second start is delayed inside the lock open, so the first one
        finishes before the second reaches the lock. One run must have one lock
        and one process, never two live children.
        """
        from training_ops.runtime import native_run

        results = {}
        real_open = os.open
        started = threading.Event()

        def delayed_open(path, flags, *args, **kwargs):
            if threading.current_thread().name == "second" and str(path).endswith("start.lock"):
                started.set()
                time.sleep(0.8)
            return real_open(path, flags, *args, **kwargs)

        def first():
            results["first"] = native_run.main(self.argv(RUN))

        def second():
            with mock.patch.object(native_run.os, "open", side_effect=delayed_open):
                results["second"] = native_run.main(self.argv(RUN))

        with mock.patch("builtins.print"):
            second_thread = threading.Thread(target=second, name="second")
            second_thread.start()
            started.wait(timeout=5)
            first_thread = threading.Thread(target=first, name="first")
            first_thread.start()
            first_thread.join(timeout=30)
            second_thread.join(timeout=30)
        pids = self.child_pids()
        for pid in pids:
            self.addCleanup(stop, pid)
        self.assertEqual(len(pids), 1, f"children: {pids}")
        self.assertEqual(sorted(results.values()), [0, 2])

    def argv(self, run):
        return [
            "--runs", str(self.runs),
            "--run", run,
            "--config", str(self.config),
            "--cwd", str(self.base),
            "--launch-argv", json.dumps([str(self.fake), "rl", "@"]),
        ]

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

    def test_missing_executable_writes_a_result_and_no_process_record(self):
        """Catches a launch failure that raises without a result record."""
        result = self.launch(argv=[str(self.base / "missing-rl"), "rl", "@"])
        self.assertNotEqual(result.returncode, 0)
        ops = self.runs / RUN / "launcher/ops"
        self.assertTrue((ops / "result.json").is_file())
        self.assertFalse((ops / "process.json").exists())

    def test_immediately_exiting_child_writes_a_result_and_no_process_record(self):
        """Catches a dead process record left behind by an early exit."""
        result = self.launch(argv=["/bin/false", "rl", "@"])
        self.assertNotEqual(result.returncode, 0)
        ops = self.runs / RUN / "launcher/ops"
        result_record = json.loads((ops / "result.json").read_text())
        self.assertEqual(result_record["returncode"], 1)
        self.assertFalse((ops / "process.json").exists())

    def test_select_run_picks_the_latest_live_run(self):
        """Catches automatic run selection that ignores the newest start."""
        from training_ops.runtime import watch_native_rollouts as reader

        first = self.launch()
        self.assertEqual(first.returncode, 0, first.stderr)
        first_state = reader.training_state(self.runs / RUN)
        self.addCleanup(stop, first_state["pid"])
        time.sleep(0.05)
        second = self.launch(run="native-second")
        self.assertEqual(second.returncode, 0, second.stderr)
        second_state = reader.training_state(self.runs / "native-second")
        self.addCleanup(stop, second_state["pid"])
        selected, _state = reader.select_run(self.runs)
        self.assertEqual(selected.name, "native-second")

    def test_log_path_reads_the_latest_attempt_role_log(self):
        """Catches a log reader that picks the wrong attempt."""
        from training_ops.runtime import watch_native_rollouts as reader

        root = self.base / "attempts-run"
        for attempt, text in ((1, "old"), (2, "new")):
            directory = root / "logs" / f"attempt_{attempt}"
            directory.mkdir(parents=True)
            (directory / "trainer.log").write_text(text)
        self.assertEqual(reader.log_path(root, "trainer").read_text(), "new")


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

    def test_blocked_ssh_host_behind_an_inference_alias_is_rejected(self):
        """Catches a blocked address behind an inference alias, which SSH resolves."""
        inference = {
            "inference-alias": {
                "ssh_host": "n79",
                "ssh_port": 22,
                "ssh_user": "root",
                "ssh_identity_file": "/tmp/key",
            }
        }
        with mock.patch.object(training_ops, "inference_settings", inference), (
            mock.patch.object(training_ops, "blocked_hosts", {"n79"})
        ):
            with self.assertRaisesRegex(training_ops.Refused, "n79"):
                training_ops._check_host("inference-alias")


class NativeCliTest(unittest.TestCase):
    def test_deploy_cli_passes_one_host_string_as_one_host(self):
        """Catches deploy receiving a host string and iterating its characters."""
        with mock.patch.object(training_ops, "deploy", return_value=True) as deploy:
            training_ops.run(
                "deploy environments/decensor/src/decensor_v1/taskset.py " + HOST
            )
        deploy.assert_called_once()
        args, _kwargs = deploy.call_args
        self.assertEqual(args[0], "environments/decensor/src/decensor_v1/taskset.py")
        self.assertEqual(args[1], [HOST])


if __name__ == "__main__":
    unittest.main()

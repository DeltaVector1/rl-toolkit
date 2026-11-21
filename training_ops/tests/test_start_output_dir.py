"""Launch the config's run directory or refuse before the SSH boundary."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from training_ops import control, probe
from training_ops.tests.fixtures import inventory


class StartOutputDirectoryTests(unittest.TestCase):
    def wait_for_exit(self, pid):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            current = probe.process(pid)
            if not current or current["state"] == "Z":
                return
            time.sleep(0.01)
        self.fail(f"process {pid} did not exit")

    def test_start_refuses_surviving_workers_without_replacing_the_record(self):
        for early_exit in (False, True):
            with self.subTest(early_exit=early_exit), tempfile.TemporaryDirectory() as directory:
                directory = Path(directory)
                data = inventory(directory)
                executable = directory / "rl"
                worker_file = directory / "worker.pid"
                exit_file = directory / "exit"
                executable.write_text(
                    "#!" + sys.executable + "\n"
                    "from pathlib import Path\nimport subprocess\nimport time\n"
                    "worker = subprocess.Popen(['sleep', '120'])\n"
                    f"Path({str(worker_file)!r}).write_text(str(worker.pid))\n"
                    f"while not Path({str(exit_file)!r}).exists(): time.sleep(0.01)\n"
                )
                executable.chmod(0o700)
                data["host"]["local"]["launch_argv"] = [str(executable), "@"]
                config = directory / "config"
                config.mkdir()
                (config / "rl.toml").write_text('output_dir = "runs/run1"\n')
                root = directory / "runs/run1"
                process_path = root / "launcher/ops/process.json"
                manifest_path = root / "launcher/ops/manifest.json"
                groups = []

                def local_ssh(data, selected, argv, timeout):
                    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)

                try:
                    if early_exit:
                        exit_file.touch()
                    with patch("training_ops.transport.ssh", side_effect=local_ssh):
                        first = control.start(data, "run1", config)
                    self.assertEqual(first["state"], "fault" if early_exit else "started", first)
                    self.assertTrue(process_path.exists(),
                                    "a live worker must retain its launch process record")
                    original_record = process_path.read_bytes()
                    original_manifest = manifest_path.read_bytes()
                    state = json.loads(original_record)
                    groups.append(state["pgid"])
                    worker_pid = int(worker_file.read_text())
                    self.assertEqual(probe.process(worker_pid)["pgid"], state["pgid"])
                    exit_file.touch()
                    self.wait_for_exit(state["pid"])
                    exit_file.unlink()
                    with patch("training_ops.transport.ssh", side_effect=local_ssh):
                        refused = control.start(data, "run1", config)
                    if process_path.exists():
                        groups.append(json.loads(process_path.read_text())["pgid"])
                    self.assertEqual(refused["state"], "fault", refused)
                    self.assertIn("process group", refused["output"])
                    self.assertEqual(process_path.read_bytes(), original_record)
                    self.assertEqual(manifest_path.read_bytes(), original_manifest)
                    self.assertNotEqual(probe.process(worker_pid)["state"], "Z")

                    os.kill(worker_pid, signal.SIGTERM)
                    self.wait_for_exit(worker_pid)
                    with patch("training_ops.transport.ssh", side_effect=local_ssh):
                        restarted = control.start(data, "run1", config)
                    self.assertEqual(restarted["state"], "started", restarted)
                    state = probe.training_state(root)
                    groups.append(state["pgid"])
                    self.assertNotEqual(process_path.read_bytes(), original_record)
                finally:
                    if process_path.exists():
                        groups.append(json.loads(process_path.read_text())["pgid"])
                    if worker_file.exists():
                        worker = probe.process(int(worker_file.read_text()))
                        if worker:
                            groups.append(worker["pgid"])
                    for pgid in set(groups):
                        try:
                            os.killpg(pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_unregistered_run_and_wrong_host_refuse_before_ssh(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = inventory(directory)
            data["host"]["local"]["launch_argv"] = ["rl", "@"]
            data["host"]["different"] = dict(data["host"]["local"])
            config = directory / "config"
            config.mkdir()
            with patch("training_ops.transport.ssh") as ssh:
                for selected, node, error in (("unregistered", None, "run is not registered"),
                                              ("run1", "different", "registered trainer host")):
                    (config / "rl.toml").write_text(f'output_dir = "runs/{selected}"\n')
                    with self.subTest(selected=selected, node=node), self.assertRaisesRegex(ValueError, error):
                        control.start(data, selected, config, node)
                ssh.assert_not_called()

    def test_mismatch_refuses_before_ssh(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            config = directory / "config"
            config.mkdir()
            (config / "rl.toml").write_text('output_dir = "elsewhere/run1"\n')
            with patch("training_ops.transport.ssh") as ssh, self.assertRaisesRegex(ValueError, "runs_dir"):
                control.start(inventory(directory), "run1", config)
            ssh.assert_not_called()

    def test_matching_output_uses_real_launcher_and_writes_verifiable_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data = inventory(directory)
            executable = directory / "rl"
            executable.write_text("#!" + sys.executable + "\nimport time\ntime.sleep(120)\n")
            executable.chmod(0o700)
            data["host"]["local"]["launch_argv"] = [str(executable), "@"]
            config = directory / "config"
            config.mkdir()
            (config / "rl.toml").write_text('output_dir = "runs/run1"\n')
            root = directory / "runs/run1"

            def local_ssh(data, selected, argv, timeout):
                return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)

            try:
                with patch("training_ops.transport.ssh", side_effect=local_ssh):
                    value = control.start(data, "run1", config)
                self.assertEqual(value["state"], "started", value)
                self.assertEqual(value["root"], str(root))
                state = probe.training_state(root)
                self.assertEqual(state["pid"], state["pgid"])
                self.assertEqual({key: state[key] for key in probe.identity()}, probe.identity())
                self.assertEqual(probe.process(state["pid"])["start_ticks"], state["start_ticks"])
                with patch("training_ops.transport.ssh", side_effect=local_ssh):
                    repeated = control.start(data, "run1", config)
                self.assertEqual(repeated["state"], "fault")
                self.assertEqual(probe.training_state(root)["pid"], state["pid"])
            finally:
                if (root / "launcher/ops/process.json").exists():
                    probe.stop(str(root), probe.identity(), grace=0.1)

"""Stop real worker groups and refuse stale machine or process records."""

import json
import sys
import unittest

from training_ops import probe
from training_ops.tests.fixtures import running_run, write_json


tree_script = """
import signal
import subprocess
import sys
children = [subprocess.Popen(['sleep', '120']) for _ in range(2)]
def finish(signum, frame):
    for child in children:
        child.wait(timeout=5)
    sys.exit(0)
signal.signal(signal.SIGTERM, finish)
print(' '.join(str(child.pid) for child in children), flush=True)
signal.pause()
"""


class StopGroupTests(unittest.TestCase):
    def test_stop_removes_launcher_and_all_workers(self):
        with running_run([sys.executable, "-c", tree_script]) as (root, child):
            workers = [int(value) for value in child.stdout.readline().split()]
            self.assertEqual(len(workers), 2)
            value = probe.stop(str(root), probe.identity(), grace=1)
            child.wait(timeout=5)
            self.assertEqual(value["state"], "stopped")
            self.assertEqual(value["survived"], [])
            self.assertEqual(probe.group_members(child.pid), [])
            self.assertTrue(set(workers + [child.pid]).issubset(value["stopped"]))

    def test_changed_machine_or_pid_start_ticks_refuse_to_kill(self):
        with running_run() as (root, child):
            path = root / "launcher/ops/process.json"
            original = json.loads(path.read_text())
            for field in ("machine_id", "boot_id", "start_ticks"):
                changed = dict(original, **{field: "stale"})
                write_json(path, changed)
                with self.subTest(field=field), self.assertRaises(ValueError):
                    probe.stop(str(root), probe.identity(), grace=0.1)
                self.assertIsNone(child.poll())
            write_json(path, original)
            with self.assertRaises(ValueError):
                probe.stop(str(root), dict(probe.identity(), boot_id="stale"), grace=0.1)
            self.assertIsNone(child.poll())

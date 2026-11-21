"""Keep refused inventory edits byte-identical and support atomic round trips."""

import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from training_ops.nodes import load, remove, save, update, use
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
                                         ("local", {"ssh_host": "-unsafe"})]:
                    with self.subTest(selected=selected, fields=fields), self.assertRaises(ValueError):
                        update(selected, fields, path)
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(list(directory.iterdir()), [path])
                with self.assertRaises(ValueError):
                    use("blocked", path)
                ssh.assert_not_called()

"""Reject traceback output and failed JSON even when SSH exits zero, and build SSH options from host settings."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from training_ops.tests.fixtures import inventory
from training_ops.transport import connection


class TransportContentTests(unittest.TestCase):
    def test_ssh_exit_zero_requires_one_successful_json_object(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            ssh = directory / "ssh"
            ssh.write_text("#!" + sys.executable + "\nimport os, sys\n"
                           "print(os.environ['fixture_reply'])\n"
                           "sys.exit(int(os.environ['fixture_exit']))\n")
            ssh.chmod(0o700)
            data = inventory(directory)
            script = ("import json, sys\nfrom training_ops.transport import request, CannotMeasure\n"
                      "try:\n print(json.dumps(request(json.loads(sys.argv[1]), 'local', 'identity')))\n"
                      "except CannotMeasure:\n sys.exit(3)\n")
            for reply, ssh_exit, expected in [
                ("Traceback: fixture error", 0, 3),
                ('{"ok": false, "error": "fixture"}', 0, 3),
                ('{"ok": true}', 1, 3),
                ('{"ok": true}', 0, 0),
            ]:
                env = dict(os.environ, PATH=str(directory) + os.pathsep + os.environ["PATH"],
                           fixture_reply=reply, fixture_exit=str(ssh_exit))
                with self.subTest(reply=reply, ssh_exit=ssh_exit):
                    result = subprocess.run([sys.executable, "-c", script, json.dumps(data)],
                                            capture_output=True, text=True, env=env, timeout=10)
                    self.assertEqual(result.returncode, expected, result.stderr)


class TransportOptionTests(unittest.TestCase):
    def test_connection_adds_the_host_key_alias_option(self):
        with tempfile.TemporaryDirectory() as directory:
            data = inventory(Path(directory))
            options, _ = connection(data, "local")
            self.assertNotIn("HostKeyAlias=fixture-alias", options)
            data["host"]["local"]["ssh_host_key_alias"] = "fixture-alias"
            options, _ = connection(data, "local")
            position = options.index("HostKeyAlias=fixture-alias")
            self.assertEqual(options[position - 1], "-o")

"""Keep measured host checks separate from unverified serving replies."""

from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from training_ops import probe, report


class ServingVersionTests(unittest.TestCase):
    def request(self, reply):
        """Use real HTTP framing without opening a network connection."""
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                calls.append(self.path)
                body = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        class LocalSocket:
            def __init__(self, wrapped):
                self.wrapped = wrapped

            def __getattr__(self, name):
                return getattr(self.wrapped, name)

            def sendall(self, data):
                # write() works on an existing local pair; the network guard forbids sendto().
                while data:
                    data = data[os.write(self.wrapped.fileno(), data):]

        def open_request(request, timeout):
            client, server = socket.socketpair()
            client.settimeout(timeout)
            thread = threading.Thread(target=Handler, args=(LocalSocket(server), ("fixture", 0), None))
            thread.start()
            connection = HTTPConnection("fixture.invalid")
            connection.sock = LocalSocket(client)
            connection.request(request.get_method(), urlsplit(request.full_url).path,
                               body=request.data, headers=dict(request.header_items()))
            response = connection.getresponse()
            thread.join(timeout=5)
            server.close()
            self.addCleanup(connection.close)
            return response

        return open_request, calls

    def test_all_measured_host_checks_report_success(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            (home / ".ssh").mkdir()
            (home / ".ssh/authorized_keys").write_text("fixture public key\n")
            settings = {key: directory for key in ("runs_dir", "remote_repository", "model_path")}
            settings["policy_health_urls"] = ["http://fixture.invalid/health"]
            replies = {
                "ssh-keygen": {"returncode": 0, "stdout": "256 SHA256:fixture fixture (ED25519)\n"},
                "nvidia-smi": {"returncode": 0, "stdout": "0, GPU-fixture, 8192 MiB\n"},
            }
            open_request, calls = self.request({"healthy": True})
            with patch.object(Path, "home", return_value=home), \
                    patch.object(probe, "command", side_effect=lambda argv: replies[argv[0]]), \
                    patch.object(probe, "urlopen", open_request):
                value = probe.dispatch({"action": "check", "settings": settings,
                                        "fingerprint": "SHA256:fixture"})
            self.assertEqual(calls, ["/health"])
            self.assertEqual((value["state"], report.exit_code({"checks": {"fixture": value}})),
                             ("good", 0))

    def test_published_and_loaded_replies_never_imply_verified_serving(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            publication = root / "broadcasts/step_47"
            publication.mkdir(parents=True)
            (publication / "STABLE").touch()
            (publication / "adapter.bin").write_bytes(b"fixture adapter")
            for models in ([{"id": "alias", "version": 47}],
                           [{"id": "alias", "version": 12}], [{"id": "base"}]):
                reply = {"data": models}
                open_request, calls = self.request(reply)
                with self.subTest(models=models), patch.object(probe, "urlopen", open_request):
                    value = probe.inference(root, {"api_url": "http://fixture.invalid/v1", "model": "alias"},
                                            deep=True)
                self.assertEqual(calls, ["/v1/models"])
                self.assertEqual(value["published"]["step"], 47)
                self.assertEqual(value["published"]["files"][0]["size_bytes"], 15)
                self.assertEqual(json.loads(value["serving"]["loaded"]["raw"]), reply)
                self.assertEqual(value["serving"]["loaded"]["schema"], "UNCHECKED")
                self.assertEqual(value["serving"]["state"], "unknown")
                self.assertEqual(report.exit_code(value), 3)

    def test_unavailable_server_is_unknown(self):
        with patch.object(probe, "urlopen", side_effect=ConnectionRefusedError("fixture down")):
            value = probe.serving({"api_url": "http://fixture.invalid/v1", "model": "alias"})
        self.assertFalse(value["loaded"]["available"])
        self.assertEqual(report.exit_code(value), 3)

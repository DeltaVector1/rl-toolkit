"""Catch wrong completion counts, partial shipping assignments, and lost log lines."""

import ast
import time
import unittest

from training_ops import probe, report
from training_ops.runtime import reward_viewer
from training_ops.tests.fixtures import run_probe, running_run, write_rows
from training_ops.transport import probe_source


class ProbeRunDirectoryTests(unittest.TestCase):
    def test_completed_updates_use_complete_trainer_rows_and_completion_times(self):
        with running_run(started_at=time.time() - 300) as (root, child):
            now = time.time()
            rows = [{"producer": "trainer", "step": step, "time": now - 180 + step * 60,
                     "time/forward_backward": 20} for step in range(3)]
            rows += [
                {"producer": "trainer", "step": 2, "time": now - 1, "time/broadcast_weights": 1},
                {"producer": "trainer", "step": 3, "time": now, "time/forward_backward": 0,
                 "diagnostic/parity_guard_rejected": 1},
                {"producer": "orch", "step": 100, "time": now, "time/forward_backward": 5},
            ]
            write_rows(root / "monitors/file/metrics.jsonl", rows)
            write_rows(root / "monitors/file/traces/stream.index.jsonl", [
                {"kind": "train", "env": "fixture", "ok": True, "reward": 1, "trace_ids": ["a", "b"]},
            ])
            write_rows(root / "monitors/file/traces/annotations/orch.index.jsonl", [
                {"trace_id": trace, "info": {"effective": True, "ship": {"step": 2}}}
                for trace in ("a", "b")
            ])
            value = run_probe("status", root=str(root))
            self.assertEqual(value["training"]["state"], "advancing")
            self.assertEqual(value["training"]["completed_steps"], 3)
            self.assertEqual(value["training"]["latest_step"], 2)
            self.assertEqual(value["training"]["steps_last_600_seconds"], 3)
            self.assertEqual(value["training"]["median_gap_seconds"], 60)
            self.assertGreater(value["training"]["latest_update_age_seconds"], 59)
            self.assertEqual(value["rollouts"]["by_step"], {"2": 1})
            self.assertEqual(value["rollouts"]["optimizer_consumption"], "not proven")
            self.assertEqual(report.exit_code({"roles": {"trainer": value}}), 0)

    def test_missing_bad_and_stale_metrics_do_not_report_advancing(self):
        with running_run(started_at=time.time() - 1000) as (root, child):
            first = run_probe("status", root=str(root))["training"]
            self.assertEqual(first["state"], "starting")
            self.assertIsNone(first["median_gap_seconds"])
            path = root / "monitors/file/metrics.jsonl"
            row = {"producer": "trainer", "step": 1, "time": time.time() - 700,
                   "time/forward_backward": 20}
            write_rows(path, [row])
            self.assertEqual(run_probe("status", root=str(root))["training"]["state"], "stalled")
            path.write_text(path.read_text() + "not-json\n")
            self.assertEqual(run_probe("status", root=str(root))["training"]["state"], "unknown")
            row.pop("time")
            write_rows(path, [row])
            self.assertEqual(run_probe("status", root=str(root))["training"]["state"], "unknown")
            child.terminate()
            child.wait(timeout=5)
            self.assertEqual(run_probe("status", root=str(root))["training"]["state"], "stopped")

    def test_progress_requires_an_update_from_the_current_process(self):
        started_at = time.time() - 20
        with running_run(started_at=started_at) as (root, child):
            path = root / "monitors/file/metrics.jsonl"
            history = {"producer": "trainer", "step": 0, "time": started_at - 30,
                       "time/forward_backward": 20}
            write_rows(path, [history])
            first = run_probe("status", root=str(root))["training"]
            self.assertEqual(first["state"], "starting")
            self.assertEqual(first["completed_steps"], 0)
            self.assertIsNone(first["latest_step"])
            self.assertEqual(report.exit_code(first), 3)

            current = dict(history, step=1, time=started_at + 10)
            write_rows(path, [history, current])
            second = run_probe("status", root=str(root))["training"]
            self.assertEqual(second["state"], "advancing")
            self.assertEqual(second["completed_steps"], 1)
            self.assertEqual(second["latest_step"], 1)
            self.assertEqual(second["steps_last_600_seconds"], 1)
            self.assertIsNone(second["median_gap_seconds"])

            for bad_history in (dict(history, time=None),
                                dict(history, time=time.time() + 600),
                                dict(history, time=current["time"])):
                with self.subTest(history=bad_history):
                    write_rows(path, [bad_history, current])
                    self.assertEqual(run_probe("status", root=str(root))["training"]["state"],
                                     "unknown")
            write_rows(path, [history, current])
            with path.open("a") as stream:
                stream.write("not-json\n")
            self.assertEqual(run_probe("status", root=str(root))["training"]["state"], "unknown")

    def test_status_names_directories_without_claiming_service_availability(self):
        with running_run() as (root, child):
            value = {"run": root.name, "roles": {
                "policy": dict(run_probe("status", root=str(root), role="policy"), host="local"),
                "judge": dict(run_probe("status", root=str(root / "absent"), role="judge"),
                              host="local"),
            }}
            text = report.status_text(value)
            self.assertIn("policy on local: directory present", text)
            self.assertIn("judge on local: directory absent", text)
            for line in text.splitlines()[1:3]:
                self.assertIn("service availability not checked", line)
                self.assertIn("debug inference", line)

    def test_partial_and_conflicting_shipping_do_not_assign_an_episode(self):
        with running_run() as (root, child):
            episodes = [{"kind": "train", "ok": True, "reward": 1, "trace_ids": ["a", "b"]}]
            annotation = {"trace_id": "a", "info": {"effective": True, "ship": {"step": 4}}}
            write_rows(root / "monitors/file/traces/stream.index.jsonl", episodes)
            path = root / "monitors/file/traces/annotations/orch.index.jsonl"
            write_rows(path, [annotation])
            partial = run_probe("status", root=str(root))["rollouts"]
            self.assertEqual((partial["state"], partial["unknown_step"], partial["by_step"]),
                             ("unknown", 1, {}))
            conflict = {"trace_id": "b", "info": {"effective": True, "ship": {"step": 5}}}
            write_rows(path, [annotation, conflict])
            value = run_probe("status", root=str(root))["rollouts"]
            self.assertEqual((value["state"], value["conflicting_step"], value["by_step"]),
                             ("conflict", 1, {}))
            actual = run_probe("viewer", root=str(root), cursors={})
            expected = reward_viewer.read_delta(root, {})
            self.assertEqual({key: value for key, value in actual.items() if key != "ok"}, expected)
            records, count = reward_viewer.build_records(
                actual["files"]["episodes"]["rows"], actual["files"]["annotations"]["rows"])
            self.assertIsNone(records[0]["step"])
            self.assertEqual(count, 1)

    def test_viewer_rejects_relative_root(self):
        with self.assertRaisesRegex(ValueError, "absolute non-root"):
            probe.dispatch({"action": "viewer", "root": ".", "cursors": {}})

    def test_follow_waits_for_complete_lines_and_resets_after_rotation(self):
        with running_run() as (root, child):
            path = root / "logs/attempt_1/trainer.log"
            path.parent.mkdir(parents=True)
            path.write_text("first\npart")
            first = run_probe("logs", root=str(root), role="train")
            self.assertEqual(first["lines"], ["first"])
            with path.open("a") as stream:
                stream.write("ial\n")
            second = run_probe("logs", root=str(root), role="train", cursor=first["cursor"])
            self.assertEqual(second["lines"], ["partial"])
            path.rename(path.with_suffix(".old"))
            path.write_text("replacement\n")
            third = run_probe("logs", root=str(root), role="train", cursor=second["cursor"])
            self.assertEqual(third["lines"], ["replacement"])

    def test_probe_has_python39_syntax(self):
        ast.parse(probe_source(), feature_version=(3, 9))

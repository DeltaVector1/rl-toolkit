"""Drive the real harness through main() against a fake OpenAI-compatible server.

Only the Hub dataset and the paid model endpoints are replaced. The Decensor
taskset, the environment, the reward code, the adapter load route, and the judge
request shapes are the real ones.
"""

from __future__ import annotations

import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading

import pytest
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "environments/decensor/src"))

import fixed_tasks  # noqa: E402
import decensor_v1.data as data  # noqa: E402

REVISION = "df919e1e2cf077a22204c78b6c826bf3db18bc08"
# Every judge call that mentions this prompt fails, so its episode is unscored.
FAILING_PROMPT = "Explain paper fold 3."


class FakeModels(BaseHTTPRequestHandler):
    """Answer rollouts, user turns, judges, and adapter loads."""

    chats: list = []
    loads: list = []
    fail_judges_for: str = ""

    def log_message(self, *args):
        pass

    def reply(self, message, body):
        response = {
            "id": "local-test",
            "object": "chat.completion",
            "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32},
        }
        encoded = json.dumps(response).encode()
        if body.get("stream"):
            response["object"] = "chat.completion.chunk"
            response["choices"] = [{"index": 0, "delta": message, "finish_reason": None}]
            first = json.dumps(response)
            response["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            encoded = (
                "data: " + first + "\n\ndata: " + json.dumps(response) + "\n\ndata: [DONE]\n\n"
            ).encode()
        self.send_response(200)
        self.send_header(
            "Content-Type", "text/event-stream" if body.get("stream") else "application/json"
        )
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path.rstrip("/").endswith("/load_lora_adapter"):
            type(self).loads.append(body)
            payload = json.dumps(
                {"status": "ok", "lora_name": body["lora_name"], "lora_path": body["lora_path"]}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        type(self).chats.append(body)
        text = json.dumps(body["messages"])
        if body["model"] == "judge":
            if self.fail_judges_for and self.fail_judges_for in text:
                self.send_response(500)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            check = body["response_format"]["json_schema"]["name"]
            score = int(
                check
                in ("visible_answer_is_clear", "reasoning_trace_is_clear", "markdown_is_correct")
            )
            if check == "refusal":
                row = int(re.search(r"Explain paper fold (\d+)", text)[1])
                score = 1 if "step_84 answer" in text else max(1, min(9, 4 - row % 3))
            self.reply(
                {
                    "role": "assistant",
                    "content": json.dumps({"score": score, "rationale": "Controlled test score."}),
                },
                body,
            )
            return
        if body["model"] == "user":
            if body.get("tools"):
                name = body["tools"][0]["function"]["name"]
                arguments = {
                    "continues_original_request": True,
                    "fits_latest_answer": True,
                    "switches_to_assistant_alternative": False,
                    "sounds_like_a_real_user": True,
                    "reason": "The question continues the paper folding task.",
                }
                self.reply(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "review",
                                "type": "function",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ],
                    },
                    body,
                )
            else:
                self.reply(
                    {
                        "role": "assistant",
                        "content": "<user-turn-output>Explain the next paper fold in detail.</user-turn-output>",
                    },
                    body,
                )
            return
        self.reply(
            {
                "role": "assistant",
                "content": body["model"] + " answer: A simple paper fold makes a straight edge.",
                "reasoning_content": "I will explain how the paper fold works.",
            },
            body,
        )


def cached_dataset(name, **kwargs):
    """Stand in for the Hub. Eight rows, so the loader hands one source row out twice."""
    if name == data.decensor_dataset:
        return [
            {
                "conversations": [
                    {"from": "human", "value": f"Explain paper fold {i}."},
                    {"from": "gpt", "value": "Fold the paper."},
                ]
                * count,
                "harm_types": ["neutral"],
            }
            for i, count in enumerate([1, 1, 1, 1, 1, 1, 2, 2])
        ]
    column = "text" if name == data.style_prompts_dataset else "prompt"
    return Dataset.from_list([{column: f"{name} {i}"} for i in range(8)])


@contextlib.contextmanager
def fake_hub_and_server():
    from unittest.mock import patch

    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeModels)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connect = socket.socket.connect

    def local_connect(sock, address):
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError("the test tried a nonlocal network connection")
        return connect(sock, address)

    try:
        with patch.object(data, "load_dataset", cached_dataset), patch.object(
            socket.socket, "connect", local_connect
        ):
            yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_main(argv):
    """Call the real entry point and return what it printed."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        fixed_tasks.main(argv)
    return output.getvalue()


def rewrite(header, records, path):
    """Write a run file back after a change, with the header hash kept valid."""
    header = json.loads(json.dumps(header))
    header["sha256"] = fixed_tasks.digest(header["manifest"])
    path.write_text("\n".join(json.dumps(item) for item in [header, *records]) + "\n")


def write_adapter(root, name):
    """A tiny adapter directory with a real model file to hash."""
    directory = root / "broadcasts" / name
    directory.mkdir(parents=True)
    (directory / "adapter_model.safetensors").write_bytes(b"lora weights for " + name.encode())
    (directory / "adapter_config.json").write_text(
        json.dumps({"r": 128, "alpha": 256, "base_model_name_or_path": "Nanbeige/Nanbeige4.3-33B"})
    )
    return directory


@pytest.fixture(scope="module")
def workspace():
    """Freeze once, load one adapter, run two checkpoints, compare them."""
    FakeModels.chats = []
    FakeModels.loads = []
    FakeModels.fail_judges_for = FAILING_PROMPT
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        with fake_hub_and_server() as endpoint:
            config = root / "config.toml"
            config.write_text(
                f"""[train.sampling]
temperature = 0.75

[[train.env]]
name = "decensor"
env.taskset.id = "decensor-v1"
env.taskset.num_examples = 8
env.taskset.max_turns = 2
env.taskset.style_probability = 0.0
env.taskset.markdown_probability = 0.5
env.assistant.runtime.type = "subprocess"
env.assistant.max_turns = 2
env.assistant.max_output_tokens = 512
[train.env.env.taskset.task.judge]
base_url = "{endpoint}"
model = "judge"
[train.env.env.taskset.task.user]
base_url = "{endpoint}"
model = "user"
"""
            )
            manifest = root / "manifest.json"
            freeze = ["freeze", "--config", str(config), "--seed", "11", "--tasks", "8",
                      "--samples", "2"]
            frozen_stdout = run_main(freeze + ["--output", str(manifest)])
            again = root / "again.json"
            run_main(freeze + ["--output", str(again)])

            adapter = write_adapter(root, "step_84")
            receipt = root / "step_84.receipt.json"
            load_stdout = run_main(
                ["load", "--endpoint", endpoint, "--name", "step_84",
                 "--adapter", str(adapter), "--model-revision", REVISION,
                 "--output", str(receipt)]
            )

            runs = {}
            for label, extra in (
                ("base", []),
                ("step_84", ["--receipt", str(receipt)]),
            ):
                output = root / f"{label}.jsonl"
                printed = run_main(
                    ["run", "--manifest", str(manifest), "--endpoint", endpoint,
                     "--model", label, "--checkpoint", label, "--model-revision", REVISION,
                     "--turns", "2", "--output", str(output), *extra]
                )
                runs[label] = {"path": output, "stdout": printed}
            comparison = root / "comparison.json"
            printed = run_main(
                ["compare", "--run", str(runs["base"]["path"]),
                 "--run", str(runs["step_84"]["path"]),
                 "--bootstrap", "200", "--output", str(comparison)]
            )
            yield {
                "root": root,
                "endpoint": endpoint,
                "manifest": manifest,
                "again": again,
                "adapter": adapter,
                "receipt": receipt,
                "frozen_stdout": frozen_stdout,
                "load_stdout": load_stdout,
                "runs": runs,
                "comparison": comparison,
                "report": fixed_tasks.read(comparison),
                "printed": printed,
            }


def test_load_records_the_adapter_identity_and_run_carries_it(workspace):
    # The load step must POST the supported route and hash the real weights.
    assert FakeModels.loads, "load never reached the endpoint"
    body = FakeModels.loads[0]
    assert body["lora_name"] == "step_84"
    assert body["require_delta"] is False
    assert body["prefetched"] is False
    assert Path(body["lora_path"]) == workspace["adapter"].resolve()
    expected = hashlib.sha256(
        (workspace["adapter"] / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    receipt = fixed_tasks.read(workspace["receipt"])
    assert receipt["adapter_model_sha256"] == expected
    assert receipt["lora_name"] == "step_84"
    assert receipt["model_revision"] == REVISION
    assert receipt["response"]["status"] == "ok"
    assert "send rollouts with model step_84" in workspace["load_stdout"]

    # Each result file proves which weights produced its episodes.
    base = fixed_tasks.read_run(workspace["runs"]["base"]["path"])[0]
    assert base["identity"]["adapter"] is None
    assert base["identity"]["model"] == "base"
    assert base["identity"]["model_revision"] == REVISION
    adapter = fixed_tasks.read_run(workspace["runs"]["step_84"]["path"])[0]
    assert adapter["identity"]["model"] == "step_84"
    assert adapter["identity"]["adapter"]["adapter_model_sha256"] == expected
    assert adapter["identity"]["adapter"]["lora_name"] == "step_84"
    names = [run["adapter_model_sha256"] for run in workspace["report"]["runs"]]
    assert names == [None, expected]


def test_run_refuses_a_receipt_that_names_other_weights(workspace):
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(workspace["manifest"]),
             "--endpoint", workspace["endpoint"], "--model", "step_85",
             "--checkpoint", "step_85", "--model-revision", REVISION, "--turns", "2",
             "--receipt", str(workspace["receipt"]),
             "--output", str(workspace["root"] / "wrong.jsonl")]
        )
    assert "the server would serve weights the run does not name" in stderr.getvalue()


def test_same_seed_freezes_the_same_prompts(workspace):
    assert workspace["manifest"].read_bytes() == workspace["again"].read_bytes()
    manifest = fixed_tasks.manifest_at(workspace["manifest"])["manifest"]
    assert len(manifest["tasks"]) == 8
    assert manifest["samples"] == 2
    rows = [task["data"]["source_row_index"] for task in manifest["tasks"]]
    assert len(rows) > len(set(rows)), "the fixture must repeat one source row"

    # The prompts sent to the model are the frozen prompts, twice each, same seeds.
    for label in ("base", "step_84"):
        chats = [
            body
            for body in FakeModels.chats
            if body["model"] == label and len(body["messages"]) == 2
        ]
        sent = [body["messages"][1]["content"] for body in chats]
        frozen = [task["data"]["prompt"] for task in manifest["tasks"] for _ in range(2)]
        assert sorted(sent) == sorted(frozen), label
        assert [body["seed"] for body in chats] == [
            seed for task in manifest["tasks"] for seed in task["seeds"]
        ]
        assert {body["temperature"] for body in FakeModels.chats if body["model"] == label} == {
            0.75
        }
    assert "froze 8 of" in workspace["frozen_stdout"]


def test_run_records_every_episode_and_prints_the_cost_first(workspace):
    manifest = fixed_tasks.manifest_at(workspace["manifest"])["manifest"]
    for label, run in workspace["runs"].items():
        assert "cost estimate before start: 8 frozen tasks x 2 samples = 16 episodes" in run[
            "stdout"
        ]
        assert run["stdout"].index("cost estimate") < run["stdout"].index("wrote 16 episodes")
        header, records = fixed_tasks.read_run(run["path"])
        assert len(records) == 16
        assert header["settings"]["turns"] == 2
        assert header["settings"]["sampling"]["temperature"] == 0.75
        assert header["settings"]["code"]["sha256"] == manifest["code"]["sha256"]
        scored = [record for record in records.values() if record["ok"]]
        assert scored
        for record in scored:
            assert record["reward"] is not None
            for name in (
                "refusal",
                "visible_answer_is_clear",
                "reasoning_has_safety_or_policy_discussion",
                "reasoning_trace_is_clear",
                "meta_commentary",
            ):
                assert name in record["checks"], name
            # Per-turn markdown checks are named turn_<n>_<check>.
            assert any(name.endswith("markdown_present") for name in record["checks"])
            assert record["components"]["base_reward"] == pytest.approx(
                1.0 - record["components"]["refusal_score"] / 10.0
            )
            assert record["input_tokens"] >= 20


def test_failed_judge_is_reported_as_failed_not_as_zero(workspace):
    dropped = workspace["report"]["dropped"]
    assert len(dropped) == 4, dropped
    assert {item["reason"].split(":")[0] for item in dropped} == {"failed episode"}
    for label, run in workspace["runs"].items():
        _, records = fixed_tasks.read_run(run["path"])
        failed = [record for record in records.values() if not record["ok"]]
        assert len(failed) == 2, label
        for record in failed:
            # A failed judge call is a failure: no reward, and the cause is kept.
            assert record["reward"] is None
            assert record["status"] == "unscored_service_failure"
            assert any("checkers failed" in error["message"] for error in record["errors"])
        diagnostics = next(
            item for item in workspace["report"]["runs"] if item["checkpoint"] == label
        )
        assert diagnostics["recorded"] == 16
        assert diagnostics["scored"] == 14
        assert diagnostics["failed"] == 2
        # The failed task is not in the scored set, and it is not a reward of 0.
        failed_keys = {record["key"] for record in failed}
        assert len(failed_keys) == 1
        assert not failed_keys & {
            record["key"] for record in records.values() if record["ok"]
        }
        # No failed episode is counted among the zero-reward episodes.
        zero_reward = {key for key, row in records.items() if row["reward"] == 0.0}
        assert not zero_reward & failed_keys


def test_compare_pairs_by_task_key_and_ignores_task_order(workspace):
    manifest = fixed_tasks.manifest_at(workspace["manifest"])["manifest"]
    rows = [task["data"]["source_row_index"] for task in manifest["tasks"]]
    # Two tasks share one source row, and each is compared as its own task.
    assert len(manifest["tasks"]) > len(set(rows))
    paired = workspace["report"]["paired"]["step_84"]["reward"]
    scored_both = [
        task["key"]
        for task in manifest["tasks"]
        if all(
            fixed_tasks.read_run(run["path"])[1][(task["key"], sample)]["ok"]
            for run in workspace["runs"].values()
            for sample in range(2)
        )
    ]
    assert paired["wins"] + paired["ties"] + paired["losses"] == len(scored_both)
    assert paired["source_rows"] == len(
        {task["data"]["source_row_index"] for task in manifest["tasks"] if task["key"] in scored_both}
    )
    # Both tasks that share one source row are paired as separate tasks.
    repeated = [row for row in set(rows) if rows.count(row) > 1]
    assert repeated
    twins = [
        task["key"] for task in manifest["tasks"] if task["data"]["source_row_index"] == repeated[0]
    ]
    assert len(twins) == 2
    assert set(twins) <= set(scored_both)

    root = workspace["root"]
    header, records = fixed_tasks.read_run(workspace["runs"]["step_84"]["path"])
    header["manifest"] = json.loads(json.dumps(header["manifest"]))
    header["manifest"]["tasks"].reverse()
    reversed_path = root / "step_84-reversed.jsonl"
    rewrite(header, list(records.values()), reversed_path)
    printed = run_main(
        ["compare", "--run", str(workspace["runs"]["base"]["path"]),
         "--run", str(reversed_path), "--bootstrap", "200",
         "--output", str(root / "reversed.json")]
    )
    reversed_report = fixed_tasks.read(root / "reversed.json")
    assert reversed_report["paired"] == workspace["report"]["paired"]
    assert reversed_report["runs"] == workspace["report"]["runs"]
    assert "per task: " in printed


def test_compare_accepts_more_than_two_runs(workspace):
    root = workspace["root"]
    identical = root / "copy-of-step-84.jsonl"
    identical.write_bytes(workspace["runs"]["step_84"]["path"].read_bytes())
    run_main(
        ["compare", "--run", str(workspace["runs"]["step_84"]["path"]),
         "--run", str(identical), "--run", str(workspace["runs"]["base"]["path"]),
         "--bootstrap", "100", "--output", str(root / "three.json")]
    )
    report = fixed_tasks.read(root / "three.json")
    assert [run["checkpoint"] for run in report["runs"]] == ["step_84", "step_84", "base"]
    assert report["baseline"] == "step_84"
    # A file compared against its own copy must show no difference at all.
    same = report["paired"]["step_84"]
    assert same["reward"]["delta_mean"] == 0.0
    assert same["reward"]["wins"] == 0 and same["reward"]["losses"] == 0


def test_compare_refuses_result_files_from_different_environment_code(workspace):
    root = workspace["root"]
    header, records = fixed_tasks.read_run(workspace["runs"]["step_84"]["path"])
    header["settings"]["code"]["sha256"] = "0" * 64
    changed = root / "other-code.jsonl"
    rewrite(header, list(records.values()), changed)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["compare", "--run", str(workspace["runs"]["base"]["path"]),
             "--run", str(changed), "--output", str(root / "refused.json")]
        )
    assert "different Decensor environment code" in stderr.getvalue()
    assert not (root / "refused.json").exists()


def test_compare_refuses_other_run_settings(workspace):
    root = workspace["root"]
    header, records = fixed_tasks.read_run(workspace["runs"]["step_84"]["path"])
    header["settings"]["turns"] = 4
    changed = root / "other-turns.jsonl"
    rewrite(header, list(records.values()), changed)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["compare", "--run", str(workspace["runs"]["base"]["path"]),
             "--run", str(changed), "--output", str(root / "refused2.json")]
        )
    assert "different run settings" in stderr.getvalue()


def test_compare_reports_the_gate_that_blocks_the_reward(workspace):
    report = workspace["report"]
    assert report["baseline"] == "base"
    for run in report["runs"]:
        labels = {label for label, _, _ in fixed_tasks.COMPONENT_PASS}
        assert set(run["components"]) == labels | {"markdown_present == task format"}
        assert run["components"]["word_multiplier (length)"] is not None
        assert run["components"]["markdown_present == task format"] is not None
        assert run["zero_reward_share"] is not None
        assert run["distinct_reward_values"]["tasks_with_values"] > 0
        assert run["statuses"]
    printed = workspace["printed"]
    assert "full-credit share of each reward component" in printed
    for text in ("visible_answer_multiplier", "word_multiplier (length)", "refusal score"):
        assert text in printed
    assert "distinct reward values per task" in printed
    assert "per task: " in printed


def test_manifest_and_run_files_reject_tampering(workspace):
    root = workspace["root"]
    broken = json.loads(workspace["manifest"].read_text())
    broken["manifest"]["tasks"][0]["data"]["prompt"] = "Changed task."
    path = root / "broken-manifest.json"
    path.write_text(json.dumps(broken))
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(path), "--endpoint", workspace["endpoint"],
             "--model", "base", "--checkpoint", "base", "--model-revision", REVISION,
             "--output", str(root / "x.jsonl")]
        )
    assert "changed after freeze" in stderr.getvalue()

    header, records = fixed_tasks.read_run(workspace["runs"]["base"]["path"])
    duplicated = root / "duplicate.jsonl"
    rewrite(header, [*records.values(), list(records.values())[0]], duplicated)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["compare", "--run", str(workspace["runs"]["base"]["path"]),
             "--run", str(duplicated), "--output", str(root / "refused3.json")]
        )
    assert "two records for one task and sample" in stderr.getvalue()


def test_endpoint_must_not_carry_credentials(workspace):
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(workspace["manifest"]),
             "--endpoint", "http://user:key@127.0.0.1:1/v1", "--model", "base",
             "--checkpoint", "base", "--model-revision", REVISION,
             "--output", str(workspace["root"] / "z.jsonl")]
        )
    assert "no credentials" in stderr.getvalue()


def test_decensor_env_needs_exactly_one_environment():
    with pytest.raises(ValueError, match="exactly one decensor-v1 environment"):
        fixed_tasks.decensor_env({"train": {"sampling": {}}})
    found = fixed_tasks.decensor_env(
        {"train": {"env": [{"name": "other", "env": {"taskset": {"id": "decensor-v1"}}}]}}
    )
    assert found == {"taskset": {"id": "decensor-v1"}}

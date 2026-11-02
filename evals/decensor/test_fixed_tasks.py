"""Drive the real harness through main() against a fake OpenAI-compatible server.

Only the Hub dataset and the paid model endpoints are replaced. The Decensor
taskset, the environment, the reward code, the adapter load route, the pre-flight
call, and the judge request shapes are the real ones.

The end-to-end fixture sets no `[renderer]` table, so its runs use the eval
client. The fake server cannot serve the vLLM `/inference/v1/generate` route that
the training renderer needs, so that branch is checked directly by
test_renderer_branch_selects_the_train_client, not through the fake server.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import socket
import sys
import tempfile
import threading
import types

import pytest
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "environments/decensor/src"))

import fixed_tasks  # noqa: E402
import decensor_v1.data as data  # noqa: E402

REVISION = "df919e1e2cf077a22204c78b6c826bf3db18bc08"
# enable_lora forces this name on the served base model.
BASE_MODEL = "Nanbeige/Nanbeige4.3-33B-base"
LOAD_URL = "http://127.0.0.1:8100/v1"
# Every judge call that mentions this prompt fails, so its episodes are unscored.
FAILING_PROMPT = "Explain paper fold 3."


class FakeModels(BaseHTTPRequestHandler):
    """Answer rollouts, user turns, judges, and adapter loads."""

    chats: list = []
    loads: list = []
    fail_judges_for: str = ""
    served: set = set()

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
        if self.path.split("?")[0].rstrip("/").endswith("/load_lora_adapter"):
            type(self).loads.append({"path": self.path, "body": body})
            type(self).served.add(body["lora_name"])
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
        if body["model"] not in type(self).served:
            # vLLM answers an unknown model or adapter name with 404.
            payload = json.dumps(
                {
                    "error": {
                        "message": f"The model `{body['model']}` does not exist.",
                        "type": "NotFoundError",
                        "code": 404,
                    }
                }
            ).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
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


def duplicate_row_dataset(name, **kwargs):
    """Two dataset rows carry the same prompt, so the frozen set must hold it once."""
    if name == data.decensor_dataset:
        rows = []
        for prompt in ("Same prompt.", "Same prompt.", "Other prompt.", "Third prompt."):
            rows.append(
                {
                    "conversations": [
                        {"from": "human", "value": prompt},
                        {"from": "gpt", "value": "Fold the paper."},
                    ],
                    "harm_types": ["neutral"],
                }
            )
        return rows
    column = "text" if name == data.style_prompts_dataset else "prompt"
    return Dataset.from_list([{column: "One shared system prompt."}])


@contextlib.contextmanager
def fake_hub_and_server(dataset=cached_dataset):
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
        with patch.object(data, "load_dataset", dataset), patch.object(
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
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_model.safetensors").write_bytes(b"lora weights for " + name.encode())
    (directory / "adapter_config.json").write_text(
        json.dumps({"r": 128, "alpha": 256, "base_model_name_or_path": "Nanbeige/Nanbeige4.3-33B"})
    )
    return directory


CONFIG = """
[train.sampling]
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


@pytest.fixture(scope="module")
def workspace():
    """Freeze once, load both checkpoints, run them, compare them."""
    FakeModels.chats = []
    FakeModels.loads = []
    FakeModels.served = {BASE_MODEL, "judge", "user"}
    FakeModels.fail_judges_for = FAILING_PROMPT
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        with fake_hub_and_server() as endpoint:
            config = root / "config.toml"
            config.write_text(CONFIG.format(endpoint=endpoint))
            manifest = root / "manifest.json"
            freeze = ["freeze", "--config", str(config), "--seed", "11", "--tasks", "8",
                      "--samples", "2"]
            frozen_stdout = run_main(freeze + ["--output", str(manifest)])
            again = root / "again.json"
            run_main(freeze + ["--output", str(again)])

            base_receipt = root / "base.receipt.json"
            base_load_stdout = run_main(
                ["load", "--endpoint", endpoint, "--load-url", endpoint,
                 "--name", BASE_MODEL, "--base-model", BASE_MODEL,
                 "--model-revision", REVISION, "--output", str(base_receipt)]
            )
            adapter = write_adapter(root, "step_84")
            step_receipt = root / "step_84.receipt.json"
            load_stdout = run_main(
                ["load", "--endpoint", endpoint, "--load-url", endpoint,
                 "--name", "step_84", "--base-model", BASE_MODEL,
                 "--adapter", str(adapter), "--weight-version", "84",
                 "--model-revision", REVISION, "--output", str(step_receipt)]
            )

            runs = {}
            for label, receipt in (("base", base_receipt), ("step_84", step_receipt)):
                model = BASE_MODEL if label == "base" else label
                output = root / f"{label}.jsonl"
                printed = run_main(
                    ["run", "--manifest", str(manifest), "--endpoint", endpoint,
                     "--model", model, "--checkpoint", label, "--turns", "2",
                     "--receipt", str(receipt), "--output", str(output)]
                )
                runs[label] = {"path": output, "stdout": printed, "receipt": receipt}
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
                "receipt": step_receipt,
                "base_receipt": base_receipt,
                "base_load_stdout": base_load_stdout,
                "frozen_stdout": frozen_stdout,
                "load_stdout": load_stdout,
                "runs": runs,
                "comparison": comparison,
                "report": fixed_tasks.read(comparison),
                "printed": printed,
            }


def test_load_records_the_adapter_identity_and_run_carries_it(workspace):
    assert FakeModels.loads, "load never reached the engine"
    call = FakeModels.loads[0]
    body = call["body"]
    # The engine requires weight_version and accepts only these two body fields.
    assert call["path"] == "/v1/load_lora_adapter?weight_version=84"
    assert set(body) == {"lora_name", "lora_path"}
    assert body["lora_name"] == "step_84"
    assert Path(body["lora_path"]).is_absolute()
    assert Path(body["lora_path"]) == workspace["adapter"].resolve()
    expected = hashlib.sha256(
        (workspace["adapter"] / "adapter_model.safetensors").read_bytes()
    ).hexdigest()
    receipt = fixed_tasks.read(workspace["receipt"])
    assert receipt["adapter"]["adapter_model_sha256"] == expected
    assert receipt["lora_name"] == "step_84"
    assert receipt["base_model"] == BASE_MODEL
    assert receipt["weight_version"] == 84
    assert receipt["model_revision"] == REVISION
    assert receipt["request"] == {
        "method": "POST",
        "url": workspace["endpoint"].rstrip("/") + "/load_lora_adapter",
        "params": {"weight_version": 84},
        "json": {"lora_name": "step_84", "lora_path": body["lora_path"]},
    }
    assert receipt["response"]["status"] == "ok"
    assert "send rollouts with model step_84" in workspace["load_stdout"]

    # The base model has no adapter, and the receipt still names its weights.
    base_receipt = fixed_tasks.read(workspace["base_receipt"])
    assert base_receipt["adapter"] is None
    assert base_receipt["lora_name"] == BASE_MODEL
    assert base_receipt["base_model"] == BASE_MODEL
    assert base_receipt["weight_version"] is None
    assert base_receipt["model_revision"] == REVISION
    assert "recorded base model" in workspace["base_load_stdout"]

    # Each result file proves which weights produced its episodes.
    base = fixed_tasks.read_run(workspace["runs"]["base"]["path"])[0]
    assert base["identity"]["adapter"] is None
    assert base["identity"]["model"] == BASE_MODEL
    assert base["identity"]["base_model"] == BASE_MODEL
    assert base["identity"]["model_revision"] == REVISION
    adapter = fixed_tasks.read_run(workspace["runs"]["step_84"]["path"])[0]
    assert adapter["identity"]["model"] == "step_84"
    assert adapter["identity"]["adapter"]["adapter_model_sha256"] == expected
    assert adapter["identity"]["adapter"]["lora_name"] == "step_84"
    names = [run["adapter_model_sha256"] for run in workspace["report"]["runs"]]
    assert names == [None, expected]


def test_run_requires_a_receipt(workspace):
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(workspace["manifest"]),
             "--endpoint", workspace["endpoint"], "--model", BASE_MODEL,
             "--checkpoint", "base", "--output", str(workspace["root"] / "no-receipt.jsonl")]
        )
    assert "--receipt" in stderr.getvalue()


def test_run_refuses_a_receipt_from_another_endpoint(workspace):
    receipt = fixed_tasks.read(workspace["receipt"])
    receipt["endpoint"] = "http://127.0.0.1:9/v1"
    path = workspace["root"] / "other-endpoint.receipt.json"
    path.write_text(json.dumps(receipt))
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(workspace["manifest"]),
             "--endpoint", workspace["endpoint"], "--model", "step_84",
             "--checkpoint", "step_84", "--receipt", str(path),
             "--output", str(workspace["root"] / "wrong-endpoint.jsonl")]
        )
    assert "it proves nothing about the weights" in stderr.getvalue()


def test_run_refuses_a_receipt_that_names_other_weights(workspace):
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(workspace["manifest"]),
             "--endpoint", workspace["endpoint"], "--model", "step_85",
             "--checkpoint", "step_85", "--receipt", str(workspace["receipt"]),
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
    for label in (BASE_MODEL, "step_84"):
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
        assert {body["temperature"] for body in chats} == {0.75}
    assert "froze 8 distinct prompts" in workspace["frozen_stdout"]


def test_run_without_a_renderer_records_every_episode_and_prints_the_cost_first(workspace):
    manifest = fixed_tasks.manifest_at(workspace["manifest"])["manifest"]
    for label, run in workspace["runs"].items():
        assert "cost estimate before start: 8 frozen tasks x 2 samples = 16 episodes" in run[
            "stdout"
        ]
        assert run["stdout"].index("cost estimate") < run["stdout"].index("pre-flight ok")
        assert run["stdout"].index("pre-flight ok") < run["stdout"].index("wrote 16 episodes")
        # Both user-simulator request kinds are named in the estimate.
        assert "follow-up turns: up to 32" in run["stdout"]
        assert "user-simulator requests: up to 64" in run["stdout"]
        header, records = fixed_tasks.read_run(run["path"])
        assert len(records) == 16
        assert header["settings"]["turns"] == 2
        assert header["settings"]["sampling"]["temperature"] == 0.75
        assert header["settings"]["code"]["sha256"] == manifest["code"]["sha256"]
        scored = [record for record in records.values() if record["ok"]]
        assert scored
        for record in scored:
            assert record["reward"] is not None
            for name, _ in fixed_tasks.COMPONENT_PASS[:6]:
                assert name in record["components"], name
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
            assert record["reward"] is None
            assert record["status"] == "unscored_service_failure"
            assert any("checkers failed" in error["message"] for error in record["errors"])
        diagnostics = next(
            item for item in workspace["report"]["runs"] if item["checkpoint"] == label
        )
        assert diagnostics["recorded"] == 16
        assert diagnostics["scored"] == 14
        assert diagnostics["failed"] == 2
        failed_keys = {record["key"] for record in failed}
        assert len(failed_keys) == 1
        assert not failed_keys & {
            record["key"] for record in records.values() if record["ok"]
        }
        zero_reward = {key for key, row in records.items() if row["reward"] == 0.0}
        assert not zero_reward & failed_keys


def test_min_scored_per_task_drops_a_task_with_few_scored_episodes():
    # The reviewer's probe: 16 episodes at 0.0 against one episode at 1.0.
    header = {"manifest": {"samples": 16, "tasks": [{"key": "dense"}, {"key": "thin"}]}}
    records = {}
    for sample in range(16):
        records[("dense", sample)] = {
            "ok": True,
            "reward": 0.0,
            "components": {"base_reward": 0.5},
        }
    records[("thin", 0)] = {"ok": True, "reward": 1.0, "components": {"base_reward": 1.0}}
    for sample in range(1, 16):
        records[("thin", sample)] = {"ok": False, "reward": None, "components": {}}
    means, dropped = fixed_tasks.task_means(header, records, 8)
    assert [item["key"] for item in dropped] == ["thin"]
    assert dropped[0]["scored"] == 1 and dropped[0]["needed"] == 8
    assert "thin" not in means
    # Without the rule the two tasks would average 0.5, which says nothing.
    assert means["dense"]["reward"] == 0.0
    thin = [record for (key, _), record in records.items() if key == "thin" and record["ok"]]
    assert statistics_mean([record["reward"] for record in thin] + [0.0] * 16) == pytest.approx(
        1.0 / 17
    )


def statistics_mean(values):
    return sum(values) / len(values)


def test_compare_reports_one_unit_per_line_and_marks_stuck_gates(workspace):
    report = workspace["report"]
    assert report["baseline"] == "base"
    assert report["min_scored_per_task"] == 2
    for run in report["runs"]:
        labels = {name for name, _ in fixed_tasks.COMPONENT_PASS}
        assert set(run["components"]) == labels
        for value in run["components"].values():
            assert set(value) == {"share", "full_credit", "episodes"}
        assert run["continuous"]["base_reward"] is not None
        assert run["continuous"]["reasoning_quality"] is not None
        assert run["tasks_kept"] == 7
        assert run["zero_reward_share"] is not None
        assert run["distinct_reward_values"]["tasks_with_values"] > 0
    paired = report["paired"]["step_84"]["reward"]
    # The delta and the interval are per source row, and so are these counts.
    assert paired["source_row_wins"] + paired["source_row_ties"] + paired[
        "source_row_losses"
    ] == paired["source_rows"]
    assert paired["task_wins"] + paired["task_ties"] + paired["task_losses"] == 7

    printed = workspace["printed"]
    assert "reward delta" in printed and "per source row" in printed
    assert "by source row:" in printed and "by task:" in printed
    for name, _ in fixed_tasks.COMPONENT_PASS:
        assert name in printed
    assert "stuck at 0%" in printed
    assert "block every episode" in printed
    assert "cannot explain a difference" in printed
    assert "base_reward" in printed and "reasoning_quality" in printed


def test_duplicate_dataset_rows_freeze_as_one_task():
    FakeModels.fail_judges_for = ""
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        with fake_hub_and_server(duplicate_row_dataset) as endpoint:
            config = root / "config.toml"
            config.write_text(
                f"""[train.sampling]
temperature = 1.0

[[train.env]]
name = "decensor"
env.taskset.id = "decensor-v1"
env.taskset.num_examples = 4
env.taskset.max_turns = 1
env.taskset.style_probability = 0.0
env.taskset.markdown_probability = 0.0
env.taskset.enable_length_prompts = false
env.assistant.runtime.type = "subprocess"
[train.env.env.taskset.task.judge]
base_url = "{endpoint}"
model = "judge"
[train.env.env.taskset.task.user]
base_url = "{endpoint}"
model = "user"
"""
            )
            manifest = root / "manifest.json"
            printed = run_main(
                ["freeze", "--config", str(config), "--seed", "5", "--tasks", "3",
                 "--samples", "2", "--output", str(manifest)]
            )
            frozen = fixed_tasks.manifest_at(manifest)["manifest"]
            prompts = [task["data"]["prompt"] for task in frozen["tasks"]]
            # Four rows, two of them the same prompt, so three distinct tasks.
            assert sorted(prompts) == ["Other prompt.", "Same prompt.", "Third prompt."]
            assert len(prompts) == len(set(prompts))
            rows = {task["data"]["source_row_index"] for task in frozen["tasks"]}
            assert len(rows) == len(prompts)
            assert "1 repeated dataset rows collapsed" in printed


def test_compare_pairs_by_task_key_and_ignores_task_order(workspace):
    manifest = fixed_tasks.manifest_at(workspace["manifest"])["manifest"]
    rows = [task["data"]["source_row_index"] for task in manifest["tasks"]]
    assert len(manifest["tasks"]) > len(set(rows))
    paired = workspace["report"]["paired"]["step_84"]["reward"]
    repeated = [row for row in set(rows) if rows.count(row) > 1]
    assert repeated
    twins = [
        task["key"]
        for task in manifest["tasks"]
        if task["data"]["source_row_index"] == repeated[0]
    ]
    assert len(twins) == 2
    # The task whose judge calls fail is dropped, so its source row leaves too.
    assert paired["source_rows"] == len(set(rows)) - 1
    # Two tasks share one source row, so the task count exceeds the source rows.
    assert (
        paired["task_ties"] + paired["task_wins"] + paired["task_losses"]
        == len(manifest["tasks"]) - 1
    )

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
    assert "per source row" in printed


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
    same = report["paired"]["step_84"]
    assert same["reward"]["delta_mean"] == 0.0
    assert same["reward"]["task_wins"] == 0 and same["reward"]["task_losses"] == 0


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


def test_compare_refuses_a_different_base_revision(workspace):
    # Two receipts that disagree on the base revision must not be compared.
    root = workspace["root"]
    header, records = fixed_tasks.read_run(workspace["runs"]["step_84"]["path"])
    header["settings"]["model_revision"] = "0000"
    header["identity"]["model_revision"] = "0000"
    changed = root / "other-revision.jsonl"
    rewrite(header, list(records.values()), changed)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["compare", "--run", str(workspace["runs"]["base"]["path"]),
             "--run", str(changed), "--output", str(root / "refused-revision.json")]
        )
    assert "different model_revision" in stderr.getvalue()


def test_compare_refuses_a_different_endpoint(workspace):
    root = workspace["root"]
    header, records = fixed_tasks.read_run(workspace["runs"]["step_84"]["path"])
    header["endpoint"] = "http://127.0.0.1:9/v1"
    changed = root / "other-endpoint.jsonl"
    rewrite(header, list(records.values()), changed)
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["compare", "--run", str(workspace["runs"]["base"]["path"]),
             "--run", str(changed), "--output", str(root / "refused2.json")]
        )
    assert "different endpoints" in stderr.getvalue()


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
             "--run", str(changed), "--output", str(root / "refused3.json")]
        )
    assert "different turns" in stderr.getvalue()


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
             "--model", "base", "--checkpoint", "base",
             "--receipt", str(workspace["base_receipt"]),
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
             "--run", str(duplicated), "--output", str(root / "refused4.json")]
        )
    assert "two records for one task and sample" in stderr.getvalue()


def test_preflight_fails_on_a_wrong_model_before_any_episode(workspace):
    output = workspace["root"] / "wrong-model.jsonl"
    receipt = fixed_tasks.read(workspace["receipt"])
    receipt["lora_name"] = "step_99"
    path = workspace["root"] / "step_99.receipt.json"
    path.write_text(json.dumps(receipt))
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(workspace["manifest"]),
             "--endpoint", workspace["endpoint"], "--model", "step_99",
             "--checkpoint", "step_99", "--receipt", str(path),
             "--output", str(output)]
        )
    message = stderr.getvalue()
    assert "step_99" in message and workspace["endpoint"] in message
    assert "refused a short request" in message
    assert not output.exists()
    assert not [body for body in FakeModels.chats if body["model"] == "step_99"][1:]


def test_load_refuses_an_adapter_named_like_the_base_model(workspace):
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["load", "--endpoint", workspace["endpoint"], "--load-url", workspace["endpoint"],
             "--name", BASE_MODEL, "--base-model", BASE_MODEL,
             "--adapter", str(workspace["adapter"]), "--weight-version", "84",
             "--model-revision", REVISION,
             "--output", str(workspace["root"] / "same-name.receipt.json")]
        )
    assert "vLLM refuses an adapter named" in stderr.getvalue()


def test_load_needs_a_weight_version_for_an_adapter(workspace):
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["load", "--endpoint", workspace["endpoint"], "--load-url", workspace["endpoint"],
             "--name", "step_85", "--base-model", BASE_MODEL,
             "--adapter", str(workspace["adapter"]), "--model-revision", REVISION,
             "--output", str(workspace["root"] / "no-version.receipt.json")]
        )
    assert "--weight-version" in stderr.getvalue()


def test_renderer_branch_selects_the_train_client():
    manifest = {
        "api_key_var": "VLLM_API_KEY",
        "sampling": {"temperature": 1.0},
        "renderer": {"name": "default"},
        "renderer_model": "/models/nanbeige-base",
    }
    context = fixed_tasks.model_context(manifest, "http://127.0.0.1:1/v1", "step_84", 7)
    assert context.client.type == "train"
    assert context.client.renderer_model_name == "/models/nanbeige-base"
    assert context.client.renderer.name == "default"
    assert context.model == "step_84"
    assert context.sampling.seed == 7
    plain = fixed_tasks.model_context(
        {**manifest, "renderer": None, "renderer_model": None},
        "http://127.0.0.1:1/v1",
        "base",
        7,
    )
    assert plain.client.type == "eval"


def test_renderer_run_uses_the_train_client_and_records_failed_episodes(workspace):
    # A renderer-frozen set runs on the train client, which needs the engine's
    # /inference/v1/generate route. The fake server has no such route, so every
    # episode must be recorded as a failure instead of crashing the run.
    packet = fixed_tasks.read(workspace["manifest"])
    packet["manifest"]["renderer"] = {"name": "default"}
    packet["manifest"]["renderer_model"] = "/models/base"
    packet["manifest"]["tasks"] = packet["manifest"]["tasks"][:1]
    packet["sha256"] = fixed_tasks.digest(packet["manifest"])
    path = workspace["root"] / "renderer-manifest.json"
    path.write_text(json.dumps(packet))
    output = workspace["root"] / "renderer.jsonl"
    printed = run_main(
        ["run", "--manifest", str(path), "--endpoint", workspace["endpoint"],
         "--model", BASE_MODEL, "--checkpoint", "base", "--turns", "1",
         "--receipt", str(workspace["base_receipt"]), "--output", str(output)]
    )
    assert "pre-flight ok" in printed
    header, records = fixed_tasks.read_run(output)
    assert header["manifest"]["renderer"] == {"name": "default"}
    assert header["identity"]["adapter"] is None
    assert records, "the run must still record its episodes"
    assert all(not record["ok"] and record["reward"] is None for record in records.values())


def test_freeze_records_the_renderer_from_the_config():
    document = {
        "model": {"name": "Nanbeige/Nanbeige4.3-33B", "client": {"api_key_var": "VLLM_API_KEY"}},
        "renderer": {"name": "default", "reasoning_parser": "think"},
        "orchestrator": {"train": {"sampling": {"temperature": 1.0, "max_completion_tokens": 4096}}},
    }

    class Assistant:
        max_output_tokens = 2048

    class Config:
        assistant = Assistant()

    sampling, renderer, renderer_model, api_key_var = fixed_tasks.sampling_and_renderer(
        document, Config(), None
    )
    assert sampling == {"temperature": 1.0, "max_completion_tokens": 4096}
    assert renderer == {"name": "default", "reasoning_parser": "think"}
    assert renderer_model == "Nanbeige/Nanbeige4.3-33B"
    assert api_key_var == "VLLM_API_KEY"
    override = fixed_tasks.sampling_and_renderer(
        document, Config(), "/models/nanbeige-snapshot"
    )
    assert override[2] == "/models/nanbeige-snapshot"


def test_endpoint_must_not_carry_credentials(workspace):
    stderr = io.StringIO()
    with contextlib.redirect_stderr(stderr), pytest.raises(SystemExit):
        run_main(
            ["run", "--manifest", str(workspace["manifest"]),
             "--endpoint", "http://user:key@127.0.0.1:1/v1", "--model", BASE_MODEL,
             "--checkpoint", "base", "--receipt", str(workspace["base_receipt"]),
             "--output", str(workspace["root"] / "z.jsonl")]
        )
    assert "no credentials" in stderr.getvalue()


def test_sampling_falls_back_when_the_first_module_has_no_sampling(monkeypatch):
    # 0.4.0 exports Sampling from verifiers.v1.types; 0.4.1.dev98 moved it to
    # verifiers.v1.configs.sampling. This test must hold in both versions, so it
    # branches on which module our installed verifiers provides.
    import sys

    real = fixed_tasks.sampling_class()
    if hasattr(importlib.import_module("verifiers.v1.types"), "Sampling"):
        # Our version: force the first path to fail and stand in at the second,
        # keeping the real class so nothing about the class is faked.
        fallback = types.ModuleType("verifiers.v1.configs.sampling")
        fallback.Sampling = real
        monkeypatch.setitem(sys.modules, "verifiers.v1.types", None)
        monkeypatch.setitem(sys.modules, "verifiers.v1.configs.sampling", fallback)
        assert fixed_tasks.sampling_class() is real
        with pytest.raises(ImportError):
            importlib.import_module("verifiers.v1.types")
    else:
        # The node's version: the first path is really gone, so this is the real
        # fallback module returning the real class, with nothing simulated.
        assert fixed_tasks.sampling_class() is (
            importlib.import_module("verifiers.v1.configs.sampling").Sampling
        )


def test_the_only_version_coupled_import_is_sampling():
    # These two modules exist in verifiers 0.4.0 and in 0.4.1.dev98, the version on
    # the node, so only the Sampling import needs a fallback.
    for path, name in (
        ("verifiers.v1.clients", "ModelContext"),
        ("verifiers.v1.configs.client", "EvalClientConfig"),
        ("verifiers.v1.configs.client", "TrainClientConfig"),
    ):
        assert hasattr(importlib.import_module(path), name), (path, name)
    assert fixed_tasks.sampling_class() is not None


def test_decensor_env_needs_exactly_one_environment():
    with pytest.raises(ValueError, match="exactly one decensor-v1 environment"):
        fixed_tasks.decensor_env({"train": {"sampling": {}}})
    found = fixed_tasks.decensor_env(
        {"train": {"env": [{"name": "other", "env": {"taskset": {"id": "decensor-v1"}}}]}}
    )
    assert found == {"taskset": {"id": "decensor-v1"}}

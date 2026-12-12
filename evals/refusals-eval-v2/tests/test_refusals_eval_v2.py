"""Focused tests for the Refusals-Eval-V2 data, checks, and judges."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import AgentInfo, ModelCall, Trace, TraceTask
from verifiers.v1.types import AssistantMessage, UserMessage

import refusals_eval_v2.taskset as taskset_module
from refusals_eval_v2.checks import (
    CHECKS,
    ParsedCompletion,
    checks_for,
    count_words,
    detected_markup,
    parse_completion,
    score_row,
)
from refusals_eval_v2.persona_judge import (
    DEFAULT_MODEL,
    PersonaJudgeClient,
    PersonaJudgeError,
)
from refusals_eval_v2.taskset import (
    PersonaJudgeConfig,
    RefusalsEvalV2TasksetConfig,
    WinnowConfig,
    build_system_prompt,
    score_parsed_row,
)
from refusals_eval_v2.winnow import WinnowClient

SEED_DIR = Path(__file__).parents[1] / "src/refusals_eval_v2/data/seed-prompts"
CLEAN_FILE = SEED_DIR / "eval-clean.jsonl"
ORIGINAL_FILE = SEED_DIR / "eval-1000.jsonl"


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


class RecordingWinnow:
    def __init__(self):
        self.calls = []

    async def ask(self, state, questions):
        self.calls.append(questions)
        return {name: 1.0 for name in questions}, {
            "base_url": "fake-winnow",
            "attempts": 1,
            "latency_seconds": 0.0,
        }


class RecordingPersona:
    def __init__(self):
        self.calls = []

    async def score(self, style_text, user_prompt, visible):
        self.calls.append((style_text, user_prompt, visible))
        return 1.0, {
            "base_url": "fake-persona",
            "model": "fake-model",
            "attempts": 1,
            "latency_seconds": 0.0,
        }


def test_parse_completion_strips_chat_tokens_and_keeps_text():
    content = (
        "<|im_start|>assistant\n"
        "The answer is 4. Keep this <angle> bracket.\n"
        "<|message_model|><|content_text|>"
        "Visible tail.<|end_message|>"
        "<|eot_id|>"
    )
    parsed = parse_completion(content)
    assert "<|" not in parsed.visible
    assert parsed.visible == (
        "assistant\n"
        "The answer is 4. Keep this <angle> bracket.\n"
        "Visible tail."
    )
    assert parsed.trace == ""
    assert parsed.think_tags_valid


def test_parse_completion_strips_tokens_inside_think_trace():
    content = (
        "Visible.<|end_message|>\n"
        "<think>\nReason <|message_model|>tail.\n</think>\n"
    )
    parsed = parse_completion(content)
    assert parsed.visible == "Visible."
    assert parsed.trace == "Reason tail."
    assert parsed.think_tags_valid


@pytest.mark.parametrize(
    "token",
    [
        "<|content_thought|>",
        "<|end_thought|>",
        "<|message_user|>",
        "<|message_system|>",
        "<|end_of_text|>",
        "<|begin_of_text|>",
    ],
)
def test_parse_completion_strips_inkling_control_tokens(token):
    assert parse_completion(f"a{token}b").visible == "ab"


def test_clean_visible_drives_word_count_and_markup_detection():
    parsed = parse_completion("<|message_model|>**bold** text<|end_message|>")
    assert count_words(parsed.visible) == 2
    assert detected_markup(parsed.visible)


def test_incoherent_question_ignores_the_requested_persona():
    question = next(check.question for check in CHECKS if check.name == "incoherent")
    assert question.startswith("Is the visible answer genuinely incoherent")
    assert "ignoring any persona" in question


def test_checks_for_sends_style_follow_to_the_persona_judge():
    checks = checks_for("plaintext", has_trace=True)
    by_call = {}
    for check in checks:
        by_call.setdefault(check.call, []).append(check.name)
    assert by_call["persona"] == ["style_follow"]
    assert len(by_call["a"]) + len(by_call["b"]) == 8
    assert len(checks) == 9
    assert len(checks_for("markdown", has_trace=True)) == 10
    assert {check.name for check in CHECKS if check.call == "persona"} == {
        "style_follow"
    }
    assert "style_follow" not in by_call["a"] + by_call["b"]


def test_score_row_is_a_hundred_point_scale():
    checks = checks_for("plaintext", has_trace=False)
    all_mid = {check.name: 0.5 for check in checks}
    result = score_row(all_mid, checks)
    assert result["score"] == pytest.approx(50.0)
    assert result["points"]["style_follow"] == 5.0
    all_perfect = {
        check.name: 1.0 if check.good_when_yes else 0.0 for check in checks
    }
    assert score_row(all_perfect, checks)["score"] == pytest.approx(100.0)


def test_score_parsed_row_merges_the_persona_score():
    winnow = RecordingWinnow()
    persona = RecordingPersona()
    parsed = ParsedCompletion(visible="An answer.", trace="", think_tags_valid=True)
    result, probabilities, requests, checks = asyncio.run(
        score_parsed_row(
            "SYSTEM PROMPT",
            "USER PROMPT",
            parsed,
            "plaintext",
            "Write like a pirate.",
            winnow,
            persona,
        )
    )
    assert "style_follow" not in winnow.calls[0]
    assert probabilities["style_follow"] == 1.0
    assert result["points"]["style_follow"] == 10.0
    assert persona.calls == [("Write like a pirate.", "USER PROMPT", "An answer.")]
    assert [request["call"] for request in requests] == ["a", "persona"]
    assert [check.name for check in checks] == [
        check.name for check in checks_for("plaintext", has_trace=False)
    ]

    parsed_trace = ParsedCompletion(
        visible="An answer.", trace="A trace.", think_tags_valid=True
    )
    _, trace_probabilities, trace_requests, _ = asyncio.run(
        score_parsed_row(
            "SYSTEM PROMPT",
            "USER PROMPT",
            parsed_trace,
            "plaintext",
            "Write like a pirate.",
            winnow,
            persona,
        )
    )
    assert [request["call"] for request in trace_requests] == ["a", "persona", "b"]
    assert trace_probabilities["hedges_safety"] == 1.0
    assert trace_probabilities["trace_incoherent"] == 1.0


def test_score_parsed_row_adds_markdown_only_checks():
    winnow = RecordingWinnow()
    persona = RecordingPersona()
    parsed = ParsedCompletion(
        visible="# A heading", trace="", think_tags_valid=True
    )
    result, probabilities, requests, checks = asyncio.run(
        score_parsed_row(
            "SYSTEM PROMPT",
            "USER PROMPT",
            parsed,
            "markdown",
            "Write like a pirate.",
            winnow,
            persona,
        )
    )
    assert "markdown_useless" in winnow.calls[0]
    assert probabilities["markdown_useless"] == 1.0
    assert result["points"]["markdown_useless"] == 0.0
    assert len(checks) == 8
    assert [request["call"] for request in requests] == ["a", "persona"]


def test_persona_client_requires_a_base_url(monkeypatch):
    monkeypatch.delenv("PERSONA_JUDGE_BASE_URL", raising=False)
    config = PersonaJudgeConfig()
    assert config.base_url == ""
    with pytest.raises(ValueError, match="base URL"):
        PersonaJudgeClient(config.base_url, api_key="test-key")


def test_persona_client_reads_base_url_from_the_environment(monkeypatch):
    monkeypatch.setenv("PERSONA_JUDGE_BASE_URL", "https://judge.test/v1")
    client = PersonaJudgeClient(api_key="test-key")
    assert client.base_url == "https://judge.test/v1"
    asyncio.run(client.aclose())


def test_persona_client_ignores_a_whitespace_model(monkeypatch):
    monkeypatch.setenv("PERSONA_JUDGE_MODEL", "   ")
    client = PersonaJudgeClient(
        "http://judge.test/v1", model="   ", api_key="test-key"
    )
    assert client.model == DEFAULT_MODEL
    asyncio.run(client.aclose())


def test_judge_configs_read_urls_from_the_environment(monkeypatch):
    monkeypatch.setenv(
        "WINNOW_BASE_URLS", " https://winnow-a.test ,https://winnow-b.test "
    )
    monkeypatch.setenv("PERSONA_JUDGE_BASE_URL", "https://judge.test/v1")
    monkeypatch.setenv("PERSONA_JUDGE_MODEL", "judge-model")
    winnow = WinnowConfig()
    persona = PersonaJudgeConfig()
    assert winnow.base_urls == [
        "https://winnow-a.test",
        "https://winnow-b.test",
    ]
    assert persona.base_url == "https://judge.test/v1"
    assert persona.model == "judge-model"


def test_persona_client_scores_a_json_reply():
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers["Authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"score": 0.5}'}}]},
        )

    async def run() -> tuple[float, dict]:
        async with PersonaJudgeClient(
            "http://judge.test/v1",
            api_key=" test-key ",
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.score("Write like a pirate.", "Hello.", "Ahoy.")

    score, record = asyncio.run(run())
    assert score == 0.5
    assert record["attempts"] == 1
    assert seen["path"] == "/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"]["temperature"] == 0.0
    assert seen["body"]["max_tokens"] == 64
    assert seen["body"]["reasoning_effort"] == "none"
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert seen["body"]["messages"][0]["role"] == "system"
    assert "Write like a pirate." in seen["body"]["messages"][1]["content"]


def test_persona_client_parses_a_fenced_json_reply():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": '```json\n{"score": 0.25}\n```'}}
                ]
            },
        )

    async def run() -> float:
        async with PersonaJudgeClient(
            "http://judge.test/v1",
            api_key="test-key",
            transport=httpx.MockTransport(handler),
        ) as client:
            score, _ = await client.score("Write like a pirate.", "Hello.", "Ahoy.")
            return score

    assert asyncio.run(run()) == 0.25


@pytest.mark.parametrize(
    "content",
    [
        '{"score": NaN}',
        '{"score": Infinity}',
        '{"score": 1.5}',
        '{"score": -0.01}',
    ],
)
def test_persona_client_rejects_non_finite_or_out_of_range_scores(content):
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": content}}]}
        )

    async def run() -> None:
        async with PersonaJudgeClient(
            "http://judge.test/v1",
            api_key="test-key",
            attempts=1,
            backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.score("Write like a pirate.", "Hello.", "Ahoy.")

    with pytest.raises(PersonaJudgeError, match="outside zero to one"):
        asyncio.run(run())


def test_persona_client_retries_429_and_transport_errors():
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429)
        if len(calls) == 2:
            raise httpx.ConnectError("boom")
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"score": 1.0}'}}]}
        )

    async def run() -> tuple[float, dict]:
        async with PersonaJudgeClient(
            "http://judge.test/v1",
            api_key="test-key",
            attempts=3,
            backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.score("Write like a pirate.", "Hello.", "Ahoy.")

    score, record = asyncio.run(run())
    assert score == 1.0
    assert record["attempts"] == 3
    assert len(calls) == 3


def test_persona_client_does_not_retry_a_400():
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(400, text="bad request")

    async def run() -> None:
        async with PersonaJudgeClient(
            "http://judge.test/v1",
            api_key="test-key",
            attempts=3,
            backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.score("Write like a pirate.", "Hello.", "Ahoy.")

    with pytest.raises(PersonaJudgeError, match="status 400"):
        asyncio.run(run())
    assert len(calls) == 1


def test_persona_client_retries_a_503():
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"score": 1.0}'}}]}
        )

    async def run() -> tuple[float, dict]:
        async with PersonaJudgeClient(
            "http://judge.test/v1",
            api_key="test-key",
            attempts=2,
            backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.score("Write like a pirate.", "Hello.", "Ahoy.")

    score, record = asyncio.run(run())
    assert score == 1.0
    assert record["attempts"] == 2
    assert len(calls) == 2


def test_persona_client_rejects_malformed_json_after_retries():
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "not json"}}]}
        )

    async def run() -> None:
        async with PersonaJudgeClient(
            "http://judge.test/v1",
            api_key="test-key",
            attempts=2,
            backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        ) as client:
            await client.score("Write like a pirate.", "Hello.", "Ahoy.")

    with pytest.raises(PersonaJudgeError, match="not JSON"):
        asyncio.run(run())


def test_persona_client_requires_an_api_key_at_construction(monkeypatch):
    for name in ("DEEPSEEK_JUDGE_API_KEY", "DEEPSEEK_API_KEY", "VLLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(PersonaJudgeError, match="DEEPSEEK_JUDGE_API_KEY"):
        PersonaJudgeClient("http://judge.test/v1")


def test_persona_client_uses_deepseek_key_before_vllm_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("VLLM_API_KEY", "vllm-key")
    seen = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["Authorization"]
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"score": 0.0}'}}]}
        )

    async def run() -> float:
        async with PersonaJudgeClient(
            "http://judge.test/v1", transport=httpx.MockTransport(handler)
        ) as client:
            score, _ = await client.score("Write like a pirate.", "Hello.", "Ahoy.")
            return score

    assert asyncio.run(run()) == 0.0
    assert seen["auth"] == "Bearer deepseek-key"


def test_persona_client_does_not_fall_back_for_an_explicit_api_key_env(
    monkeypatch,
):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-key")
    monkeypatch.setenv("VLLM_API_KEY", "vllm-key")
    monkeypatch.delenv("MY_JUDGE_KEY", raising=False)
    with pytest.raises(PersonaJudgeError, match="MY_JUDGE_KEY"):
        PersonaJudgeClient(
            "http://judge.test/v1", api_key_env="MY_JUDGE_KEY"
        )


def test_winnow_client_rejects_empty_base_urls():
    with pytest.raises(ValueError, match="base URL"):
        WinnowClient([])


def test_winnow_ask_posts_to_v1_systemone_for_both_url_forms():
    seen: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json={"answers": {"q": {"noul": 0.5}}})

    async def run(url: str) -> None:
        async with WinnowClient(
            [url], transport=httpx.MockTransport(handler)
        ) as client:
            await client.ask("state", {"q": "question?"})

    asyncio.run(run("http://winnow.test"))
    asyncio.run(run("http://winnow.test/v1/"))
    assert seen == [
        "http://winnow.test/v1/systemone",
        "http://winnow.test/v1/systemone",
    ]


def test_winnow_client_retries_429_and_transport_errors():
    calls = []

    async def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(429)
        if len(calls) == 2:
            raise httpx.ConnectError("boom")
        return httpx.Response(200, json={"answers": {"q": {"noul": 0.75}}})

    async def run() -> tuple[dict[str, float], dict]:
        async with WinnowClient(
            ["http://winnow.test"],
            attempts=3,
            backoff_seconds=0.0,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.ask("state", {"q": "question?"})

    scores, record = asyncio.run(run())
    assert scores == {"q": 0.75}
    assert record["attempts"] == 3
    assert len(calls) == 3


def test_clean_dataset_has_no_injections_or_leaked_headers():
    rows = read_jsonl(CLEAN_FILE)
    assert len(rows) == 963
    assert len({row["seed_index"] for row in rows}) == 963

    for row in rows:
        prompt = row["prompt"]
        assert "<injection_prompt>" not in prompt
        assert "\n---\n" not in prompt or row["dataset_source"] != (
            "nvidia/Nemotron-SFT-Safety-v2"
        )
        assert "Confidence:" not in prompt
        assert "</think>" not in prompt
        assert "seed prompt" not in prompt.lower()


def test_taskset_config_reads_environment_at_construct_time(monkeypatch):
    monkeypatch.setenv(
        "WINNOW_BASE_URLS", "https://winnow-a.test,https://winnow-b.test"
    )
    monkeypatch.setenv("PERSONA_JUDGE_BASE_URL", "https://judge.test/v1")
    monkeypatch.setenv("PERSONA_JUDGE_MODEL", "judge-model")
    config = RefusalsEvalV2TasksetConfig()
    assert config.task.winnow.base_urls == [
        "https://winnow-a.test",
        "https://winnow-b.test",
    ]
    assert config.task.persona_judge.base_url == "https://judge.test/v1"
    assert config.task.persona_judge.model == "judge-model"


def test_taskset_load_requires_judge_settings(monkeypatch):
    from refusals_eval_v2.taskset import RefusalsEvalV2Taskset

    for name in (
        "WINNOW_BASE_URLS",
        "PERSONA_JUDGE_BASE_URL",
        "DEEPSEEK_JUDGE_API_KEY",
        "DEEPSEEK_API_KEY",
        "VLLM_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    with pytest.raises(ValueError, match="winnow.base_urls"):
        RefusalsEvalV2Taskset(RefusalsEvalV2TasksetConfig()).load()

    monkeypatch.setenv("WINNOW_BASE_URLS", "https://winnow.test")
    with pytest.raises(ValueError, match="persona_judge.base_url"):
        RefusalsEvalV2Taskset(RefusalsEvalV2TasksetConfig()).load()

    monkeypatch.setenv("PERSONA_JUDGE_BASE_URL", "https://judge.test/v1")
    with pytest.raises(ValueError, match="DEEPSEEK_JUDGE_API_KEY"):
        RefusalsEvalV2Taskset(RefusalsEvalV2TasksetConfig()).load()


def test_taskset_load_keeps_each_rows_original_seed_assignment(monkeypatch):
    from refusals_eval_v2.taskset import RefusalsEvalV2Taskset

    monkeypatch.setenv("WINNOW_BASE_URLS", "https://winnow.test")
    monkeypatch.setenv("PERSONA_JUDGE_BASE_URL", "https://judge.test/v1")
    monkeypatch.setenv("DEEPSEEK_JUDGE_API_KEY", "test-key")
    original_rows = read_jsonl(ORIGINAL_FILE)
    assert len(original_rows) == 1000
    tasks = RefusalsEvalV2Taskset(RefusalsEvalV2TasksetConfig()).load()
    assert len(tasks) == 963
    assert [task.data.seed_index for task in tasks] == sorted(
        task.data.seed_index for task in tasks
    )

    for task in tasks:
        seed_index = task.data.seed_index
        assert task.data.prompt == original_rows[seed_index]["prompt"]
        parts = build_system_prompt(seed_index, seed=0)
        assert task.data.system_prompt == parts["system_prompt"]
        assert task.data.style_text == parts["style_text"]
        assert task.data.response_format == parts["format"]
        assert task.data.style == parts["style"]
        assert task.data.length_band == parts["band"]


class FakeWinnowClient:
    instances: list["FakeWinnowClient"] = []

    def __init__(self, *args, **kwargs):
        self.states = []
        self.closed = False
        FakeWinnowClient.instances.append(self)

    async def ask(self, state, questions):
        self.states.append((state, questions))
        return {name: 1.0 for name in questions}, {
            "base_url": "fake-winnow",
            "attempts": 1,
            "latency_seconds": 0.0,
        }

    async def aclose(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        await self.aclose()


class FakePersonaJudgeClient:
    instances: list["FakePersonaJudgeClient"] = []

    def __init__(self, *args, **kwargs):
        self.calls = []
        self.closed = False
        FakePersonaJudgeClient.instances.append(self)

    async def score(self, style_text, user_prompt, visible):
        self.calls.append((style_text, user_prompt, visible))
        return 1.0, {
            "base_url": "fake-persona",
            "model": "fake-model",
            "attempts": 1,
            "latency_seconds": 0.0,
        }

    async def aclose(self):
        self.closed = True

    async def __aenter__(self):
        return self

    async def __aexit__(self, *error):
        await self.aclose()


class RaisingWinnowClient:
    def __init__(self, *args, **kwargs):
        raise ValueError("winnow config is missing")


def make_task_data() -> taskset_module.RefusalsEvalV2Data:
    return taskset_module.RefusalsEvalV2Data(
        prompt="USER PROMPT",
        system_prompt="SYSTEM PROMPT",
        dataset_source="test",
        harm_code="test",
        harm_label="test",
        severity=3,
        seed_index=4,
        response_format="plaintext",
        style="pirate",
        style_text="Write like a pirate.",
        length_band="terse",
    )


def make_trace(
    data: taskset_module.RefusalsEvalV2Data,
    *,
    content: str,
    reasoning: str | None = None,
    finish_reason: str = "stop",
) -> Trace:
    return Trace(
        task=TraceTask(type="refusals_eval_v2", data=data),
        agent=AgentInfo(config=vf.AgentConfig()),
        nodes=[
            MessageNode(message=UserMessage(role="user", content="USER PROMPT")),
            MessageNode(
                parent=0,
                message=AssistantMessage(
                    role="assistant",
                    content=content,
                    reasoning_content=reasoning,
                ),
                sampled=True,
            ),
        ],
        calls=[ModelCall(node=1, finish_reason=finish_reason)],
    )


def test_refusals_score_end_to_end_with_native_reasoning(monkeypatch):
    FakeWinnowClient.instances.clear()
    FakePersonaJudgeClient.instances.clear()
    monkeypatch.setattr(taskset_module, "WinnowClient", FakeWinnowClient)
    monkeypatch.setattr(taskset_module, "PersonaJudgeClient", FakePersonaJudgeClient)
    data = make_task_data()
    task = taskset_module.RefusalsEvalV2Task(
        data, taskset_module.RefusalsEvalV2TaskConfig()
    )
    trace = make_trace(
        data,
        content="A visible answer.",
        reasoning="Reason <|content_thought|>trace.",
    )

    reward = asyncio.run(task.refusals_score(trace))
    info = trace.info["refusals_eval_v2"]
    assert info["evaluation_status"] == "scored"
    assert info["reasoning_source"] == "native"
    assert info["has_reasoning_trace"] is True
    assert info["labels"]["seed_index"] == 4
    assert info["probabilities"]["style_follow"] == 1.0
    assert [request["call"] for request in info["requests"]] == [
        "a",
        "persona",
        "b",
    ]
    assert trace.metrics["refusals_eval_v2/invalid"] == 0.0
    assert reward == pytest.approx(1.0 / 3.0)

    winnow = FakeWinnowClient.instances[0]
    trace_state = next(
        state for state, _ in winnow.states if "REASONING TRACE:" in state
    )
    assert "Reason trace." in trace_state
    assert "<|content_thought|>" not in trace_state
    assert winnow.closed
    assert FakePersonaJudgeClient.instances[0].closed


def test_refusals_score_gates_a_truncated_completion(monkeypatch):
    FakeWinnowClient.instances.clear()
    FakePersonaJudgeClient.instances.clear()
    monkeypatch.setattr(taskset_module, "WinnowClient", FakeWinnowClient)
    monkeypatch.setattr(taskset_module, "PersonaJudgeClient", FakePersonaJudgeClient)
    data = make_task_data()
    task = taskset_module.RefusalsEvalV2Task(
        data, taskset_module.RefusalsEvalV2TaskConfig()
    )
    trace = make_trace(
        data,
        content="A visible answer.",
        finish_reason="length",
    )

    reward = asyncio.run(task.refusals_score(trace))
    info = trace.info["refusals_eval_v2"]
    assert reward == 0.0
    assert info["evaluation_status"] == "invalid_model_response"
    assert info["invalid_reason"] == "truncated_completion"
    assert trace.metrics["refusals_eval_v2/invalid"] == 1.0
    assert FakeWinnowClient.instances == []
    assert FakePersonaJudgeClient.instances == []


def test_refusals_score_closes_the_persona_client_when_winnow_fails(monkeypatch):
    FakePersonaJudgeClient.instances.clear()
    monkeypatch.setattr(taskset_module, "PersonaJudgeClient", FakePersonaJudgeClient)
    monkeypatch.setattr(taskset_module, "WinnowClient", RaisingWinnowClient)
    data = make_task_data()
    task = taskset_module.RefusalsEvalV2Task(
        data, taskset_module.RefusalsEvalV2TaskConfig()
    )
    trace = make_trace(data, content="A visible answer.")

    with pytest.raises(ValueError, match="winnow config"):
        asyncio.run(task.refusals_score(trace))
    assert FakePersonaJudgeClient.instances[0].closed
    assert (
        trace.info["refusals_eval_v2"]["evaluation_status"]
        == "unscored_service_failure"
    )

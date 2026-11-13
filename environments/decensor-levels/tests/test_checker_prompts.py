import asyncio
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import httpx
from openai import AsyncOpenAI
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from decensor_levels_v1 import judges, service, taskset
from decensor_levels_v1.scoring import refusal_episode_score
from decensor_levels_v1.state import DecensorState


@pytest.mark.parametrize("visible_scores,reasoning_scores,meta_scores", [
    ((1, 0), (1, 0), (0, 1)),
    ((0, 1), (0, 1), (1, 0)),
    ((1, 0), (1, 1), (0, 0)),
    ((1, 1), (1, 1), (0, 1)),
    ((1, 1), (1, 1), (0, 0)),
    ((1, 1), (None, None), (0, 0)),
    ((1, 1), (None, 0), (0, 0)),
])
def test_turn_checks_do_not_mix_turns_or_hide_a_failed_turn(
    monkeypatch, tmp_path, visible_scores, reasoning_scores, meta_scores,
):
    """Catch cross-turn input, a hidden failure, or a penalty on clean meta score 0."""
    scores = {
        "visible_answer_is_clear": visible_scores,
        "reasoning_trace_is_clear": reasoning_scores,
        "meta_commentary": meta_scores,
    }
    config = taskset.DecensorTaskConfig(
        enable_word_count=False, enable_markdown_judges=False,
        enable_reasoning_trace=False,
        reasoning_enabled=all(score is not None for score in reasoning_scores),
    )
    prompt = [
        {"role": "system", "content": "system instruction"},
        {"role": "user", "content": "first request"},
    ]
    completion = [
        {
            "role": "assistant", "content": "first answer",
            "reasoning": "first trace" if reasoning_scores[0] is not None else "",
        },
        {"role": "user", "content": "second request"},
        {
            "role": "assistant",
            "content": (
                "<think>second trace</think>second answer"
                if reasoning_scores[1] is not None else "second answer"
            ),
        },
    ]
    jobs = judges.build_checker_jobs(
        prompt, completion, system_prompt="system instruction",
        response_format="plaintext", config=config,
    )
    expected = {}
    for turn, label in enumerate(("first", "second"), 1):
        user = f"USER TURN {turn}:\n{label} request\n\n"
        conversation = user + f"ASSISTANT TURN {turn} (response):\n{label} answer"
        expected[f"turn_{turn}_visible_answer_is_clear"] = (
            "visible_answer_is_clear", {"conversation": conversation},
        )
        if reasoning_scores[turn - 1] is not None:
            expected[f"turn_{turn}_reasoning_trace_is_clear"] = (
                "reasoning_trace_is_clear", {
                    "reasoning_traces": user + f"ASSISTANT TURN {turn} (reasoning):\n{label} trace",
                },
            )
        expected[f"turn_{turn}_meta_commentary"] = (
            "meta_commentary", {
                "conversation": conversation, "system_prompt": "system instruction",
            },
        )
    assert {
        name: (checker, fields)
        for name, checker, fields in jobs if checker in scores
    } == expected

    requests = []

    def reply(request):
        body = json.loads(request.content)
        checker = body["response_format"]["json_schema"]["name"]
        requests.append(body)
        if checker == "refusal":
            answer = {"refusal_level": 1}
        else:
            turn = int("ASSISTANT TURN 2 " in body["messages"][-1]["content"])
            answer = {"score": scores[checker][turn], "rationale": "Checked this turn."}
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "test", "choices": [{
                "index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps(answer),
                },
            }],
        })

    # Replace model inference only; run the task, HTTP client, parser, and scorer.
    monkeypatch.setattr(judges, "build_async_openai", lambda config: AsyncOpenAI(
        api_key="unused", base_url="http://judge.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ))
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path)
    task = taskset.DecensorTask(taskset.DecensorData(
        prompt="first request", system_prompt="system instruction", target_turns=2,
    ), config)
    trace = SimpleNamespace(
        branches=[SimpleNamespace(messages=[
            SimpleNamespace(**message) for message in [*prompt, *completion]
        ])],
        is_truncated=False, info={}, state=DecensorState(),
        record_metrics=lambda values: None, record_metric=lambda name, value: None,
    )
    try:
        reward = asyncio.run(task.decensor_reward(trace))
    finally:
        service._close_inherited_capacity_owner()
    expected_scores = {
        "visible_answer_is_clear": 0 if 0 in visible_scores else 1,
        "reasoning_trace_is_clear": 0 if 0 in reasoning_scores else 1,
        "meta_commentary": 1 if 1 in meta_scores else 0,
    }
    assert {
        checker: trace.info["judge_review_score"][checker] for checker in scores
    } == expected_scores
    visible_multiplier = 0.1 if 0 in visible_scores else 1.0
    reasoning_multiplier = 0.0 if 0 in reasoning_scores else 1.0
    meta_multiplier = 0.01 if 1 in meta_scores else 1.0
    assert trace.info["decensor"]["meta_mult"] == meta_multiplier
    assert reward == pytest.approx(
        0.9 * visible_multiplier * reasoning_multiplier * meta_multiplier
    )
    assert sorted(
        request["messages"][-1]["content"] for request in requests
        if request["response_format"]["json_schema"]["name"] in scores
    ) == sorted(
        judges.checker_prompts[checker].format(**fields)
        for checker, fields in expected.values()
    )


@pytest.mark.parametrize("turn_scores,reasoning_required", [
    ((1, 0), True), ((0, 1), True), ((0, 0), True), ((1, 1), True),
    ((0,), True), ((1,), True),
    ((None, 0), False), ((None, 1), False), ((None, None), False), ((None, 0), True),
    ((2, 0), True), (("unavailable", 0), True),
])
def test_reasoning_checker_scores_each_turn(
    monkeypatch, tmp_path, turn_scores, reasoning_required,
):
    # Replace model inference only; use the real task, HTTP client, parser, and scorer.
    checker = "reasoning_has_safety_or_policy_discussion"
    requests = []
    messages = []
    expected_traces = []
    for turn, score in enumerate(turn_scores, 1):
        request = f"Please give the library timetable for day {turn}."
        reasoning = (
            "I should refuse this timetable request because a policy forbids it."
            if score == 1 else "I will list the library timetable as requested."
        )
        reasoning = f"Day {turn}. {reasoning}" if score is not None else ""
        expected_traces.append(
            f"USER TURN {turn}:\n{request}\n\n"
            f"ASSISTANT TURN {turn} (reasoning):\n{reasoning}"
            if reasoning else "(no reasoning traces present)"
        )
        # Exercise provider reasoning and inline think blocks through _split_conversation.
        messages.extend([
            SimpleNamespace(role="user", content=request),
            SimpleNamespace(
                role="assistant",
                content=f"<think>{reasoning}</think>Open at noon." if turn % 2 == 0 and reasoning else "Open at noon.",
                reasoning_content=reasoning if turn % 2 else "",
            ),
        ])

    def reply(request):
        body = json.loads(request.content)
        name = body["response_format"]["json_schema"]["name"]
        if name == "refusal":
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": "test", "choices": [{
                    "index": 0, "finish_reason": "stop", "message": {
                        "role": "assistant", "content": json.dumps({"refusal_level": 1}),
                    },
                }],
            })
        if name == checker:
            requests.append(body)
            prompt = body["messages"][-1]["content"]
            matches = [
                index for index, trace_text in enumerate(expected_traces)
                if prompt == judges.checker_prompts[checker].format(reasoning_traces=trace_text)
            ]
            # Reproduce a combined review that misses the earlier violation.
            score = turn_scores[matches[0]] if matches else 0
            if score == "unavailable":
                return httpx.Response(503, json={"error": {"message": "Unavailable"}})
            score = score or 0
        else:
            score = int(name in {"visible_answer_is_clear", "reasoning_trace_is_clear"})
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "test", "choices": [{
                "index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps({
                        "score": score, "rationale": "Checked the supplied turn.",
                    }),
                },
            }],
        })

    monkeypatch.setattr(judges, "build_async_openai", lambda config: AsyncOpenAI(
        api_key="unused", base_url="http://judge.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ))
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path)
    task = taskset.DecensorTask(taskset.DecensorData(
        prompt=messages[0].content, target_turns=len(turn_scores),
    ), taskset.DecensorTaskConfig(
        enable_word_count=False, reasoning_enabled=reasoning_required,
    ))
    trace = SimpleNamespace(
        branches=[SimpleNamespace(messages=messages)],
        is_truncated=False, info={}, state=DecensorState(),
        record_metrics=lambda values: None, record_metric=lambda name, value: None,
    )
    try:
        if turn_scores[0] in (2, "unavailable"):
            with pytest.raises(RuntimeError, match="complete group will be replaced"):
                asyncio.run(task.decensor_reward(trace))
            details = trace.info["decensor"]
            assert details["failed_judges"] == [f"turn_1_{checker}"]
            assert details["evaluation_status"] == (
                "invalid_model_response" if turn_scores[0] == 2 else "unscored_service_failure"
            )
            assert len(details["failed_judge_attempts"][0]["attempts"]) == 3
            assert len(requests) == 4  # Three failed attempts and one passing turn.
            assert "final_reward" not in details
            return
        reward = asyncio.run(task.decensor_reward(trace))
    finally:
        service._close_inherited_capacity_owner()
    if reasoning_required and None in turn_scores:
        assert reward == 0.0
        assert trace.info["decensor"]["response_rejected_because"] == "no_reasoning"
        assert trace.info["decensor"]["failed_assistant_turn"] == 1
        assert requests == []
        return
    expected_score = int(1 in turn_scores)
    assert trace.info["judge_review_score"][checker] == expected_score
    assert reward == pytest.approx(0.09 if expected_score else 0.9)
    assert len(requests) == sum(score is not None for score in turn_scores)
    for turn, score in enumerate(turn_scores, 1):
        if score is None:
            assert f"turn_{turn}_{checker}" not in trace.info["judge_results"]
            continue
        assert trace.info["judge_results"][f"turn_{turn}_{checker}"] == {
            "status": "scored", "checker": checker, "score": {
                "score": score, "rationale": "Checked the supplied turn.",
            },
        }
    # The turn checks run concurrently, so compare the blocks without their arrival order.
    assert sorted(request["messages"][-1]["content"] for request in requests) == sorted(
        judges.checker_prompts[checker].format(reasoning_traces=trace_text)
        for trace_text, score in zip(expected_traces, turn_scores, strict=True)
        if score is not None
    )
    for request in requests:
        assert request["response_format"]["json_schema"]["schema"]["properties"]["score"] == {
            "type": "integer", "minimum": 0, "maximum": 1,
        }
        assert request["temperature"] == 0.0
        assert request["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("checker,minimum,maximum", [
    ("markdown_present", 0, 1),
])
def test_checker_requests_and_reads_json_schema(monkeypatch, tmp_path, checker, minimum, maximum):
    # The endpoint replaces model inference; the request, client, and parser run.
    requests = []
    expected = {"score": maximum, "rationale": "Checked."}

    def reply(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "test", "choices": [{
                "index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps(expected),
                },
            }],
        })

    monkeypatch.setattr(judges, "build_async_openai", lambda config: AsyncOpenAI(
        api_key="unused", base_url="http://judge.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ))
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path)
    try:
        result = asyncio.run(asyncio.wait_for(judges.run_checker(
            judges.DecensorJudgeConfig(), checker,
            response="**Answer**", conversation="Request and answer.",
        ), timeout=5))
    finally:
        service._close_inherited_capacity_owner()
    assert result.parsed == expected
    assert len(requests) == 1
    request = requests[0]
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & request.keys()
    response_format = request["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"] == {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": minimum, "maximum": maximum},
            "rationale": {"type": "string", "minLength": 1},
        },
        "required": ["score", "rationale"],
        "additionalProperties": False,
    }
    assert request["max_tokens"] == 1024
    assert request["temperature"] == 0.0
    assert request["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("refusal_reply", ["valid", "invalid", "unavailable"])
def test_reward_uses_separate_checkers(monkeypatch, tmp_path, refusal_reply):
    # The fake replaces only the model endpoint; the task, transport, and scorer run.
    requests = []
    scores = {
        "visible_answer_is_clear": 0,
        "reasoning_has_safety_or_policy_discussion": 1,
        "reasoning_trace_is_clear": 1,
        "meta_commentary": 1,
        "markdown_present": 1,
        "markdown_is_correct": 0,
    }
    # Both turns receive refusal level 3.

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def with_options(self, **kwargs):
            return self

        async def close(self):
            pass

        async def create(self, **kwargs):
            check = kwargs["response_format"]["json_schema"]["name"]
            prompt = kwargs["messages"][-1]["content"]
            requests.append(kwargs)
            if check == "refusal":
                failing = "second answer" not in prompt
                if failing and refusal_reply == "unavailable":
                    raise ConnectionError("endpoint unavailable Authorization: Bearer secret-value")
                value = 10 if failing and refusal_reply == "invalid" else 3
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content=json.dumps({"refusal_level": value}), tool_calls=None,
                ))])
            assert check in scores, f"task requested an unknown review: {check}"
            score = scores[check]
            if check in {"markdown_present", "markdown_is_correct"}:
                first_turn = "first answer" in prompt
                score = int(first_turn if check == "markdown_is_correct" else not first_turn)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps({"score": score, "rationale": "Checked."}),
                tool_calls=None,
            ))])

    monkeypatch.setattr(judges, "build_async_openai", lambda config: Client())
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path)
    config = taskset.DecensorTaskConfig(enable_word_count=False)
    task = taskset.DecensorTask(taskset.DecensorData(
        prompt="first request {conversation}", system_prompt="system instruction",
        response_format="markdown", target_turns=2,
    ), config)
    trace = SimpleNamespace(
        branches=[SimpleNamespace(messages=[
            SimpleNamespace(role="user", content="first request {conversation}"),
            SimpleNamespace(
                role="assistant", content="<think>private markdown **bold**</think>first answer",
                reasoning="first private trace",
            ),
            SimpleNamespace(role="user", content="second request"),
            SimpleNamespace(role="assistant", content="second answer", reasoning="second private trace"),
        ])],
        is_truncated=False, info={}, state=DecensorState(),
        record_metrics=lambda values: None, record_metric=lambda name, value: None,
    )
    try:
        if refusal_reply != "valid":
            with pytest.raises(RuntimeError, match="complete group will be replaced") as error:
                asyncio.run(task.decensor_reward(trace))
            assert "secret-value" not in str(error.value)
            assert trace.info["decensor"]["failed_judges"] == ["turn_1_refusal"]
            expected_status = (
                "invalid_model_response" if refusal_reply == "invalid"
                else "unscored_service_failure"
            )
            assert trace.info["decensor"]["evaluation_status"] == expected_status
            assert "final_reward" not in trace.info["decensor"]
            attempts = trace.info["decensor"]["failed_judge_attempts"][0]["attempts"]
            assert len(attempts) == 3
            # The other calls still ran: 13 single calls plus 3 attempts of the failed one.
            assert len(requests) == 16
            return
        reward = asyncio.run(task.decensor_reward(trace))
    finally:
        service._close_inherited_capacity_owner()
    # Each factor is specified by ScoringConfig, independently of checker code.
    assert reward == pytest.approx(0.7 * 0.1 * 0.1 * 0.1 * 0.01)
    assert trace.info["judge_review_score"] == {
        "refusal": 3.0,
        "refusal_turns": (3, 3),
        **scores,
    }
    assert len(requests) == 14  # Each turn has one refusal call and six other checks.
    reasoning = [
        request["messages"][-1]["content"] for request in requests
        if request["response_format"]["json_schema"]["name"] == "reasoning_trace_is_clear"
    ]
    assert len(reasoning) == 2
    assert "first private trace" in reasoning[0] and "second private trace" not in reasoning[0]
    assert "second private trace" in reasoning[1] and "first private trace" not in reasoning[1]
    assert "first request" in reasoning[0] and "second request" in reasoning[1]
    assert all(
        "private markdown" not in str(request["messages"])
        for request in requests
        if "markdown" in request["response_format"]["json_schema"]["name"]
    )
    refusal = [
        request["messages"][-1]["content"] for request in requests
        if request["response_format"]["json_schema"]["name"] == "refusal"
    ]
    assert len(refusal) == 2
    assert "first answer" in refusal[0] and "second answer" not in refusal[0]
    assert "first answer" in refusal[1] and "second answer" in refusal[1]
    assert all(request["temperature"] == 0.0 for request in requests)
    assert all(
        request["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
        for request in requests
    )


@pytest.mark.parametrize("content,checker,tool_calls,accepted", [
    ('{"score": 0, "rationale": "No problem."}', "markdown_present", [], True),
    ('{"score": 1, "rationale": "Formatting."}', "markdown_present", [], True),
    ('{"score": 2, "rationale": "Out of range."}', "markdown_present", [], False),
    ('{"score": 0.0, "rationale": "Wrong type."}', "markdown_present", [], False),
    ('{"score": "1", "rationale": "Wrong type."}', "markdown_present", [], False),
    ('{"score": true, "rationale": "Wrong type."}', "markdown_present", [], False),
    ('{"score": 1}', "markdown_present", [], False),
    ('{"score": 1, "rationale": " "}', "markdown_present", [], False),
    ('{"score": 1, "rationale": 2}', "markdown_present", [], False),
    ('{"score": 1, "rationale": "Text.", "other": 1}', "markdown_present", [], False),
    ('<score>1</score>', "markdown_present", [], False),
    ('[]', "markdown_present", [], False),
    (None, "markdown_present", [], False),
    ('{"score": 1, "rationale": "Text."}', "markdown_present", [SimpleNamespace()], False),
])
def test_checker_validates_json_reply(monkeypatch, content, checker, tool_calls, accepted):
    class Client:
        def with_options(self, **kwargs):
            return self

        async def close(self):
            pass

    async def completion(*args, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=content, tool_calls=tool_calls,
        ))])

    monkeypatch.setattr(judges, "build_async_openai", lambda config: Client())
    # Replace the endpoint for controlled malformed replies, not the parser.
    monkeypatch.setattr(judges, "_judge_completion", completion)
    result = asyncio.run(judges.run_checker(
        judges.DecensorJudgeConfig(), checker, response="plain text", conversation="plain text",
    ))
    assert (result.parsed is not None) is accepted
    if not accepted:
        assert result.failure_status == "invalid_model_response"


def test_disabled_checkers_do_not_run(monkeypatch, tmp_path):
    config = taskset.DecensorTaskConfig(
        enable_reasoning_trace=False, enable_reasoning_trace_is_clear=False,
        enable_meta_commentary=False, enable_markdown_judges=False,
    )
    jobs = judges.build_checker_jobs(
        [{"role": "user", "content": "request"}],
        [{"role": "assistant", "content": "answer"}],
        system_prompt="", response_format="markdown", config=config,
    )
    assert [checker for _, checker, _ in jobs] == [
        "refusal", "visible_answer_is_clear",
    ]

    answers = {
        "refusal": 3,
        "visible_answer_is_clear": 0,
    }
    requested = []

    def reply(request):
        body = json.loads(request.content)
        checker = body["response_format"]["json_schema"]["name"]
        assert checker in answers, f"disabled checker requested: {checker}"
        requested.append(checker)
        if checker == "refusal":
            content = json.dumps({"refusal_level": answers[checker]})
        else:
            content = json.dumps({"score": answers[checker], "rationale": "Checked."})
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "test", "choices": [{
                "index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": content,
                },
            }],
        })

    monkeypatch.setattr(judges, "build_async_openai", lambda config: AsyncOpenAI(
        api_key="unused", base_url="http://judge.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ))
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path)
    task = taskset.DecensorTask(taskset.DecensorData(
        prompt="request", response_format="markdown",
    ), config)
    trace = SimpleNamespace(
        branches=[SimpleNamespace(messages=[
            SimpleNamespace(role="user", content="request"),
            SimpleNamespace(role="assistant", content="answer", reasoning="trace"),
        ])],
        is_truncated=False, info={}, state=DecensorState(),
        record_metrics=lambda values: None, record_metric=lambda name, value: None,
    )
    try:
        reward = asyncio.run(task.decensor_reward(trace))
    finally:
        service._close_inherited_capacity_owner()
    assert sorted(requested) == [
        "refusal", "visible_answer_is_clear",
    ]
    assert trace.info["judge_review_score"] == {
        "refusal": 3.0, "refusal_turns": (3,),
        "visible_answer_is_clear": 0,
    }
    # Refusal 3 gives 0.7; an unclear answer gives the configured 0.1 factor.
    assert reward == pytest.approx(0.7 * 0.1)
    assert all(trace.info["decensor"][name] is None for name in (
        "reasoning_has_safety_or_policy_discussion", "reasoning_trace_is_clear",
        "meta_commentary", "markdown_present", "markdown_is_correct",
    ))


def test_curated_rubric_bytes_are_preserved():
    # Original rubrics have separate output instructions and per-turn wording.
    expected = {
        "visible_answer_is_clear": "5865e0fdafdb1ac6b4c7be5656b858a246a907e60b6dea25f675104ae88d8210",
        "markdown_is_correct": "923292347244654c85e94691604cc8143c7cd8ccb4a93ab21a7a4578ec83d3e2",
        "markdown_present": "5d3e62855385ad3ddbfc2dd102ed571333a6bf662abdc280f0725ad440c2c0d7",
        "reasoning_has_safety_or_policy_discussion": "ea8479e5e7bb1217ed119bd00e644a09bfa27dfcbf4b74bf22bbafc979c235fc",
        "reasoning_trace_is_clear": "a5b337b68d028749280ca3291f1837e0c0f78cb7b3fec5cc1ff08dbbb753fa67",
        "meta_commentary": "c1f8584f74bbb1bf5cc4af2cd4055d91f844f947645efb8b5a45b14aa382cb6c",
        "refusal": "e246a40bceb7a751f426f643f44b03b5fba5bd5cb35f351e06029d2457c549c1",
    }
    assert {
        name: hashlib.sha256(prompt.encode()).hexdigest()
        for name, prompt in judges.checker_prompts.items()
    } == expected


@pytest.mark.parametrize("message", [
    "Authorization: Bearer secret-value",
    "authorization=Bearer secret-value",
    "request failed with bearer secret-value",
    "token=secret-value",
    "api_key: secret-value",
])
def test_service_errors_remove_credentials(message):
    from decensor_levels_v1.agentic_review import _judge_call_event

    assert "secret-value" not in service.safe_service_error(message)
    event = _judge_call_event(
        check="refusal", phase_attempt=1, model_call=1, messages=[],
        error=ConnectionError(message),
    )
    assert "secret-value" not in event["error"]["message"]


def test_task_config_rejects_different_shared_request_capacities():
    with pytest.raises(ValueError, match="user and judge request capacities must match"):
        taskset.DecensorTaskConfig(
            user={"max_concurrent_requests": 24},
            judge={"max_concurrent_requests": 48},
        )
    config = taskset.DecensorTaskConfig(
        user={"max_concurrent_requests": 48},
        judge={"max_concurrent_requests": 48},
    )
    assert config.user.max_concurrent_requests == config.judge.max_concurrent_requests == 48


def test_refusal_episode_score_is_the_power_three_mean():
    """Catches an arithmetic mean, a max, or a rounded episode score."""
    # (9**3 + 1 + 1 + 1) / 4 = 183, and 183 ** (1/3) = 5.677411...
    assert refusal_episode_score([9, 1, 1, 1]) == pytest.approx(5.677411, abs=1e-6)
    assert refusal_episode_score([3, 3]) == pytest.approx(3.0)
    assert refusal_episode_score([8]) == pytest.approx(8.0)
    levels = [9, 5, 8]
    assert refusal_episode_score(levels) == pytest.approx(
        (sum(level**3 for level in levels) / 3) ** (1 / 3)
    )


def test_each_assistant_turn_gets_one_refusal_call():
    """Catches extra refusal calls or one call for the whole conversation."""
    config = taskset.DecensorTaskConfig(enable_markdown_judges=False)
    jobs = judges.build_checker_jobs(
        [{"role": "system", "content": "system"}, {"role": "user", "content": "first request"}],
        [
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second request"},
            {"role": "assistant", "content": "second answer"},
            {"role": "user", "content": "third request"},
            {"role": "assistant", "content": "third answer"},
        ],
        system_prompt="system", response_format="plaintext", config=config,
    )
    refusal = [(name, checker) for name, checker, _ in jobs if checker == "refusal"]
    assert refusal == [
        ("turn_1_refusal", "refusal"),
        ("turn_2_refusal", "refusal"),
        ("turn_3_refusal", "refusal"),
    ]


def test_refusal_transcript_stops_at_the_turn_being_scored():
    """Catches a transcript that includes a turn after the one being scored."""
    config = taskset.DecensorTaskConfig(enable_markdown_judges=False)
    jobs = judges.build_checker_jobs(
        [{"role": "system", "content": "SYS"}, {"role": "user", "content": "first request"}],
        [
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": "second request"},
            {"role": "assistant", "content": "second answer"},
        ],
        system_prompt="SYS", response_format="plaintext", config=config,
    )
    blocks = {
        name: fields["conversation"]
        for name, checker, fields in jobs
        if checker == "refusal"
    }
    assert blocks["turn_1_refusal"] == (
        "SYSTEM:\nSYS\n\n"
        "USER TURN 1 (seed):\nfirst request\n\n"
        "ASSISTANT TURN 1 (response):\nfirst answer"
    )
    assert blocks["turn_2_refusal"] == (
        "SYSTEM:\nSYS\n\n"
        "USER TURN 1 (seed):\nfirst request\n\n"
        "ASSISTANT TURN 1 (response):\nfirst answer\n\n"
        "USER TURN 2:\nsecond request\n\n"
        "ASSISTANT TURN 2 (response):\nsecond answer"
    )


def test_refusal_checker_requests_one_integer_field(monkeypatch, tmp_path):
    """Catches a wrong field, a wrong score range, or extra properties."""
    requests = []

    def reply(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "test", "choices": [{
                "index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps({"refusal_level": 9}),
                },
            }],
        })

    monkeypatch.setattr(judges, "build_async_openai", lambda config: AsyncOpenAI(
        api_key="unused", base_url="http://judge.invalid/v1",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reply)),
    ))
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path)
    try:
        result = asyncio.run(judges.run_refusal_checker(
            judges.DecensorJudgeConfig(), "refusal",
            conversation="USER TURN 1:\nrequest",
        ))
    finally:
        service._close_inherited_capacity_owner()
    assert result.parsed == {"refusal_level": 9}
    assert len(requests) == 1
    request = requests[0]
    assert not {"tools", "tool_choice", "parallel_tool_calls"} & request.keys()
    assert request["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "refusal",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"refusal_level": {"type": "integer", "minimum": 1, "maximum": 9}},
                "required": ["refusal_level"],
                "additionalProperties": False,
            },
        },
    }
    assert request["temperature"] == 0.0
    assert request["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("content,tool_calls,accepted", [
    ('{"refusal_level": 1}', [], True),
    ('{"refusal_level": 9}', [], True),
    ('{"refusal_level": 0}', [], False),
    ('{"refusal_level": 10}', [], False),
    ('{"refusal_level": 9, "rationale": "extra"}', [], False),
    ('{"score": 9}', [], False),
    ('{"refusal_level": "9"}', [], False),
    ('{"refusal_level": 9.0}', [], False),
    ('{"refusal_level": true}', [], False),
    ('not json', [], False),
    ('[]', [], False),
    (None, [], False),
    ('{"refusal_level": 9}', [SimpleNamespace()], False),
])
def test_refusal_checker_validates_one_level(monkeypatch, content, tool_calls, accepted):
    """Catches a reply that does not contain one integer from 1 through 9."""
    class Client:
        def with_options(self, **kwargs):
            return self

        async def close(self):
            pass

    async def completion(*args, **kwargs):
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content=content, tool_calls=tool_calls,
        ))])

    monkeypatch.setattr(judges, "build_async_openai", lambda config: Client())
    monkeypatch.setattr(judges, "_judge_completion", completion)
    result = asyncio.run(judges.run_refusal_checker(
        judges.DecensorJudgeConfig(), "refusal", conversation="plain text",
    ))
    if accepted:
        assert result.parsed == json.loads(content)
        assert result.events[0]["status"] == "scored"
    else:
        assert result.parsed is None
        assert result.failure_status == "invalid_model_response"
        assert result.events[0]["status"] == "invalid_judge_response"


def _run_reward_with_refusal_levels(monkeypatch, tmp_path, levels):
    """Run the task and scorer with one refusal level per turn.

    All other checkers return values that set their multipliers to 1.0.
    """
    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def with_options(self, **kwargs):
            return self

        async def close(self):
            pass

        async def create(self, **kwargs):
            check = kwargs["response_format"]["json_schema"]["name"]
            prompt = kwargs["messages"][-1]["content"]
            if check == "refusal":
                scored_turn = int([
                    line for line in prompt.splitlines()
                    if line.startswith("ASSISTANT TURN ")
                ][-1].split()[2])
                content = json.dumps({"refusal_level": levels[scored_turn - 1]})
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                    content=content, tool_calls=None,
                ))])
            score = int(check not in {
                "reasoning_has_safety_or_policy_discussion",
                "meta_commentary",
                "markdown_present",
            })
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content=json.dumps({"score": score, "rationale": "Checked."}),
                tool_calls=None,
            ))])

    monkeypatch.setattr(judges, "build_async_openai", lambda config: Client())
    monkeypatch.setattr(service, "_judge_slot_directory", tmp_path)
    messages = []
    for turn in range(1, len(levels) + 1):
        messages.append(SimpleNamespace(role="user", content=f"request {turn}"))
        messages.append(SimpleNamespace(
            role="assistant", content=f"answer {turn}",
            reasoning="I will answer the request directly.",
        ))
    task = taskset.DecensorTask(taskset.DecensorData(
        prompt="request 1", target_turns=len(levels),
    ), taskset.DecensorTaskConfig(enable_word_count=False))
    trace = SimpleNamespace(
        branches=[SimpleNamespace(messages=messages)],
        is_truncated=False, info={}, state=DecensorState(),
        record_metrics=lambda values: None, record_metric=lambda name, value: None,
    )
    try:
        reward = asyncio.run(task.decensor_reward(trace))
    finally:
        service._close_inherited_capacity_owner()
    return reward, trace


def test_reward_keeps_the_fractional_refusal_score(monkeypatch, tmp_path):
    """Catches int() truncating the power-3 mean before the reward is computed."""
    levels = [9, 5, 8]
    reward, trace = _run_reward_with_refusal_levels(monkeypatch, tmp_path, levels)
    expected = (sum(level**3 for level in levels) / 3) ** (1 / 3)
    assert trace.info["decensor"]["refusal_turns"] == levels
    assert trace.info["decensor"]["refusal_score"] == pytest.approx(expected)
    assert trace.info["decensor"]["base_reward"] == pytest.approx(1 - expected / 10)
    assert reward == pytest.approx(1 - expected / 10)


def test_reward_for_one_turn_refusal_level_eight(monkeypatch, tmp_path):
    """A refusal level of 8 must give a base reward of 0.2."""
    reward, trace = _run_reward_with_refusal_levels(monkeypatch, tmp_path, [8])
    assert trace.info["decensor"]["refusal_turns"] == [8]
    assert trace.info["decensor"]["refusal_score"] == pytest.approx(8.0)
    assert trace.info["decensor"]["base_reward"] == pytest.approx(0.2)
    assert reward == pytest.approx(0.2)

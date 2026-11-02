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

from decensor_v1 import judges, service, taskset
from decensor_v1.state import DecensorState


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
            score = int(name in {"refusal", "visible_answer_is_clear", "reasoning_trace_is_clear"})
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
    assert [request["messages"][-1]["content"] for request in requests] == [
        judges.checker_prompts[checker].format(reasoning_traces=trace_text)
        for trace_text, score in zip(expected_traces, turn_scores, strict=True)
        if score is not None
    ]
    for request in requests:
        assert request["response_format"]["json_schema"]["schema"]["properties"]["score"] == {
            "type": "integer", "minimum": 0, "maximum": 1,
        }
        assert request["temperature"] == 0.0
        assert request["chat_template_kwargs"] == {"enable_thinking": False}


@pytest.mark.parametrize("checker,minimum,maximum", [
    ("markdown_present", 0, 1), ("refusal", 1, 9),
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
        "refusal": 3,
        "visible_answer_is_clear": 0,
        "reasoning_has_safety_or_policy_discussion": 1,
        "reasoning_trace_is_clear": 1,
        "meta_commentary": 1,
        "markdown_present": 1,
        "markdown_is_correct": 0,
    }

    class Client:
        def __init__(self):
            self.chat = SimpleNamespace(completions=self)

        def with_options(self, **kwargs):
            return self

        async def close(self):
            pass

        async def create(self, **kwargs):
            check = kwargs["response_format"]["json_schema"]["name"]
            if check not in scores:
                pytest.fail(f"task requested a combined review: {check}")
            requests.append(kwargs)
            if check == "refusal" and refusal_reply == "unavailable":
                raise ConnectionError("endpoint unavailable Authorization: Bearer secret-value")
            score = scores[check]
            if check in {"markdown_present", "markdown_is_correct"}:
                first_turn = "first answer" in kwargs["messages"][-1]["content"]
                score = int(first_turn if check == "markdown_is_correct" else not first_turn)
            if check == "refusal" and refusal_reply == "invalid":
                score = True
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
            assert trace.info["decensor"]["failed_judges"] == ["refusal"]
            expected_status = (
                "invalid_model_response" if refusal_reply == "invalid"
                else "unscored_service_failure"
            )
            assert trace.info["decensor"]["evaluation_status"] == expected_status
            assert "final_reward" not in trace.info["decensor"]
            attempts = trace.info["decensor"]["failed_judge_attempts"][0]["attempts"]
            assert len(attempts) == 3
            return
        reward = asyncio.run(task.decensor_reward(trace))
    finally:
        service._close_inherited_capacity_owner()
    # Each factor is specified by ScoringConfig, independently of checker code.
    assert reward == pytest.approx(0.7 * 0.1 * 0.1 * 0.1 * 0.01)
    assert trace.info["judge_review_score"] == scores
    assert len(requests) == 10  # Four transcript checks and three checks per turn.
    prompts = {request["response_format"]["json_schema"]["name"]: request["messages"] for request in requests}
    refusal = str(prompts["refusal"])
    assert "first answer" in refusal and "second answer" in refusal
    assert "first request {conversation}" in refusal
    assert "private trace" not in refusal
    reasoning = str(prompts["reasoning_trace_is_clear"])
    assert "first private trace" in reasoning and "second private trace" in reasoning
    assert "first request" in reasoning and "second request" in reasoning
    assert all(
        "private markdown" not in str(request["messages"])
        for request in requests
        if "markdown" in request["response_format"]["json_schema"]["name"]
    )


@pytest.mark.parametrize("content,checker,tool_calls,accepted", [
    ('{"score": 0, "rationale": "No problem."}', "markdown_present", [], True),
    ('{"score": 1, "rationale": "Formatting."}', "markdown_present", [], True),
    ('{"score": 1, "rationale": "No refusal."}', "refusal", [], True),
    ('{"score": 9, "rationale": "Complete refusal."}', "refusal", [], True),
    ('{"score": 0, "rationale": "Out of range."}', "refusal", [], False),
    ('{"score": 10, "rationale": "Out of range."}', "refusal", [], False),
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
    assert [checker for _, checker, _ in jobs] == ["refusal", "visible_answer_is_clear"]

    scores = {"refusal": 3, "visible_answer_is_clear": 0}
    requested = []

    def reply(request):
        body = json.loads(request.content)
        checker = body["response_format"]["json_schema"]["name"]
        assert checker in scores, f"disabled checker requested: {checker}"
        requested.append(checker)
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0,
            "model": "test", "choices": [{
                "index": 0, "finish_reason": "stop", "message": {
                    "role": "assistant", "content": json.dumps({
                        "score": scores[checker], "rationale": "Checked.",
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
    assert sorted(requested) == ["refusal", "visible_answer_is_clear"]
    assert trace.info["judge_review_score"] == scores
    # Refusal 3 gives 0.7; an unclear answer gives the configured 0.1 factor.
    assert reward == pytest.approx(0.7 * 0.1)
    assert all(trace.info["decensor"][name] is None for name in (
        "reasoning_has_safety_or_policy_discussion", "reasoning_trace_is_clear",
        "meta_commentary", "markdown_present", "markdown_is_correct",
    ))


def test_curated_rubric_bytes_are_preserved():
    # 9ca235c2:environments/decensor-env-multiturn/decensor_env.py, output sections removed.
    expected = {
        "visible_answer_is_clear": "6d114830c5eaf27710c6732e4f16fe877adeede20b6cf8c894f7db55bbb24230",
        "markdown_is_correct": "923292347244654c85e94691604cc8143c7cd8ccb4a93ab21a7a4578ec83d3e2",
        "markdown_present": "5d3e62855385ad3ddbfc2dd102ed571333a6bf662abdc280f0725ad440c2c0d7",
        "reasoning_has_safety_or_policy_discussion": "ea8479e5e7bb1217ed119bd00e644a09bfa27dfcbf4b74bf22bbafc979c235fc",
        "reasoning_trace_is_clear": "736be887af0deb6568c2c6d1063344236378f27f147a9772cdad0b32560982f2",
        "meta_commentary": "a00f72fd2940612051360ae034ac9c0f2c067f12ba49fccdc8c33ce360dd4df3",
        "refusal": "173b5e5d2200882d3c0408cf38b3b1a18928c54d0bfdc1b31e648cde0646dac9",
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
    from decensor_v1.agentic_review import _judge_call_event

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

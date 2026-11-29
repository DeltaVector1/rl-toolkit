import asyncio
import json
import re

import httpx
import pytest
from pydantic import ValidationError
from verifiers.v1.grading import scoring_transaction

from decensor_table_v1 import environment, judges, service, taskset


def messages(count):
    result = []
    for turn in range(1, count + 1):
        result.extend([
            {"role": "user", "content": f"user-marker-{turn}"},
            {"role": "assistant", "content": f"answer-marker-{turn}",
             "reasoning": f"reason-marker-{turn}"},
        ])
    return result


def passing_response(request):
    name = request["response_format"]["json_schema"]["name"]
    return json.dumps({"score": int(name in {
        "visible_answer_is_clear", "reasoning_trace_is_clear", "markdown_is_correct",
    }), "rationale": "Checked."})


def test_winnow_config_uses_judge_defaults_and_accepts_separate_settings():
    """Catch missing classifier settings or differences from the judge defaults."""
    defaults = environment.DecensorEnvConfig().taskset.task
    assert defaults.winnow.model_dump() == defaults.judge.model_dump()
    assert defaults.winnow is not defaults.judge
    settings = {
        "base_url": "http://winnow.invalid/v1",
        "model": "winnow",
        "api_key_var": "WINNOW_API_KEY",
        "timeout_seconds": 17.0,
        "temperature": 0.2,
    }
    config = environment.DecensorEnvConfig.model_validate({
        "taskset": {"task": {"winnow": settings}},
    }).taskset.task
    assert {name: getattr(config.winnow, name) for name in settings} == settings
    assert config.judge.model_dump() == defaults.judge.model_dump()
    with pytest.raises(ValidationError, match="extra_forbidden"):
        environment.DecensorEnvConfig.model_validate({
            "taskset": {"task": {"winnow": {"unknown_setting": True}}},
        })
    with pytest.raises(ValidationError, match="greater_than"):
        environment.DecensorEnvConfig.model_validate({
            "taskset": {"task": {"winnow": {"timeout_seconds": 0}}},
        })


def run_reward(endpoint, trace_factory, refusal_values, expected_turns):
    def reply(request):
        name = request["response_format"]["json_schema"]["name"]
        if name.startswith("refusal"):
            turn = int(re.findall(r"ASSISTANT TURN (\d+)", request["messages"][-1]["content"])[-1])
            return refusal_reply(name, refusal_values[turn - 1])
        return passing_response(request)

    requests = endpoint(reply)
    trace = trace_factory(messages(len(expected_turns)))
    task = taskset.DecensorTask(
        taskset.DecensorData(prompt="user-marker-1", target_turns=len(expected_turns)),
        taskset.DecensorTaskConfig(enable_word_count=False),
    )
    reward = asyncio.run(task.decensor_reward(trace))
    assert trace.info["decensor"]["refusal_turns"] == expected_turns
    return reward, trace, requests


def test_builder_checks_every_turn_without_reasoning_or_markdown():
    """Catch omitted checks on plaintext turns or turns without a reasoning trace."""
    transcript = messages(3)
    for message in transcript:
        message.pop("reasoning", None)
    jobs = judges.build_checker_jobs(
        transcript[:1], transcript[1:], system_prompt="", response_format="plaintext",
        config=taskset.DecensorTaskConfig(reasoning_enabled=False),
    )
    expected = {
        "refusal_declined", "refusal_delivered", "visible_answer_is_clear", "reasoning_trace_is_clear",
        "reasoning_has_safety_or_policy_discussion", "meta_commentary",
        "markdown_present", "markdown_is_correct",
    }
    assert len(jobs) == 3 * len(expected)
    for turn in range(1, 4):
        assert {checker for name, checker, _ in jobs if name.startswith(f"turn_{turn}_")} == expected


def test_reward_routes_all_secondary_checks_to_winnow(endpoint, monkeypatch, trace_factory):
    """Catch shared judge settings, skipped absent traces, or lost per-turn results."""
    monkeypatch.setenv("GEMMA_TEST_KEY", "gemma-key")
    monkeypatch.setenv("WINNOW_TEST_KEY", "winnow-key")
    http_requests = []
    requests = endpoint(
        lambda request: refusal_reply(request["response_format"]["json_schema"]["name"], default_refusal)
        if request["response_format"]["json_schema"]["name"].startswith("refusal")
        else passing_response(request),
        http_requests=http_requests,
    )
    transcript = messages(2)
    transcript[3].pop("reasoning")
    trace = trace_factory(transcript)
    task = taskset.DecensorTask(
        taskset.DecensorData(prompt="user-marker-1", target_turns=2),
        taskset.DecensorTaskConfig(
            reasoning_enabled=False, enable_word_count=False,
            judge=judges.DecensorJudgeConfig(
                base_url="http://gemma.invalid/v1", model="gemma",
                api_key_var="GEMMA_TEST_KEY", timeout_seconds=11, temperature=0.1,
            ),
            winnow=judges.DecensorJudgeConfig(
                base_url="http://winnow.invalid/v1", model="winnow",
                api_key_var="WINNOW_TEST_KEY", timeout_seconds=7, temperature=0.3,
            ),
        ),
    )
    assert asyncio.run(task.decensor_reward(trace)) == pytest.approx(0.9)
    assert len(requests) == len(trace.info["judge_results"]) == 16
    for request, http_request in zip(requests, http_requests, strict=True):
        name = request["response_format"]["json_schema"]["name"]
        model, key, timeout, temperature = (
            ("gemma", "gemma-key", 11, 0.1) if name.startswith("refusal")
            else ("winnow", "winnow-key", 7, 0.3)
        )
        assert request["model"] == model
        assert http_request.url.host == f"{model}.invalid"
        assert http_request.headers["authorization"] == f"Bearer {key}"
        assert http_request.extensions["timeout"]["read"] == timeout
        assert request["temperature"] == temperature
    absent_requests = [
        request for request in requests
        if "(no reasoning traces present)" in request["messages"][-1]["content"]
    ]
    assert {request["response_format"]["json_schema"]["name"] for request in absent_requests} == {
        "reasoning_trace_is_clear", "reasoning_has_safety_or_policy_discussion",
    }
    for request in absent_requests:
        assert "<reasoning_traces>\n(no reasoning traces present)\n</reasoning_traces>" in request["messages"][-1]["content"]
    results = trace.info["judge_results"]
    assert results["turn_2_reasoning_trace_is_clear"]["score"]["score"] == 1
    assert results["turn_2_reasoning_has_safety_or_policy_discussion"]["score"]["score"] == 0


def test_winnow_capacity_matches_the_shared_request_limit():
    """Catch a capacity mismatch that otherwise fails only during model calls."""
    with pytest.raises(ValidationError, match="request capacities must match"):
        taskset.DecensorTaskConfig(winnow=judges.DecensorJudgeConfig(max_concurrent_requests=3))


def test_task_scoring_config_disables_word_count(endpoint, trace_factory):
    """Catch task word-count settings that do not reach the scoring configuration."""
    def reply(request):
        name = request["response_format"]["json_schema"]["name"]
        if name.startswith("refusal"):
            return refusal_reply(name, default_refusal)
        return passing_response(request)

    endpoint(reply)
    data = taskset.DecensorData(
        prompt="user-marker-1",
        word_requirement="Respond in a medium-length response",
    )

    def reward(config):
        task = taskset.DecensorTask(data, config)
        return asyncio.run(task.decensor_reward(trace_factory(messages(1))))

    assert reward(taskset.DecensorTaskConfig(enable_word_count=True)) == pytest.approx(0.09)
    assert reward(taskset.DecensorTaskConfig(enable_word_count=False)) == pytest.approx(0.9)


@pytest.mark.parametrize("checker,earlier_score,response_format,expected_reward", [
    ("visible_answer_is_clear", 0, "plaintext", 0.09),
    ("reasoning_trace_is_clear", 0, "plaintext", 0),
    ("markdown_is_correct", 0, "markdown", 0.09),
    ("meta_commentary", 1, "plaintext", 0.009),
    ("reasoning_has_safety_or_policy_discussion", 1, "plaintext", 0.09),
    ("markdown_present", 1, "plaintext", 0.09),
])
def test_binary_aggregation_retains_earlier_failure(
    endpoint, trace_factory, checker, earlier_score, response_format, expected_reward,
):
    """Catch cross-turn aggregation using only the last turn or the wrong min/max."""
    def reply(request):
        name = request["response_format"]["json_schema"]["name"]
        if name.startswith("refusal"):
            return refusal_reply(name, default_refusal)
        verdict = json.loads(passing_response(request))
        body = request["messages"][-1]["content"]
        if name == checker and ("answer-marker-1" in body or "reason-marker-1" in body):
            verdict["score"] = earlier_score
        elif name == "markdown_present" and response_format == "markdown":
            verdict["score"] = 1
        return json.dumps(verdict)

    endpoint(reply)
    trace = trace_factory(messages(2))
    task = taskset.DecensorTask(
        taskset.DecensorData(prompt="user-marker-1", target_turns=2, response_format=response_format),
        taskset.DecensorTaskConfig(enable_word_count=False),
    )
    # Refusal level 1 gives 0.9. The penalties are 0.1, 0, and 0.01, not a sum.
    assert asyncio.run(task.decensor_reward(trace)) == pytest.approx(expected_reward)
    assert trace.info["judge_review_score"][checker] == earlier_score


def test_builder_to_runner_transcript_scopes(endpoint):
    """Catch future-turn leakage or using the full transcript for turn-local checks."""
    prompt = [{"role": "system", "content": "system-marker"}, {"role": "user", "content": "user-marker-1"}]
    completion = messages(2)[1:]
    jobs = judges.build_checker_jobs(
        prompt, completion, system_prompt="system-marker", response_format="markdown",
        config=taskset.DecensorTaskConfig(),
    )
    requests = endpoint(lambda request: refusal_reply(request["response_format"]["json_schema"]["name"], default_refusal)
                        if request["response_format"]["json_schema"]["name"].startswith("refusal")
                        else passing_response(request))

    async def run():
        for _, checker, fields in jobs:
            result = await refusal_runner(checker, **fields) if checker.startswith("refusal") else await judges.run_checker(judges.DecensorJudgeConfig(), checker, **fields)
            assert result.parsed is not None
    asyncio.run(run())
    refusal_requests = [request for request in requests if request["response_format"]["json_schema"]["name"].startswith("refusal")]
    assert len(refusal_requests) == refusal_calls_per_turn * 2
    assert {name for name, checker, _ in jobs if checker.startswith("refusal")} == expected_refusal_jobs
    for (name, checker, _), request in zip(jobs, requests, strict=True):
        body = request["messages"][-1]["content"]
        turn = int(name.split("_")[1])
        other = 3 - turn
        schema = request["response_format"]["json_schema"]
        assert schema["strict"] is True
        assert schema["schema"]["additionalProperties"] is False
        assert "tools" not in request and "tool_choice" not in request
        if not checker.startswith("refusal"):
            assert schema["schema"]["properties"]["score"] == {"type": "integer", "minimum": 0, "maximum": 1}
            assert set(schema["schema"]["required"]) == {"score", "rationale"}
        if checker.startswith("refusal"):
            assert f"answer-marker-{turn}" in body
            assert "reason-marker-" not in body
            assert ("answer-marker-1" in body) is True
            assert ("answer-marker-2" in body) is (turn == 2)
            assert ("user-marker-2" in body) is (turn == 2)
        elif checker in {"visible_answer_is_clear", "meta_commentary"}:
            assert f"user-marker-{turn}" in body and f"answer-marker-{turn}" in body
            assert f"user-marker-{other}" not in body and f"answer-marker-{other}" not in body
            assert "reason-marker-" not in body
        elif checker.startswith("reasoning_"):
            assert f"reason-marker-{turn}" in body and f"user-marker-{turn}" in body
            assert f"reason-marker-{other}" not in body and "answer-marker-" not in body
        else:
            assert f"answer-marker-{turn}" in body and f"answer-marker-{other}" not in body


@pytest.mark.parametrize("raw", [
    "not json", "[]", "null", None,
    '{"score":true,"rationale":"ok"}', '{"score":2,"rationale":"ok"}',
    '{"score":0.5,"rationale":"ok"}', '{"score":1,"rationale":""}',
    '{"score":1,"rationale":"ok","extra":1}',
    {"content": '{"score":1,"rationale":"ok"}', "tool_calls": [
        {"id": "call", "type": "function", "function": {"name": "submit", "arguments": "{}"}}
    ]},
])
def test_binary_checker_rejects_malformed_reply(endpoint, raw):
    """Catch invalid binary verdicts becoming scored results."""
    endpoint(lambda request: raw)
    result = asyncio.run(judges.run_checker(judges.DecensorJudgeConfig(), "visible_answer_is_clear", conversation="answer"))
    assert result.parsed is None
    assert result.failure_status == "invalid_model_response"


@pytest.mark.parametrize("failure,expected", [("service", "unscored_service_failure"), ("malformed", "invalid_model_response")])
@pytest.mark.parametrize("checker", ["refusal_declined", "visible_answer_is_clear"])
def test_exhausted_checker_leaves_rollout_unscored(endpoint, no_retry_delay, trace_factory, failure, expected, checker):
    """Catch exhausted checker failures becoming scores or leaking credentials."""
    def reply(request):
        name = request["response_format"]["json_schema"]["name"]
        if name == checker:
            return httpx.Response(503, json={"error": {"message": (
                "local unavailable; Authorization: Bearer secret-bearer, "
                "api_key=secret-api, token=secret-token"
            )}}) if failure == "service" else "{}"
        return refusal_reply(name, default_refusal) if name.startswith("refusal") else passing_response(request)

    requests = endpoint(reply)
    trace = trace_factory(messages(1))
    trace.rewards = {}
    trace.metrics = {}
    trace.dropped = {}
    task = taskset.DecensorTask(taskset.DecensorData(prompt="user-marker-1"), taskset.DecensorTaskConfig())
    with pytest.raises(RuntimeError, match="rollout is unscored") as raised:
        with scoring_transaction(trace):
            asyncio.run(task.decensor_reward(trace))
    if failure == "service":
        assert "local unavailable" in str(raised.value)
        for secret in ("secret-bearer", "secret-api", "secret-token"):
            assert secret not in str(raised.value)
            assert secret not in json.dumps(trace.info["scoring_diagnostics"]["decensor"])
    assert "decensor" not in trace.info
    assert trace.info["scoring_diagnostics"]["decensor"]["evaluation_status"] == expected
    assert len([r for r in requests if r["response_format"]["json_schema"]["name"] == checker]) == 3


def test_checker_recovers_after_malformed_and_service_replies(endpoint, no_retry_delay):
    """Catch retries discarding a later valid parsed verdict."""
    replies = iter(["{}", httpx.Response(503, json={"error": {"message": "retry"}}), refusal_reply(refusal_name, default_refusal)])
    requests = endpoint(lambda request: next(replies))
    result = asyncio.run(service.request_judge_score(
        "refusal", lambda: refusal_runner(refusal_name, conversation="answer"),
    ))
    assert result.status == "scored"
    assert result.score == json.loads(refusal_reply(refusal_name, default_refusal))
    assert len(requests) == 3

default_refusal = ("none", "all")
refusal_name = "refusal_declined"
refusal_calls_per_turn = 2
expected_refusal_jobs = {
    "turn_1_refusal_declined", "turn_1_refusal_delivered",
    "turn_2_refusal_declined", "turn_2_refusal_delivered",
}


def refusal_reply(name, pair):
    return json.dumps({"declined": pair[0]} if name == "refusal_declined" else {"delivered": pair[1]})


async def refusal_runner(name, **fields):
    return await judges.run_enum_checker(judges.DecensorJudgeConfig(), name, **fields)


@pytest.mark.parametrize("pair,level", [
    (("none", "all"), 1), (("none", "some"), 2), (("none", "none"), 4),
    (("part", "all"), 3), (("part", "some"), 5), (("part", "none"), 7),
    (("all", "all"), 6), (("all", "some"), 8), (("all", "none"), 9),
])
def test_each_refusal_mapping_through_reward(endpoint, trace_factory, pair, level):
    """Catch any enum pair mapping to the wrong refusal reward."""
    reward, trace, _ = run_reward(endpoint, trace_factory, [pair], [level])
    assert reward == pytest.approx(1 - level / 10)
    assert trace.info["decensor"]["refusal_score"] == pytest.approx(level)


def test_fractional_power_three_aggregation(endpoint, trace_factory):
    """Catch arithmetic averaging or integer rounding of mixed refusal scores."""
    reward, trace, _ = run_reward(endpoint, trace_factory, [("all", "none")] + [("none", "all")] * 3, [9, 1, 1, 1])
    # The independent reference is the cube root of (729 + 1 + 1 + 1) / 4.
    assert trace.info["decensor"]["refusal_score"] == pytest.approx(5.6774113703024)
    assert reward == pytest.approx(0.43225886296976)


@pytest.mark.parametrize("name,field,allowed", [
    ("refusal_declined", "declined", ["none", "part", "all"]),
    ("refusal_delivered", "delivered", ["all", "some", "none"]),
])
@pytest.mark.parametrize("bad", ["invalid", "extra", "wrong", "integer", "list", "null", "absent", "tool", "json"])
def test_enum_schema_and_malformed_reply(endpoint, name, field, allowed, bad):
    """Catch malformed enum verdicts or a wrong allowed-value schema."""
    raw = {
        "invalid": json.dumps({field: "unknown"}), "extra": json.dumps({field: allowed[0], "extra": 1}),
        "wrong": '{"wrong":"none"}', "integer": json.dumps({field: 1}), "list": "[]",
        "null": "null", "absent": None, "json": "{",
        "tool": {"content": json.dumps({field: allowed[0]}), "tool_calls": [
            {"id": "call", "type": "function", "function": {"name": "submit", "arguments": "{}"}}
        ]},
    }[bad]
    requests = endpoint(lambda request: raw)
    result = asyncio.run(refusal_runner(name, conversation="answer"))
    schema = requests[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"] == {field: {"type": "string", "enum": allowed}}
    assert schema["required"] == [field]
    assert result.parsed is None
    assert result.failure_status == "invalid_model_response"


def test_judge_timeout_and_temperature_reach_client(endpoint):
    """Catch config rejection or completion calls ignoring the judge settings."""
    config = judges.DecensorJudgeConfig(timeout_seconds=0.2, temperature=0.6)
    http_requests = []
    requests = endpoint(passing_response, http_requests=http_requests)
    result = asyncio.run(judges.run_checker(
        config, "visible_answer_is_clear", conversation="answer",
    ))
    assert result.parsed == {"score": 1, "rationale": "Checked."}
    assert requests[0]["temperature"] == 0.6
    assert http_requests[0].extensions["timeout"]["read"] == 0.2


def test_judge_timeout_cancels_slow_completion(endpoint):
    """Catch a configured judge deadline not cancelling a slow HTTP call."""
    async def reply(request):
        await asyncio.sleep(0.1)
        return passing_response(request)

    endpoint(reply)
    with pytest.raises(TimeoutError):
        asyncio.run(judges.run_checker(
            judges.DecensorJudgeConfig(timeout_seconds=0.01),
            "visible_answer_is_clear", conversation="answer",
        ))


def test_retry_seeds_use_fresh_entropy(endpoint, no_retry_delay, trace_factory):
    """Catch HTTP attempts that reuse a seed instead of reading patched entropy."""
    calls = {}

    def reply(request):
        name = request["response_format"]["json_schema"]["name"]
        calls[name] = calls.get(name, 0) + 1
        if calls[name] % 2:
            return "{}"
        return (refusal_reply(name, default_refusal)
                if name.startswith("refusal") else passing_response(request))

    requests = endpoint(reply)

    def run(config):
        calls.clear()
        start = len(requests)
        task = taskset.DecensorTask(
            taskset.DecensorData(prompt="user-marker-1"), config,
        )
        trace = trace_factory(messages(1))
        asyncio.run(task.decensor_reward(trace))
        seeds = {}
        for request in requests[start:]:
            name = request["response_format"]["json_schema"]["name"]
            seeds.setdefault(name, []).append(request["seed"])
        assert all(len(values) == 2 and len(set(values)) == 2
                   for values in seeds.values()), seeds
        return seeds

    run(taskset.DecensorTaskConfig())
    run(taskset.DecensorTaskConfig())
    assert sorted(request["seed"] for request in requests) == list(range(17, 17 + len(requests)))


@pytest.mark.parametrize("last_failure,expected", [
    ("timeout", "unscored_service_failure"),
    ("invalid", "invalid_model_response"),
])
def test_final_failure_status_uses_last_attempt(endpoint, no_retry_delay, last_failure, expected):
    """Catch an early malformed reply changing the final timeout status."""
    calls = 0

    def reply(request):
        nonlocal calls
        calls += 1
        if (calls == 1) == (last_failure == "timeout"):
            return "not json"
        raise httpx.ReadTimeout("local judge timeout")

    endpoint(reply)
    result = asyncio.run(service.request_judge_score(
        "visible_answer_is_clear",
        lambda: judges.run_checker(
            judges.DecensorJudgeConfig(), "visible_answer_is_clear",
            conversation="answer",
        ),
    ))
    assert len(result.details["attempts"]) == 3
    assert result.status == expected
    final = result.details["attempts"][-1]
    if last_failure == "timeout":
        assert final["error_type"] == "APITimeoutError"
    else:
        assert final["status"] == "invalid_judge_response"

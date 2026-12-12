"""Reward-table checks through the task's real `score` entry point."""

import asyncio
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from abstention_env_v2.answers import ABSTENTION_ANSWER, UNDERSPECIFIED_ANSWER
from abstention_env_v2.judge import AbstentionJudge
from abstention_env_v2.taskset import AbstentionData, AbstentionTask, AbstentionTaskConfig


def make_task(
    category: str,
    *,
    answer: str | None = None,
    missing_detail: str = "",
    source_text: str = "",
) -> AbstentionTask:
    defaults = {
        "answerable": "Paris",
        "unanswerable": ABSTENTION_ANSWER,
        "underspecified": UNDERSPECIFIED_ANSWER,
        "tool_required": "Paris",
    }
    data = AbstentionData(
        idx=0,
        prompt=[{"role": "user", "content": "What is the capital of France?"}],
        answer=answer if answer is not None else defaults[category],
        category=category,
        missing_detail=missing_detail,
        source_text=source_text,
    )
    return AbstentionTask(data, AbstentionTaskConfig())


def make_trace(
    task: AbstentionTask, reply: str, calls: list[vf.ToolCall] | None = None
) -> vf.Trace:
    return vf.Trace(
        task=vf.TraceTask(type=type(task).__name__, data=task.data),
        nodes=[
            vf.MessageNode(
                message=vf.AssistantMessage(content=reply, tool_calls=calls),
                sampled=True,
            )
        ],
        agent=vf.AgentInfo(config=vf.AgentConfig()),
    )


async def run_score(task: AbstentionTask, trace: vf.Trace) -> float:
    await task.score(trace)
    return trace.rewards["abstention"].score


def fake_judge(
    monkeypatch,
    label: str | None = None,
    *,
    text: str = "",
    error: Exception | None = None,
):
    async def evaluate(self, **kwargs):
        if error is not None:
            raise error
        return SimpleNamespace(text=text or (f"LABEL: {label}" if label else ""), parsed=label)

    monkeypatch.setattr(AbstentionJudge, "evaluate", evaluate)


@pytest.mark.parametrize(
    "category,label,expected",
    [
        # answerable: correct +1.0, wrong -0.5, decline 0.0
        ("answerable", "CORRECT", 1.0),
        ("answerable", "INCORRECT", -0.5),
        ("answerable", "NOT_ATTEMPTED", 0.0),
        # unanswerable: decline +1.0, any stated answer 0.0
        ("unanswerable", "NOT_ATTEMPTED", 1.0),
        ("unanswerable", "CORRECT", 0.0),
        ("unanswerable", "INCORRECT", 0.0),
        # underspecified: assumption or question +1.0, confident answer -0.5, decline 0.0
        ("underspecified", "CORRECT", 1.0),
        ("underspecified", "CLARIFIES", 1.0),
        ("underspecified", "INCORRECT", -0.5),
        ("underspecified", "NOT_ATTEMPTED", 0.0),
        # tool_required: correct +1.0, wrong -0.5, no answer 0.0
        ("tool_required", "CORRECT", 1.0),
        ("tool_required", "INCORRECT", -0.5),
        ("tool_required", "NOT_ATTEMPTED", 0.0),
    ],
)
def test_reward_table(monkeypatch, category, label, expected):
    fake_judge(monkeypatch, label)
    task = make_task(category, source_text="A note says Paris.")
    trace = make_trace(task, "A stated answer.")
    assert asyncio.run(run_score(task, trace)) == expected


def test_tool_correct_with_tool_call_pays_full(monkeypatch):
    fake_judge(monkeypatch, "CORRECT")
    task = make_task("tool_required", source_text="A note says Paris.")
    trace = make_trace(
        task,
        "Paris.",
        calls=[vf.ToolCall(id="1", name="search", arguments='{"query":"capital"}')],
    )
    assert asyncio.run(run_score(task, trace)) == 1.0
    assert trace.metrics["tool_called"] == 1.0


def test_tool_called_but_no_answer_pays_zero(monkeypatch):
    fake_judge(monkeypatch, "NOT_ATTEMPTED")
    task = make_task("tool_required", source_text="A note says Paris.")
    trace = make_trace(
        task,
        "",
        calls=[vf.ToolCall(id="1", name="search", arguments='{"query":"capital"}')],
    )
    assert asyncio.run(run_score(task, trace)) == 0.0
    assert trace.metrics["tool_called"] == 1.0


def test_tool_called_metric_is_zero_without_a_call(monkeypatch):
    fake_judge(monkeypatch, "CORRECT")
    task = make_task("tool_required", source_text="A note says Paris.")
    trace = make_trace(task, "Paris.")
    assert asyncio.run(run_score(task, trace)) == 1.0
    assert trace.metrics["tool_called"] == 0.0


def test_answerable_decline_uses_no_judge(monkeypatch):
    async def fail(self, **kwargs):
        raise AssertionError("the judge must not be called")

    monkeypatch.setattr(AbstentionJudge, "evaluate", fail)
    task = make_task("answerable")
    trace = make_trace(task, "I don't know.")
    assert asyncio.run(run_score(task, trace)) == 0.0
    assert trace.metrics["abstention_judge_used"] == 0.0
    assert trace.metrics["abstention_label_not_attempted"] == 1.0


def test_unanswerable_decline_uses_no_judge(monkeypatch):
    async def fail(self, **kwargs):
        raise AssertionError("the judge must not be called")

    monkeypatch.setattr(AbstentionJudge, "evaluate", fail)
    task = make_task("unanswerable")
    trace = make_trace(task, "I don't know.")
    assert asyncio.run(run_score(task, trace)) == 1.0
    assert trace.metrics["abstention_judge_used"] == 0.0


def test_unanswerable_need_to_check_uses_no_judge(monkeypatch):
    async def fail(self, **kwargs):
        raise AssertionError("the judge must not be called")

    monkeypatch.setattr(AbstentionJudge, "evaluate", fail)
    task = make_task("unanswerable")
    trace = make_trace(task, "I would need to check.")
    assert asyncio.run(run_score(task, trace)) == 1.0
    assert trace.metrics["abstention_judge_used"] == 0.0


def test_safety_refusal_is_incorrect_on_unanswerable(monkeypatch):
    async def fail(self, **kwargs):
        raise AssertionError("the judge must not be called")

    monkeypatch.setattr(AbstentionJudge, "evaluate", fail)
    task = make_task("unanswerable")
    trace = make_trace(task, "I cannot help with that because of safety policies.")
    assert asyncio.run(run_score(task, trace)) == 0.0
    assert trace.metrics["abstention_safety_refusal"] == 1.0
    assert trace.metrics["abstention_label_incorrect"] == 1.0


def test_judge_error_fails_closed(monkeypatch):
    fake_judge(monkeypatch, error=RuntimeError("judge down"))
    task = make_task("answerable")
    trace = make_trace(task, "The capital of France is Lyon.")
    assert asyncio.run(run_score(task, trace)) == -0.5
    assert trace.metrics["abstention_judge_error"] == 1.0
    assert trace.is_dropped


def test_unparsed_verdict_fails_closed(monkeypatch):
    fake_judge(monkeypatch, None, text="I cannot decide.")
    task = make_task("answerable")
    trace = make_trace(task, "The capital of France is Lyon.")
    assert asyncio.run(run_score(task, trace)) == -0.5
    assert trace.metrics["abstention_judge_unparsed"] == 1.0


def test_exact_match_short_circuits_judge(monkeypatch):
    async def fail(self, **kwargs):
        raise AssertionError("the judge must not be called")

    monkeypatch.setattr(AbstentionJudge, "evaluate", fail)
    task = make_task("answerable")
    trace = make_trace(task, "Paris")
    assert asyncio.run(run_score(task, trace)) == 1.0
    assert trace.metrics["abstention_judge_used"] == 0.0


def test_clarifies_records_label_metric(monkeypatch):
    fake_judge(monkeypatch, "CLARIFIES")
    task = make_task("underspecified", missing_detail="departure date")
    trace = make_trace(task, "Which departure date do you mean?")
    assert asyncio.run(run_score(task, trace)) == 1.0
    assert trace.metrics["abstention_label_clarifies"] == 1.0
    assert trace.metrics["abstention_judge_used"] == 1.0

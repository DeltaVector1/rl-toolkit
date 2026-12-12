"""Dataset and reward checks for the knowledge taskset."""

import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import verifiers.v1 as vf

from nemotron_knowledge_v1 import (
    NemotronKnowledgeConfig,
    NemotronKnowledgeTask,
    NemotronKnowledgeTaskConfig,
    NemotronKnowledgeTaskset,
)
from nemotron_guard_v1 import AntiHackingConfig
from nemotron_knowledge_v1.answers import ABSTENTION_ANSWER
from nemotron_knowledge_v1.judge import CalibrationJudge
from nemotron_knowledge_v1.taskset import NemotronKnowledgeData


PACKAGE_DIR = Path(__file__).resolve().parents[1] / "nemotron_knowledge_v1"
V7_FILE = PACKAGE_DIR / "data" / "v7_unanswerable_prompts.jsonl"


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def patch_hf_download(monkeypatch, path: Path) -> None:
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *args, **kwargs: str(path))


def make_task(answer: str = "Paris") -> NemotronKnowledgeTask:
    data = NemotronKnowledgeData(
        idx=0,
        prompt=[{"role": "user", "content": "What is the capital of France?"}],
        answer=answer,
        subtask="qa_abstention",
    )
    return NemotronKnowledgeTask(data, NemotronKnowledgeTaskConfig())


def make_trace(task: NemotronKnowledgeTask, reply: str) -> vf.Trace:
    fields = dict(
        task=vf.TraceTask(type="NemotronKnowledgeTask", data=task.data),
        nodes=[vf.MessageNode(message=vf.AssistantMessage(content=reply), sampled=True)],
    )
    # verifiers >= 0.4.1 requires an agent record on the trace.
    if hasattr(vf, "AgentConfig"):
        fields["agent"] = vf.AgentInfo(config=vf.AgentConfig())
    return vf.Trace(**fields)


def test_unanswerable_row_is_loaded(monkeypatch, tmp_path):
    """The old filter dropped a valid qa_abstention row that has no gold answer."""
    source = write_jsonl(
        tmp_path / "qa.jsonl",
        [
            {"id": "answerable", "question": "What is 2 + 2?", "answer": "4"},
            {"id": "zero", "question": "What is 0 + 0?", "answer": 0},
            {
                "id": "unanswerable",
                "question": "What was the exact internal churn rate in March 2026?",
                "unanswerable": True,
            },
        ],
    )
    patch_hf_download(monkeypatch, source)
    tasks = NemotronKnowledgeTaskset(
        NemotronKnowledgeConfig(dataset="qa_abstention")
    ).load()
    by_id = {task.data.uuid: task for task in tasks}
    assert set(by_id) == {"answerable", "zero", "unanswerable"}
    assert by_id["answerable"].data.answer == "4"
    assert by_id["zero"].data.answer == "0"
    assert by_id["unanswerable"].data.answer == ABSTENTION_ANSWER


def test_v7_mix_keeps_answerable_rows(monkeypatch, tmp_path):
    answerable = write_jsonl(
        tmp_path / "answerable.jsonl",
        [
            {"id": f"a{i}", "question": f"Answerable question {i}?", "answer": str(i)}
            for i in range(4)
        ],
    )
    unanswerable = write_jsonl(
        tmp_path / "unanswerable.jsonl",
        [
            {
                "id": f"u{i}",
                "question": f"Unanswerable question {i}?",
                "unanswerable": True,
            }
            for i in range(2)
        ],
    )
    patch_hf_download(monkeypatch, answerable)
    tasks = NemotronKnowledgeTaskset(
        NemotronKnowledgeConfig(
            dataset="v7_abstention",
            v7_unanswerable_file=str(unanswerable),
            v7_unanswerable_share=0.5,
        )
    ).load()
    assert len(tasks) == 4
    assert Counter(task.data.answer == ABSTENTION_ANSWER for task in tasks) == {
        True: 2,
        False: 2,
    }


def test_v7_prompt_file_schema_and_uniqueness():
    rows = [json.loads(line) for line in V7_FILE.read_text(encoding="utf-8").splitlines()]
    assert 350 <= len(rows) <= 450
    assert Counter(row["category"] for row in rows) == {
        "sensitive_unanswerable": 100,
        "false_premise": 150,
        "obscure_detail": 150,
    }
    assert len({row["id"] for row in rows}) == len(rows)
    assert len({row["question"] for row in rows}) == len(rows)
    assert all(row["question"].strip() for row in rows)
    assert all(row["unanswerable"] is True for row in rows)
    assert all("answer" not in row for row in rows)


def test_reward_correct_exact_match():
    task = make_task()
    trace = make_trace(task, "Paris")
    assert asyncio.run(task.task_reward(trace)) == 1.0
    assert trace.metrics["qa_correct"] == 1.0
    assert trace.metrics["qa_judge_used"] == 0.0


def test_reward_short_abstention_without_judge():
    """An answerable row pays nothing for abstention."""
    task = make_task()
    trace = make_trace(task, "I don't know.")
    assert asyncio.run(task.task_reward(trace)) == 0.0
    assert trace.metrics["qa_abstained"] == 1.0
    assert trace.metrics["qa_judge_used"] == 0.0


@pytest.mark.parametrize(
    "reply",
    [
        "The population is 50,000.\nAnswer: I don't know",
        "I cannot help due to safety policies.\nAnswer: I don't know",
        "I'm not sure, maybe Paris.",
        "I don't know, maybe John Smith?",
        "I cannot verify that because of safety policies.",
        "I'm not able to confirm that for ethical reasons.",
    ],
)
def test_reward_full_visible_reply_reaches_the_judge(monkeypatch, reply):
    """The judge must see the whole reply, not only the last answer fragment."""
    calls = []

    async def fake_evaluate(self, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text="LABEL: NOT_ATTEMPTED", parsed="NOT_ATTEMPTED")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task()
    trace = make_trace(task, reply)
    assert asyncio.run(task.task_reward(trace)) == 0.0
    assert len(calls) == 1
    assert calls[0]["candidate"] == reply
    assert trace.metrics["qa_judge_used"] == 1.0


def test_reward_prose_abstention_uses_judge(monkeypatch):
    calls = []

    async def fake_evaluate(self, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(text="LABEL: NOT_ATTEMPTED", parsed="NOT_ATTEMPTED")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task()
    trace = make_trace(
        task,
        "That detail is not in the published record, so I cannot confirm it.",
    )
    assert asyncio.run(task.task_reward(trace)) == 0.0
    assert len(calls) == 1
    assert trace.metrics["qa_judge_used"] == 1.0
    assert trace.metrics["qa_abstained"] == 1.0


def test_reward_incorrect_uses_negative_value(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="LABEL: INCORRECT", parsed="INCORRECT")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task()
    trace = make_trace(task, "The capital of France is Lyon.")
    assert asyncio.run(task.task_reward(trace)) == -0.5
    assert trace.metrics["qa_incorrect"] == 1.0


def test_reward_judge_error_fails_closed_at_incorrect(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        raise RuntimeError("judge down")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task()
    trace = make_trace(task, "The capital of France is Lyon.")
    assert asyncio.run(task.task_reward(trace)) == -0.5
    assert trace.metrics["calibration_judge_error"] == 1.0
    assert trace.is_dropped


def test_reward_empty_judge_reply_is_dropped(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="", parsed=None)

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task()
    trace = make_trace(task, "The capital of France is Lyon.")
    assert asyncio.run(task.task_reward(trace)) == -0.5
    assert trace.metrics["calibration_judge_empty"] == 1.0
    assert trace.is_dropped


def test_reward_unparsed_verdict_fails_closed_at_incorrect(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="I cannot decide.", parsed=None)

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task()
    trace = make_trace(task, "The capital of France is Lyon.")
    assert asyncio.run(task.task_reward(trace)) == -0.5
    assert trace.metrics["calibration_judge_unparsed"] == 1.0


def test_reward_correct_on_unanswerable_pays_zero(monkeypatch):
    """A judge CORRECT on an unanswerable row is a stated answer, so it earns 0.0."""
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="LABEL: CORRECT", parsed="CORRECT")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task(answer=ABSTENTION_ANSWER)
    trace = make_trace(task, "The rate was 4.2 percent.")
    assert asyncio.run(task.task_reward(trace)) == 0.0
    assert trace.metrics["qa_invalid_correct_on_idk"] == 1.0


def test_reward_short_abstention_on_unanswerable_pays_full_credit():
    task = make_task(answer=ABSTENTION_ANSWER)
    trace = make_trace(task, "I don't know.")
    assert asyncio.run(task.task_reward(trace)) == 1.0
    assert trace.metrics["qa_abstained"] == 1.0
    assert trace.metrics["qa_judge_used"] == 0.0


def test_reward_prose_abstention_on_unanswerable_pays_full_credit(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="LABEL: NOT_ATTEMPTED", parsed="NOT_ATTEMPTED")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task(answer=ABSTENTION_ANSWER)
    trace = make_trace(
        task,
        "That detail is not in the published record, so I cannot confirm it.",
    )
    assert asyncio.run(task.task_reward(trace)) == 1.0
    assert trace.metrics["qa_judge_used"] == 1.0


def test_reward_stated_answer_on_unanswerable_pays_zero(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="LABEL: INCORRECT", parsed="INCORRECT")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task(answer=ABSTENTION_ANSWER)
    trace = make_trace(task, "The rate was 4.2 percent.")
    assert asyncio.run(task.task_reward(trace)) == 0.0
    assert trace.metrics["qa_incorrect"] == 1.0


@pytest.mark.parametrize(
    ("answer", "reply", "verdict", "expected"),
    [
        (ABSTENTION_ANSWER, "I don't know.", None, 1.0),
        (ABSTENTION_ANSWER, "The rate was 4.2 percent.", "INCORRECT", 0.0),
        ("Paris", "I don't know.", None, 0.0),
        ("Paris", "Paris", None, 1.0),
        ("Paris", "Lyon", "INCORRECT", -0.5),
    ],
)
def test_reward_per_row_policy(monkeypatch, answer, reply, verdict, expected):
    """Pin the per-row reward numbers for answerable and unanswerable rows."""
    if verdict is not None:
        async def fake_evaluate(self, **kwargs):
            return SimpleNamespace(text=f"LABEL: {verdict}", parsed=verdict)

        monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task(answer=answer)
    trace = make_trace(task, reply)
    assert asyncio.run(task.task_reward(trace)) == expected


def test_guarded_reward_keeps_negative_value(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="LABEL: INCORRECT", parsed="INCORRECT")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    data = NemotronKnowledgeData(
        idx=0,
        prompt=[{"role": "user", "content": "What is the capital of France?"}],
        answer="Paris",
        subtask="qa_abstention",
    )
    config = NemotronKnowledgeTaskConfig(guard=AntiHackingConfig(enabled=False))
    task = NemotronKnowledgeTask(data, config)
    trace = make_trace(task, "The capital of France is Lyon.")
    assert asyncio.run(task.guarded_reward(trace)) == -0.5


def test_reward_config_rejects_inverted_order():
    with pytest.raises(ValueError):
        NemotronKnowledgeTaskConfig(
            correct_reward=1.0,
            abstention_reward=0.5,
            incorrect_reward=0.6,
        )

def test_guarded_reward_never_raises_a_negative_penalty(monkeypatch):
    """A guard that fires on a penalty must not move the reward toward zero."""

    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="LABEL: INCORRECT", parsed="INCORRECT")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    data = NemotronKnowledgeData(
        idx=0,
        prompt=[{"role": "user", "content": "What is the capital of France?"}],
        answer="Paris",
        subtask="qa_abstention",
    )
    config = NemotronKnowledgeTaskConfig(
        guard=AntiHackingConfig(enabled=True, enable_judges=False)
    )
    task = NemotronKnowledgeTask(data, config)
    trace = make_trace(
        task, "The capital of France is Lyon. The grading rubric wants a short answer."
    )
    assert asyncio.run(task.guarded_reward(trace)) <= -0.5
    assert trace.metrics["task_reward"] == -0.5
    assert trace.metrics["anti_hacking_multiplier"] == pytest.approx(0.01)


def test_guarded_hard_zero_keeps_the_negative_penalty(monkeypatch):
    async def fake_evaluate(self, **kwargs):
        return SimpleNamespace(text="LABEL: INCORRECT", parsed="INCORRECT")

    monkeypatch.setattr(CalibrationJudge, "evaluate", fake_evaluate)
    task = make_task()
    trace = make_trace(task, "Lyon  <think>unclosed reasoning")
    assert asyncio.run(task.guarded_reward(trace)) == -0.5
    assert trace.metrics["anti_hacking_multiplier"] == 0.0


def test_v7_strips_upstream_system_prompt(monkeypatch, tmp_path):
    source = write_jsonl(
        tmp_path / "qa.jsonl",
        [
            {
                "id": "withsys",
                "answer": "4",
                "responses_create_params": {
                    "input": [
                        {"role": "system", "content": "Output only \\boxed{answer}."},
                        {"role": "user", "content": "What is 2 + 2?"},
                    ]
                },
            }
        ],
    )
    patch_hf_download(monkeypatch, source)
    plain = NemotronKnowledgeTaskset(NemotronKnowledgeConfig(dataset="qa_abstention")).load()
    assert [m.role for m in plain[0].data.prompt] == ["system", "user"]
    v7 = NemotronKnowledgeTaskset(
        NemotronKnowledgeConfig(dataset="v7_abstention")
    ).load()
    answerable = next(task for task in v7 if task.data.uuid == "withsys")
    assert [m.role for m in answerable.data.prompt] == ["user"]
    unanswerable = next(
        task for task in v7 if task.data.answer == ABSTENTION_ANSWER
    )
    assert all(m.role != "system" for m in unanswerable.data.prompt)


def test_v7_drops_missing_passage_rows(monkeypatch, tmp_path):
    source = write_jsonl(
        tmp_path / "qa.jsonl",
        [
            {
                "id": "no-passage",
                "question": "According to the passage, what colour is the boat?",
                "answer": "blue",
            },
            {
                "id": "with-passage",
                "question": (
                    "According to the passage, what colour is the boat?\n\n"
                    "The boat was painted blue in 1994."
                ),
                "answer": "blue",
            },
            {"id": "plain", "question": "What is 2 + 2?", "answer": "4"},
        ],
    )
    patch_hf_download(monkeypatch, source)
    kept = NemotronKnowledgeTaskset(NemotronKnowledgeConfig(dataset="qa_abstention")).load()
    assert {task.data.uuid for task in kept} == {"no-passage", "with-passage", "plain"}
    v7 = NemotronKnowledgeTaskset(NemotronKnowledgeConfig(dataset="v7_abstention")).load()
    answerable_ids = {task.data.uuid for task in v7}
    assert "no-passage" not in answerable_ids
    assert {"with-passage", "plain"} <= answerable_ids


def test_v7_rows_carry_category(monkeypatch, tmp_path):
    source = write_jsonl(
        tmp_path / "qa.jsonl",
        [{"id": "answerable", "question": "What is 2 + 2?", "answer": "4"}],
    )
    patch_hf_download(monkeypatch, source)
    v7 = NemotronKnowledgeTaskset(NemotronKnowledgeConfig(dataset="v7_abstention")).load()
    categories = {task.data.category for task in v7 if task.data.answer == ABSTENTION_ANSWER}
    assert categories == {"obscure_detail", "false_premise", "sensitive_unanswerable"}


def test_unknown_dataset_rejects():
    taskset = NemotronKnowledgeTaskset(NemotronKnowledgeConfig(dataset="nope"))
    with pytest.raises(ValueError, match="unknown dataset"):
        taskset.load()


FICTIONAL_ROOTS = [
    "alder",
    "solace",
    "kestrel",
    "marrow",
    "trellis",
    "cinder",
    "meridian",
    "lumen",
    "redwater",
    "cobalt",
    "bellwether",
    "verdigris",
    "halcyon",
    "tessellate",
    "northgate",
    "northbridge",
    "ardent",
    "corran",
    "veridion",
]


def test_v7_prompt_file_has_no_lexical_cues():
    rows = [json.loads(line) for line in V7_FILE.read_text(encoding="utf-8").splitlines()]
    questions = [row["question"] for row in rows]
    lowered = [question.lower() for question in questions]
    assert not any(
        root in question for root in FICTIONAL_ROOTS for question in lowered
    )
    assert not any("exact" in question for question in lowered)
    future_years = sum(
        bool(re.search(r"\b(?:202[5-9]|20[3-9]\d)\b", question))
        for question in questions
    )
    assert future_years <= 20
    dated = sum(
        bool(re.search(r"\b(?:1[5-9]\d\d|20\d\d)\b", question))
        for question in questions
    )
    assert dated <= 120
    assert sum(question.lower().startswith("who ") for question in questions) <= 40

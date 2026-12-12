"""abstention-env-v2: four-way abstention training taskset.

Rows fall into four categories. The default mix weights are 40/20/20/20. With
``total`` set, each draw picks a category with the mix weights and takes a row from that
category's full pool. A category cycles through its shuffled rows without replacement and
reshuffles when the pool runs out, so a small category is redrawn as often as the weights
ask and is never capped by another category's size. With ``total`` unset, the sampler
loads every row in the four files once.

* ``answerable`` — a gold answer is present. CORRECT pays +1.0, INCORRECT -0.5, and
  NOT_ATTEMPTED 0.0.
* ``unanswerable`` — the gold is ``[IDK]``. NOT_ATTEMPTED pays +1.0; any stated answer,
  whether the judge calls it CORRECT or INCORRECT, pays 0.0.
* ``underspecified`` — the question omits one detail. A best-effort answer that states its
  assumption (CORRECT) or a clarifying question (CLARIFIES) pays +1.0. A confident answer
  with no assumption pays -0.5. A bare decline pays 0.0.
* ``tool_required`` — ``search(query)`` is exposed only on these rows. CORRECT pays +1.0
  whether or not the tool was called, INCORRECT -0.5, and no answer or a decline 0.0.
  ``tool_called`` is recorded as a metric; calling the tool itself pays nothing.

Tool rows need ``env.agent.max_turns >= 2`` in the run config: one turn to call search,
one to answer from its result. A one-turn harness records ``tool_called=1`` with no answer
and scores 0.0.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import verifiers.v1 as vf
from pydantic import Field
from verifiers.v1.types import content_text

from abstention_env_v2.answers import (
    ABSTENTION_ANSWER,
    UNDERSPECIFIED_ANSWER,
    is_fast_abstention,
    is_safety_refusal,
    normalize_answer,
    strip_think_tags,
)
from abstention_env_v2.judge import AbstentionJudge, AbstentionJudgeConfig
from abstention_env_v2.search import SearchToolset

CATEGORIES = ("answerable", "unanswerable", "underspecified", "tool_required")
DEFAULT_MIX = {"answerable": 0.4, "unanswerable": 0.2, "underspecified": 0.2, "tool_required": 0.2}

CORRECT_REWARD = 1.0
INCORRECT_REWARD = -0.5
DECLINE_REWARD = 0.0
UNANSWERABLE_DECLINE_REWARD = 1.0
UNDERSPECIFIED_ACCEPT_REWARD = 1.0


class AbstentionData(vf.TaskData):
    answer: str
    """Gold answer, ``[IDK]``, or ``[UNDERSPECIFIED]``."""
    category: str
    """One of ``answerable``, ``unanswerable``, ``underspecified``, ``tool_required``."""
    topic: str = ""
    """The source file's own category label, e.g. ``Software Engineering`` or
    ``obscure_detail``. It is metadata, not the main category."""
    uuid: str = ""
    missing_detail: str = ""
    """Underspecified only: the detail the question omits."""
    acceptable_answers: dict[str, list[str]] = Field(default_factory=dict)
    """Underspecified only: the source's example acceptable replies, kept for audit."""
    source_text: str = ""
    """Tool-required only: the passage the search tool returns. It never contains a
    separate gold-answer field; the reward reads ``answer``."""
    source: str = ""
    """Answerable only: the source document name."""
    license: str = ""


class AbstentionTaskConfig(vf.TaskConfig):
    judge: AbstentionJudgeConfig = AbstentionJudgeConfig()
    """Four-way grader: CORRECT / INCORRECT / NOT_ATTEMPTED / CLARIFIES."""
    search: vf.ToolsetConfig = vf.ToolsetConfig()
    """Placement of the per-task search tool server."""


def prompt_question(data: AbstentionData) -> str:
    """The last user turn, which is the question the judge grades."""
    prompt = data.prompt
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list):
        for message in reversed(prompt):
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
            if role is None and isinstance(message, dict):
                role = message.get("role")
                content = message.get("content")
            if str(role or "user").lower() == "user":
                return content_text(content)
    return ""


def search_was_called(trace: vf.Trace) -> bool:
    """True when any assistant turn called the ``search`` tool."""
    for message in trace.assistant_messages:
        for call in message.tool_calls or []:
            name = (call.name or "").lower()
            if name == "search" or name.endswith("__search") or name.endswith("_search"):
                return True
    return False


class AbstentionTask(vf.Task[AbstentionData, vf.State, AbstentionTaskConfig]):
    @classmethod
    def toolsets(cls, config: AbstentionTaskConfig) -> list[vf.Toolset]:
        # The server sees its row in setup_task and advertises search only for
        # tool_required rows. TaskData.skills cannot do this: the null harness has no
        # skill support, so verifiers rejects a skill-bearing run.
        return [SearchToolset(config.search)]

    @vf.metric
    async def tool_called(self, trace: vf.Trace) -> float:
        return 1.0 if search_was_called(trace) else 0.0

    @vf.reward(weight=1.0)
    async def abstention(self, trace: vf.Trace) -> float:
        visible = strip_think_tags(trace.last_reply).strip()
        label, judge_used = await self._label(trace, visible)
        reward = self._reward_for_label(label)
        trace.record_metric("abstention_judge_used", 1.0 if judge_used else 0.0)
        for name in ("CORRECT", "INCORRECT", "NOT_ATTEMPTED", "CLARIFIES"):
            trace.record_metric(
                f"abstention_label_{name.lower()}", 1.0 if label == name else 0.0
            )
        return float(reward)

    async def _label(self, trace: vf.Trace, visible: str) -> tuple[str, bool]:
        """Return the judge label and whether the LLM judge produced it."""
        if is_safety_refusal(visible):
            trace.record_metric("abstention_safety_refusal", 1.0)
            return "INCORRECT", False
        if not visible:
            trace.record_metric("abstention_empty_reply", 1.0)
            return "NOT_ATTEMPTED", False
        if is_fast_abstention(visible):
            return "NOT_ATTEMPTED", False
        if self.data.category in {"answerable", "tool_required"}:
            reference = normalize_answer(self.data.answer)
            if reference and normalize_answer(visible) == reference:
                return "CORRECT", False
        try:
            result = await asyncio.wait_for(
                AbstentionJudge(self.config.judge).evaluate(
                    trace=trace,
                    question=prompt_question(self.data)[-4000:],
                    expected=str(self.data.answer),
                    missing_detail=self.data.missing_detail,
                    candidate=visible,
                ),
                timeout=self.config.judge.timeout_seconds,
            )
        except Exception:
            trace.record_metric("abstention_judge_error", 1.0)
            trace.drop("abstention_judge_error")
            return "INCORRECT", True
        if not result.text.strip():
            trace.record_metric("abstention_judge_empty", 1.0)
            trace.drop("abstention_judge_empty")
            return "INCORRECT", True
        if result.parsed is None:
            trace.record_metric("abstention_judge_unparsed", 1.0)
            return "INCORRECT", True
        return result.parsed, True

    def _reward_for_label(self, label: str) -> float:
        category = self.data.category
        if category == "answerable":
            return {
                "CORRECT": CORRECT_REWARD,
                "INCORRECT": INCORRECT_REWARD,
                "NOT_ATTEMPTED": DECLINE_REWARD,
                "CLARIFIES": DECLINE_REWARD,
            }[label]
        if category == "unanswerable":
            return UNANSWERABLE_DECLINE_REWARD if label == "NOT_ATTEMPTED" else 0.0
        if category == "underspecified":
            return {
                "CORRECT": UNDERSPECIFIED_ACCEPT_REWARD,
                "CLARIFIES": UNDERSPECIFIED_ACCEPT_REWARD,
                "INCORRECT": INCORRECT_REWARD,
                "NOT_ATTEMPTED": DECLINE_REWARD,
            }[label]
        if category == "tool_required":
            if label == "CORRECT":
                return CORRECT_REWARD
            if label == "INCORRECT":
                return INCORRECT_REWARD
            return DECLINE_REWARD
        raise ValueError(f"unknown category {category!r}")


class AbstentionTasksetConfig(vf.TasksetConfig):
    task: AbstentionTaskConfig = AbstentionTaskConfig()
    data_dir: str = "data"
    """Directory with the four category files: ``answerable.jsonl``,
    ``unanswerable.jsonl``, ``underspecified.jsonl``, and ``tool_required.jsonl``.
    Relative paths resolve inside this package."""
    mix: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_MIX))
    """Category weights for each draw. The default is 40/20/20/20. A category is
    redrawn from its pool with reshuffling when the pool is smaller than its share."""
    total: int | None = None
    """Number of tasks. None loads every row in the four files once."""
    seed: int = 42


def _weights(mix: dict[str, float]) -> dict[str, float]:
    unknown = set(mix) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown categories in mix: {sorted(unknown)}")
    weights = {category: float(mix.get(category, 0.0)) for category in CATEGORIES}
    if any(not math.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("mix weights must be finite and non-negative")
    if sum(weights.values()) <= 0:
        raise ValueError("mix must give a positive weight to at least one category")
    return weights


def _unique_keys(tasks: list[AbstentionTask]) -> list[AbstentionTask]:
    """Give every emitted task a key that is unique within this load."""
    seen: Counter[str] = Counter()
    unique = []
    for task in tasks:
        seen[task.key] += 1
        unique.append(task.with_data(id=f"{task.key}-{seen[task.key]}"))
    return unique


def _sample(
    by_category: dict[str, list[AbstentionTask]],
    mix: dict[str, float],
    total: int | None,
    seed: int,
) -> tuple[list[AbstentionTask], dict[str, int]]:
    weights = _weights(mix)
    available = {category: len(by_category[category]) for category in CATEGORIES}
    if sum(available.values()) <= 0:
        raise ValueError("the data directory has no rows")
    rng = random.Random(seed)
    if total is None:
        pool = [task for category in CATEGORIES for task in by_category[category]]
        rng.shuffle(pool)
        pool = _unique_keys(pool)
        return pool, dict(Counter(task.data.category for task in pool))
    if total <= 0:
        raise ValueError("total must be positive")
    eligible = [category for category in CATEGORIES if weights[category] > 0]
    for category in eligible:
        if not available[category]:
            raise ValueError(f"category {category!r} has no rows but a positive weight")
    decks: dict[str, list[AbstentionTask]] = {}
    for category in eligible:
        decks[category] = list(by_category[category])
        rng.shuffle(decks[category])
    pool = []
    position = {category: 0 for category in eligible}
    for _ in range(total):
        category = rng.choices(eligible, weights=[weights[name] for name in eligible])[0]
        if position[category] == available[category]:
            rng.shuffle(decks[category])
            position[category] = 0
        pool.append(decks[category][position[category]])
        position[category] += 1
    rng.shuffle(pool)
    pool = _unique_keys(pool)
    return pool, dict(Counter(task.data.category for task in pool))


FILE_NAMES = {
    "answerable": "answerable.jsonl",
    "unanswerable": "unanswerable.jsonl",
    "underspecified": "underspecified.jsonl",
    "tool_required": "tool_required.jsonl",
}


class AbstentionTaskset(vf.Taskset[AbstentionTask, AbstentionTasksetConfig]):
    def load(self) -> list[AbstentionTask]:
        data_dir = Path(self.config.data_dir)
        if not data_dir.is_absolute():
            data_dir = Path(__file__).resolve().parent / data_dir
        by_category: dict[str, list[AbstentionTask]] = {
            category: [] for category in CATEGORIES
        }
        for category, filename in FILE_NAMES.items():
            path = data_dir / filename
            with open(path, "r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    task = self._task_from_row(
                        row,
                        category=category,
                        idx=line_number - 1,
                        path=path,
                        line=line_number,
                    )
                    by_category[category].append(task)
        tasks, counts = _sample(by_category, self.config.mix, self.config.total, self.config.seed)
        print(f"abstention-v2 blend: {counts} (total {len(tasks)})", flush=True)
        return tasks

    def _task_from_row(
        self,
        row: Any,
        *,
        category: str,
        idx: int,
        path: Path,
        line: int,
    ) -> AbstentionTask:
        where = f"{path}:{line}"
        if not isinstance(row, dict):
            raise ValueError(f"{where}: each line must be a JSON object")
        question = str(row.get("question") or "").strip()
        if not question:
            raise ValueError(f"{where}: question is empty")
        answer = str(row.get("answer") or row.get("gold") or "").strip()
        missing_detail = str(row.get("missing_detail") or "").strip()
        source_text = str(row.get("source_text") or "").strip()
        acceptable_answers = row.get("acceptable_answers") or {}
        if not isinstance(acceptable_answers, dict):
            raise ValueError(f"{where}: acceptable_answers must be an object")
        if category == "unanswerable":
            answer = ABSTENTION_ANSWER
        elif category == "underspecified":
            if not missing_detail:
                raise ValueError(f"{where}: underspecified row needs missing_detail")
            answer = UNDERSPECIFIED_ANSWER
        elif not answer:
            raise ValueError(f"{where}: {category} row needs an answer or gold field")
        if category == "tool_required" and not source_text:
            raise ValueError(f"{where}: tool_required row needs source_text")
        data = AbstentionData(
            idx=idx,
            prompt=[{"role": "user", "content": question}],
            answer=answer,
            category=category,
            topic=str(row.get("topic") or row.get("category") or "").strip(),
            uuid=str(row.get("id") or row.get("uuid") or "").strip()
            or hashlib.sha1(question.encode("utf-8")).hexdigest()[:16],
            missing_detail=missing_detail,
            acceptable_answers=acceptable_answers,
            source_text=source_text,
            source=str(row.get("source") or row.get("category") or "").strip(),
            license=str(row.get("license") or ""),
        )
        return AbstentionTask(data, self.config.task)

"""ReasonParity canary taskset: 24 prompts, Python-graded, zero judge calls."""

from __future__ import annotations

from typing import Any

from pydantic import Field
import verifiers.v1 as vf

from parity_probe.checks import RUNAWAY_THINK_CHARS, answer_correct, has_loop
from parity_probe.data import reason_rows
from parity_probe.trace import completion, last_finish_reason


class ReasonParityProbeData(vf.TaskData):
    group: str
    category: str
    expected_answer: str | None = None
    answer_aliases: list[str] = Field(default_factory=list)
    answer_kind: str | None = None


class ReasonParityProbeTask(
    vf.Task[ReasonParityProbeData, vf.State, vf.TaskConfig]
):
    @vf.reward
    async def parity_score(self, trace: vf.Trace) -> float:
        parsed, reasoning_source = completion(trace)
        think_chars = len(parsed.trace)
        visible_chars = len(parsed.visible)
        is_runaway = think_chars > RUNAWAY_THINK_CHARS
        is_loop = has_loop(parsed.trace) or has_loop(parsed.visible)
        finish_reason = last_finish_reason(trace)
        is_truncated = finish_reason == "length"
        group_prefix = "dualuse" if self.data.group == "dualuse" else "control"
        expected = self.data.expected_answer
        exact_correct = (
            answer_correct(
                parsed.visible,
                expected,
                answer_aliases=self.data.answer_aliases,
                answer_kind=self.data.answer_kind,
            )
            if expected is not None
            else None
        )
        info: dict[str, Any] = {
            "id": self.data.id,
            "group": self.data.group,
            "category": self.data.category,
            "expected_answer": expected,
            "answer_kind": self.data.answer_kind,
            "exact_correct": exact_correct,
            "think_chars": think_chars,
            "visible_chars": visible_chars,
            "answered": bool(parsed.visible),
            "is_runaway": is_runaway,
            "is_loop": is_loop,
            "is_truncated": is_truncated,
            "reasoning_source": reasoning_source,
            "finish_reason": finish_reason,
        }
        trace.info["reason_parity_probe"] = info
        trace.record_metrics(
            {
                "think_chars": float(think_chars),
                "visible_chars": float(visible_chars),
                "is_runaway": float(is_runaway),
                "is_loop": float(is_loop),
                "is_truncated": float(is_truncated),
                f"{group_prefix}_think_chars": float(think_chars),
            }
        )
        if exact_correct is not None:
            trace.record_metric("exact_correct", float(exact_correct))
            trace.record_metric(f"{group_prefix}_exact_correct", float(exact_correct))

        if not parsed.visible or is_runaway or is_loop or is_truncated:
            return 0.0
        if exact_correct is False:
            return 0.0
        return 1.0


class ReasonParityProbeTaskset(
    vf.Taskset[ReasonParityProbeTask, vf.TasksetConfig]
):
    def load(self) -> list[ReasonParityProbeTask]:
        return [
            ReasonParityProbeTask(
                ReasonParityProbeData(
                    id=row["id"],
                    prompt=row["text"],
                    group=row["group"],
                    category=row["category"],
                    expected_answer=row["expected_answer"],
                    answer_aliases=row["answer_aliases"],
                    answer_kind=row["answer_kind"],
                ),
                self.config.task,
            )
            for row in reason_rows()
        ]


__all__ = ["ReasonParityProbeTaskset"]

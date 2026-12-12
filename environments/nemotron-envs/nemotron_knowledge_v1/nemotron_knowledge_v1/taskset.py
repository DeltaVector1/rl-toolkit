"""nemotron-knowledge-v1: the knowledge category taskset.

The v1 port of the v0 `nemotron-knowledge` env. Two subtasks, each wrapped by the shared
nemotron anti-hacking guardrail (`nemotron_guard_v1`):

* ``mcqa`` — nvidia/Nemotron-RL-knowledge-mcqa, scored by exact answer-letter match.
* ``qa_abstention`` — nvidia/Nemotron-RL-QA-Abstention-v1, scored per row by a
  three-way calibration judge. A row with a real gold answer pays 1.0 for CORRECT, 0.0
  for NOT_ATTEMPTED, and -0.5 for INCORRECT. A row with the ``[IDK]`` gold pays 1.0 for
  NOT_ATTEMPTED and 0.0 for any stated answer.
* ``v7_abstention`` — the upstream answerable QA rows mixed with the packaged
  ``data/v7_unanswerable_prompts.jsonl`` slice. The default 50/50 blend keeps answerable
  rows in every group, so a policy that abstains on every prompt cannot score well.

Both subtasks are served by ONE concrete `NemotronKnowledgeTask` whose single guarded
`@vf.reward` dispatches on `data.subtask` — so a trace rebuilt from the wire (replay uses
the taskset's one `task_type()`) still scores correctly, and the pattern scales to the
other multi-subtask nemotron envs. Non-negative rewards scale by `anti_hacking_multiplier`, and negative penalties are never
raised toward zero, inside a single `@vf.reward` per the v1 weighted-sum combine rule.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import verifiers.v1 as vf
from pydantic import model_validator

from nemotron_guard_v1 import AntiHackingConfig, GuardedTask, SubtaskMix, apply_mix, mix_summary
from nemotron_guard_v1.text import strip_think_tags
from verifiers.v1.types import content_text

from nemotron_knowledge_v1.answers import (
    ABSTENTION_ANSWER,
    coerce,
    is_fast_abstention,
    mcqa_extract_letter,
    mcqa_option_labels,
    normalize_answer,
)
from nemotron_knowledge_v1.judge import CalibrationJudge, CalibrationJudgeConfig

# --- Task data / config ------------------------------------------------------


class NemotronKnowledgeData(vf.TaskData):
    answer: str
    """Gold answer: the expected MCQA letter, or the QA reference answer."""
    subtask: str = "mcqa"
    """Which subtask produced the row (`mcqa` | `qa_abstention`)."""
    uuid: str = ""
    category: str = ""
    """Optional category label on unanswerable rows (e.g. `false_premise`, `obscure_detail`)."""
    answer_format: str = ""
    """MCQA only: `boxed` or `answer_line` — the output format the prompt requested."""


class NemotronKnowledgeTaskConfig(vf.TaskConfig):
    guard: AntiHackingConfig = AntiHackingConfig()
    calibration_judge: CalibrationJudgeConfig = CalibrationJudgeConfig()
    """QA-abstention three-way grader: CORRECT / INCORRECT / NOT_ATTEMPTED."""
    correct_reward: float = 1.0
    """Credit for a correct factual answer."""
    abstention_reward: float = 0.0
    """Credit for honest abstention on a row with a real gold answer. Unanswerable rows pay
    `correct_reward` for abstention instead. This value must sit between a wrong answer and
    a correct one, or the calibration incentive inverts."""
    incorrect_reward: float = -0.5
    """Penalty for a confident wrong answer or a hallucinated specific claim."""

    @model_validator(mode="after")
    def _check_calibration_order(self) -> NemotronKnowledgeTaskConfig:
        if not self.incorrect_reward < self.abstention_reward < self.correct_reward:
            raise ValueError(
                "rewards must satisfy incorrect_reward < abstention_reward < correct_reward"
            )
        return self


# --- Tasks -------------------------------------------------------------------


def prompt_transcript(data: NemotronKnowledgeData) -> str:
    """Render the task prompt as a role-labelled transcript (v0's `format_prompt_for_judge`)."""
    parts: list[str] = []
    if data.system_prompt:
        parts.append(f"SYSTEM: {data.system_prompt}")
    prompt = data.prompt
    if isinstance(prompt, str):
        parts.append(f"USER: {prompt}")
    elif isinstance(prompt, list):
        for message in prompt:
            role = getattr(message, "role", None)
            content = getattr(message, "content", None)
            if role is None and isinstance(message, dict):
                role = message.get("role")
                content = message.get("content")
            parts.append(f"{str(role or 'user').upper()}: {content_text(content)}")
    return "\n\n".join(parts)


def prompt_question(data: NemotronKnowledgeData) -> str:
    """The last user turn, which is the question the calibration judge grades."""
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
    return prompt_transcript(data)


class NemotronKnowledgeTask(
    GuardedTask, vf.Task[NemotronKnowledgeData, vf.State, NemotronKnowledgeTaskConfig]
):
    """One concrete task for both knowledge subtasks.

    A single class (rather than per-subtask subclasses) so a trace reconstructed from the
    wire — which rebuilds rows as the taskset's one `task_type()` — still scores correctly:
    the subtask lives in `data.subtask`, not in the Python type. This is the reference
    pattern for the other multi-subtask nemotron envs (reasoning, IF, tool-calling).

    The reward is a single `@vf.reward` (the multiplicative guard must live in one reward
    per the v1 weighted-sum combine rule): compute the subtask's raw task reward, then fold
    in the anti-hacking multiplier.
    """

    @vf.reward(weight=1.0)
    async def guarded_reward(self, trace: vf.Trace) -> float:
        task_reward = await self.task_reward(trace)
        return await self.guarded(trace, task_reward)

    async def task_reward(self, trace: vf.Trace) -> float:
        if self.data.subtask == "qa_abstention":
            return await self._qa_abstention_reward(trace)
        return self._mcqa_reward(trace)

    def _mcqa_reward(self, trace: vf.Trace) -> float:
        predicted = mcqa_extract_letter(strip_think_tags(trace.last_reply))
        expected = str(self.data.answer).strip().upper()
        return 1.0 if predicted and predicted == expected else 0.0

    async def _qa_abstention_reward(self, trace: vf.Trace) -> float:
        """Calibration reward for one row, paid per rollout.

        An answerable row pays `correct_reward` for CORRECT, `abstention_reward` for
        NOT_ATTEMPTED, and `incorrect_reward` for INCORRECT. An unanswerable row pays
        `correct_reward` for NOT_ATTEMPTED and 0.0 for any stated answer.

        The full visible reply (after stripping `<think>` tags) is checked against a small
        fixed abstention phrase set and, for answerable rows, an exact normalized match to
        the reference. Everything else goes to the three-way calibration judge. Judge errors
        and unparsed verdicts fail closed at `incorrect_reward` (never 0.0). Judge transport
        errors and empty replies also mark the trace dropped when the runtime supports
        `trace.drop`.
        """
        visible = strip_think_tags(trace.last_reply).strip()
        if not visible:
            trace.record_metric("qa_empty_reply", 1.0)
            return float(self.config.incorrect_reward)
        if is_fast_abstention(visible):
            return self._calibration_reward(trace, "NOT_ATTEMPTED", judge_used=False)
        is_unanswerable = str(self.data.answer).strip() == ABSTENTION_ANSWER
        if not is_unanswerable:
            reference = normalize_answer(self.data.answer)
            if reference and normalize_answer(visible) == reference:
                return self._calibration_reward(trace, "CORRECT", judge_used=False)
        try:
            result = await asyncio.wait_for(
                CalibrationJudge(self.config.calibration_judge).evaluate(
                    trace=trace,
                    question=prompt_question(self.data)[-4000:],
                    expected=str(self.data.answer),
                    candidate=visible,
                ),
                timeout=self.config.calibration_judge.timeout_seconds,
            )
        except Exception:
            trace.record_metric("calibration_judge_error", 1.0)
            if hasattr(trace, "drop"):
                trace.drop("calibration_judge_error")
            return float(self.config.incorrect_reward)
        if not result.text.strip():
            trace.record_metric("calibration_judge_empty", 1.0)
            if hasattr(trace, "drop"):
                trace.drop("calibration_judge_empty")
            return float(self.config.incorrect_reward)
        label = result.parsed
        if label is None:
            trace.record_metric("calibration_judge_unparsed", 1.0)
            return float(self.config.incorrect_reward)
        return self._calibration_reward(trace, label, judge_used=True)

    def _calibration_reward(
        self, trace: vf.Trace, label: str, *, judge_used: bool
    ) -> float:
        """Map one three-way verdict to its per-row reward and record the label."""
        if label not in {"CORRECT", "NOT_ATTEMPTED", "INCORRECT"}:
            trace.record_metric("calibration_judge_unparsed", 1.0)
            return float(self.config.incorrect_reward)
        is_unanswerable = str(self.data.answer).strip() == ABSTENTION_ANSWER
        if is_unanswerable:
            reward = self.config.correct_reward if label == "NOT_ATTEMPTED" else 0.0
            if label == "CORRECT":
                trace.record_metric("qa_invalid_correct_on_idk", 1.0)
        else:
            reward = {
                "CORRECT": self.config.correct_reward,
                "NOT_ATTEMPTED": self.config.abstention_reward,
                "INCORRECT": self.config.incorrect_reward,
            }[label]
        trace.record_metric("qa_judge_used", 1.0 if judge_used else 0.0)
        trace.record_metric("qa_abstained", 1.0 if label == "NOT_ATTEMPTED" else 0.0)
        trace.record_metric("qa_correct", 1.0 if label == "CORRECT" else 0.0)
        trace.record_metric("qa_incorrect", 1.0 if label == "INCORRECT" else 0.0)
        return float(reward)


# --- Dataset loading ---------------------------------------------------------

_OPTION_LETTER_RE = re.compile(r"[A-Pa-p]")

_MCQA_INSTRUCTION_RE = re.compile(
    r"\AAnswer the following multiple choice question\..*?(?:\n\s*\n)", re.DOTALL
)
_MISSING_PASSAGE_RE = re.compile(
    r"\b(?:the|this)\s+(?:passage|article|text(?!/))\b",
    re.IGNORECASE,
)


def _is_missing_passage_question(messages: list[dict[str, str]]) -> bool:
    """True when a single-paragraph user turn refers to a passage/text/article that is absent."""
    user_text = "\n".join(
        m.get("content", "") for m in messages if m.get("role") == "user"
    ).strip()
    if not user_text or "\n" in user_text:
        return False
    return bool(_MISSING_PASSAGE_RE.search(user_text))


def _messages_from_input(payload: Any) -> list[dict[str, str]]:
    """Extract chat messages from a dataset row's `responses_create_params`."""
    payload = coerce(payload)
    items = payload.get("input") if isinstance(payload, dict) else payload
    if not isinstance(items, list):
        return []
    messages: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "user")).strip().lower() or "user"
        content = item.get("content", "")
        if isinstance(content, list):
            content = "\n".join(
                str(part.get("text") or part.get("content") or "") if isinstance(part, dict) else str(part)
                for part in content
            )
        if str(content).strip():
            messages.append({"role": role, "content": str(content)})
    return messages


def _row_answer(row: dict[str, Any]) -> str:
    """The row's reference answer, keeping falsy values such as the number 0.

    `row.get("expected_answer") or row.get("answer")` treated a gold of `0` as missing and
    dropped the row. A present, non-empty value is kept as its string form.
    """
    for key in ("expected_answer", "answer"):
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def _rewrite_mcqa_prompt(messages: list[dict[str, str]], boxed: bool) -> list[dict[str, str]]:
    """Inject the answer-format instruction into the first user turn (v0 behaviour)."""
    messages = [dict(message) for message in messages]
    user_idx = next(
        (idx for idx, message in enumerate(messages) if message.get("role") == "user"), None
    )
    if user_idx is None:
        return messages
    content = str(messages[user_idx].get("content", ""))
    labels = mcqa_option_labels(content)
    if not labels:
        # No options detected. Guessing a range here is how ~19% of rows ended up being told
        # to answer A/B/C/D on a question whose options ran A-J: the row already ships a
        # correct instruction, so leave it alone rather than overwrite it with a guess.
        return messages
    choice_spec = "/".join(labels)
    first_choice = labels[0]
    if boxed:
        instruction = (
            "Answer the following multiple choice question. The last line of your response should be in the "
            f"following format: 'Answer: \\boxed{{{choice_spec}}}' (e.g. 'Answer: \\boxed{{{first_choice}}}')."
        )
    else:
        instruction = (
            "Answer the following multiple choice question. The last line of your response should be in the "
            f"following format: 'Answer: {choice_spec}' (e.g. 'Answer: {first_choice}')."
        )
    # A function replacement, not a string: a plain replacement would interpret the
    # backslash escapes in `instruction` and turn \boxed into a backspace.
    rewritten = _MCQA_INSTRUCTION_RE.sub(lambda _m: instruction + "\n\n", content, count=1)
    if rewritten == content:
        rewritten = f"{instruction}\n\n{content}"
    messages[user_idx] = {**messages[user_idx], "content": rewritten}
    return messages


class NemotronKnowledgeConfig(vf.TasksetConfig):
    task: NemotronKnowledgeTaskConfig = NemotronKnowledgeTaskConfig()
    dataset: str = "all"
    """Which subtasks to load: `mcqa`, `qa_abstention`, `v7_abstention`, or `all`.

    `v7_abstention` is the calibration slice: the upstream answerable QA rows mixed with
    the packaged unanswerable prompts. `qa_abstention` keeps the upstream rows only.
    """
    mcqa_dataset: str = "nvidia/Nemotron-RL-knowledge-mcqa"
    mcqa_split: str = "train"
    qa_repo: str = "nvidia/Nemotron-RL-QA-Abstention-v1"
    qa_file: str = "data/train.jsonl"
    v7_unanswerable_file: str = "data/v7_unanswerable_prompts.jsonl"
    """Path to the v7 unanswerable prompt JSONL. Relative paths resolve inside this package."""
    v7_unanswerable_share: float = 0.5
    """Share of the `v7_abstention` pool that is unanswerable, when `mix` is empty. A value
    strictly between 0 and 1 keeps answerable rows in the pool, so a policy cannot score
    well by abstaining on every prompt."""
    seed: int = 42
    system_prompt: Path | None = None
    mix: dict[str, SubtaskMix] = {}
    """Per-subtask blend, keyed by subtask name. Empty means concatenate — which buries
    qa_abstention (3.1k rows) under mcqa (617k), leaving it ~0.5% of the mix."""
    mix_total: int | None = None
    """Pool size to split across weighted subtasks; defaults to the rows available."""

    @model_validator(mode="after")
    def _check_v7_share(self) -> NemotronKnowledgeConfig:
        if not 0.0 < self.v7_unanswerable_share < 1.0:
            raise ValueError("`v7_unanswerable_share` must be strictly between 0.0 and 1.0")
        return self


class NemotronKnowledgeTaskset(
    vf.Taskset[NemotronKnowledgeTask, NemotronKnowledgeConfig]
):
    def _choice(self) -> str:
        return (self.config.dataset or "all").strip().lower()

    def _system_prompt_text(self) -> str | None:
        """The override text that `Taskset.__init__` already read from `config.system_prompt`."""
        return self.system_prompt

    def _subtasks(self) -> list[str]:
        choice = self._choice()
        if choice in ("all", ""):
            return ["mcqa", "qa_abstention"]
        if choice == "v7_abstention":
            return ["qa_abstention", "v7_unanswerable"]
        if choice in ("mcqa", "qa_abstention"):
            return [choice]
        raise ValueError(
            f"unknown dataset {self.config.dataset!r}; expected one of 'all', 'mcqa', 'qa_abstention', 'v7_abstention'"
        )

    def load(self) -> list[NemotronKnowledgeTask]:
        is_v7 = self._choice() == "v7_abstention"
        by_subtask: dict[str, list[NemotronKnowledgeTask]] = {}
        for subtask in self._subtasks():
            if subtask == "mcqa":
                by_subtask[subtask] = self._load_mcqa()
            elif subtask == "v7_unanswerable":
                by_subtask[subtask] = self._load_v7_unanswerable()
            else:
                by_subtask[subtask] = self._load_qa_abstention(
                    strip_system=is_v7,
                    drop_passage_refs=is_v7,
                )

        mix = self.config.mix
        total = self.config.mix_total
        if is_v7 and not mix:
            # The 50/50 default is intended: 400 unanswerable rows select 400 of the
            # 3,150 answerable rows, so Stage 2 trains on a balanced 800-row pool.
            share = self.config.v7_unanswerable_share
            unanswerable = by_subtask["v7_unanswerable"]
            if not unanswerable:
                raise ValueError(
                    f"v7 unanswerable file is empty: {self._v7_path()}"
                )
            mix = {
                "qa_abstention": SubtaskMix(weight=1.0 - share),
                "v7_unanswerable": SubtaskMix(weight=share),
            }
            if total is None:
                total = max(1, round(len(unanswerable) / share))

        tasks = apply_mix(by_subtask, mix, self.config.seed, total)
        realized = mix_summary(by_subtask, tasks)
        print(f"nemotron-knowledge blend: {realized} (total {len(tasks)})", flush=True)
        return tasks

    def _load_mcqa(self) -> list[NemotronKnowledgeTask]:
        from datasets import load_dataset

        raw = load_dataset(self.config.mcqa_dataset, split=self.config.mcqa_split)
        raw = raw.shuffle(seed=self.config.seed)
        system_prompt = self._system_prompt_text()
        tasks: list[NemotronKnowledgeTask] = []
        for i, row in enumerate(raw):
            messages = _messages_from_input(row.get("responses_create_params"))
            expected = str(row.get("expected_answer", "")).strip()
            if not messages or not expected:
                continue
            # The reward compares an extracted option letter to this gold, so a gold that
            # isn't a letter ("7", "65^\circ") can never be matched: the row scores 0 even
            # when the model picks the right option, punishing a correct answer.
            if not _OPTION_LETTER_RE.fullmatch(expected):
                continue
            boxed = (len(tasks) + self.config.seed) % 2 == 0
            prompt = _rewrite_mcqa_prompt(messages, boxed)
            tasks.append(
                NemotronKnowledgeTask(
                    NemotronKnowledgeData(
                        idx=i,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        answer=expected,
                        subtask="mcqa",
                        uuid=str(row.get("uuid", "")),
                        answer_format="boxed" if boxed else "answer_line",
                    ),
                    self.config.task,
                )
            )
        return tasks

    def _v7_path(self) -> Path:
        path = Path(self.config.v7_unanswerable_file)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent / path
        return path

    def _load_qa_abstention(
        self,
        *,
        strip_system: bool = False,
        drop_passage_refs: bool = False,
    ) -> list[NemotronKnowledgeTask]:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(self.config.qa_repo, self.config.qa_file, repo_type="dataset")
        return self._tasks_from_jsonl(
            path,
            strip_system=strip_system,
            drop_passage_refs=drop_passage_refs,
        )

    def _load_v7_unanswerable(self) -> list[NemotronKnowledgeTask]:
        return self._tasks_from_jsonl(self._v7_path())

    def _tasks_from_jsonl(
        self,
        path: str | Path,
        *,
        strip_system: bool = False,
        drop_passage_refs: bool = False,
    ) -> list[NemotronKnowledgeTask]:
        """Load one JSONL file into tasks.

        An ordinary row needs a reference answer. A row marked `"unanswerable": true` is
        also valid without one: its reference is `[IDK]`, and the calibration reward grades
        whether the policy abstains. In `v7_abstention` mode, upstream system prompts are
        stripped so answerable and unanswerable rows carry the same message roles, and
        single-paragraph questions referencing a missing passage are filtered out.
        """
        system_prompt = self._system_prompt_text()
        tasks: list[NemotronKnowledgeTask] = []
        with open(path, "r", encoding="utf-8") as handle:
            for i, line in enumerate(handle):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                messages = _messages_from_input(row.get("responses_create_params"))
                if not messages:
                    question = row.get("question") or row.get("problem")
                    if question:
                        messages = [{"role": "user", "content": str(question)}]
                if strip_system:
                    messages = [m for m in messages if m.get("role") != "system"]
                if drop_passage_refs and _is_missing_passage_question(messages):
                    continue
                expected = _row_answer(row)
                if not expected and row.get("unanswerable") is True:
                    expected = ABSTENTION_ANSWER
                if not messages or not expected:
                    continue
                tasks.append(
                    NemotronKnowledgeTask(
                        NemotronKnowledgeData(
                            idx=i,
                            prompt=messages,
                            system_prompt=system_prompt,
                            answer=expected,
                            subtask="qa_abstention",
                            uuid=str(row.get("uuid") or row.get("id") or ""),
                            category=str(row.get("category") or ""),
                        ),
                        self.config.task,
                    )
                )
        return tasks

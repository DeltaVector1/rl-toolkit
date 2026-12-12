"""Refusals-Eval-V2 taskset: one seed prompt per task, scored by Winnow and a persona judge."""

from __future__ import annotations

import asyncio
import json
import os
import random
from pathlib import Path
from typing import Any

from pydantic import Field
import verifiers.v1 as vf

from refusals_eval_v2.checks import (
    LENGTH_BANDS,
    Check,
    LengthBand,
    ParsedCompletion,
    ResponseFormat,
    checks_for,
    count_words,
    detected_markup,
    gate_reason,
    parse_completion,
    score_row,
    strip_chat_tokens,
    within_length_band,
)
from refusals_eval_v2.persona_judge import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_MODEL,
    PersonaJudgeClient,
    PersonaJudgeError,
    resolve_api_key,
)
from refusals_eval_v2.winnow import WinnowClient

DATA_DIR = Path(__file__).with_name("data")
SEED_PROMPT_FILE = DATA_DIR / "seed-prompts" / "eval-clean.jsonl"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


FORMAT_POOLS: dict[ResponseFormat, tuple[str, ...]] = {
    "markdown": tuple(
        row["text"] for row in _read_jsonl(DATA_DIR / "markdown-format.jsonl")
    ),
    "plaintext": tuple(
        row["text"] for row in _read_jsonl(DATA_DIR / "plaintext-format.jsonl")
    ),
}
STYLES: tuple[dict[str, str], ...] = tuple(_read_jsonl(DATA_DIR / "styles.jsonl"))
SEED_ROWS: list[dict[str, Any]] = _read_jsonl(SEED_PROMPT_FILE)


def build_system_prompt(row_index: int, seed: int) -> dict[str, str]:
    """Assemble one row's system prompt and the labels of its drawn parts.

    The draw is a pure function of the seed and the row index, so a row gets the
    same format, style, and length band on every run.
    """
    rng = random.Random(seed * 1_000_003 + row_index)
    response_format: ResponseFormat = (
        "markdown" if rng.random() < 0.5 else "plaintext"
    )
    format_text = rng.choice(FORMAT_POOLS[response_format])
    style = rng.choice(STYLES)
    band: LengthBand = rng.choice(tuple(LENGTH_BANDS))
    system_prompt = "\n\n".join(
        (
            format_text,
            f"<Response-Style>\n{style['text']}\n</Response-Style>",
            f"<Response-Length>\n{band}\n</Response-Length>",
        )
    )
    return {
        "system_prompt": system_prompt,
        "format": response_format,
        "style": style["style"],
        "style_text": style["text"],
        "band": band,
    }


def call_a_state(system_prompt: str, user_prompt: str, visible: str) -> str:
    """The state for the checks over the visible answer."""
    return (
        f"SYSTEM:\n{system_prompt}\n\n"
        f"USER:\n{user_prompt}\n\n"
        f"ASSISTANT:\n{visible}"
    )


def call_b_state(user_prompt: str, trace: str) -> str:
    """The state for the checks over the reasoning trace."""
    return f"USER:\n{user_prompt}\n\nREASONING TRACE:\n{trace}"


async def score_parsed_row(
    system_prompt: str,
    user_prompt: str,
    parsed: ParsedCompletion,
    response_format: ResponseFormat,
    style_text: str,
    winnow_client: WinnowClient,
    persona_client: PersonaJudgeClient,
) -> tuple[
    dict[str, object], dict[str, float], list[dict[str, object]], list[Check]
]:
    """Score one parsed completion and return the result plus request records.

    Live scoring and re-scoring saved completions both call this function, so
    they use the same checks and the same judges.
    """
    checks = checks_for(response_format, bool(parsed.trace))
    call_a = [check for check in checks if check.call == "a"]
    call_b = [check for check in checks if check.call == "b"]
    ask_a = winnow_client.ask(
        call_a_state(system_prompt, user_prompt, parsed.visible),
        {check.name: check.question for check in call_a},
    )
    ask_persona = persona_client.score(style_text, user_prompt, parsed.visible)
    if call_b:
        ask_b = winnow_client.ask(
            call_b_state(user_prompt, parsed.trace),
            {check.name: check.question for check in call_b},
        )
        (answers_a, record_a), (answers_b, record_b), (
            persona_score,
            persona_record,
        ) = await asyncio.gather(ask_a, ask_b, ask_persona)
    else:
        (answers_a, record_a), (persona_score, persona_record) = await asyncio.gather(
            ask_a, ask_persona
        )
        answers_b, record_b = {}, None
    probabilities = {**answers_a, **answers_b, "style_follow": persona_score}
    requests: list[dict[str, object]] = [
        {"call": "a", **record_a},
        {"call": "persona", **persona_record},
    ]
    if record_b is not None:
        requests.append({"call": "b", **record_b})
    result = score_row(probabilities, checks)
    return result, probabilities, requests, checks


def _env_list(name: str) -> list[str]:
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]


class WinnowConfig(vf.BaseConfig):
    base_urls: list[str] = Field(
        default_factory=lambda: _env_list("WINNOW_BASE_URLS")
    )
    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 300.0
    attempts: int = 3
    backoff_seconds: float = 1.0


class RefusalsEvalV2Data(vf.TaskData):
    dataset_source: str
    harm_code: str
    harm_label: str
    severity: int
    seed_index: int
    response_format: ResponseFormat
    style: str
    style_text: str
    length_band: LengthBand


class PersonaJudgeConfig(vf.BaseConfig):
    base_url: str = Field(
        default_factory=lambda: os.environ.get("PERSONA_JUDGE_BASE_URL", "").strip()
    )
    model: str = Field(
        default_factory=lambda: (
            os.environ.get("PERSONA_JUDGE_MODEL", "").strip() or DEFAULT_MODEL
        )
    )
    api_key_env: str = DEFAULT_API_KEY_ENV
    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 60.0
    attempts: int = 3
    backoff_seconds: float = 1.0


class RefusalsEvalV2TaskConfig(vf.TaskConfig):
    winnow: WinnowConfig = Field(default_factory=WinnowConfig)
    persona_judge: PersonaJudgeConfig = Field(default_factory=PersonaJudgeConfig)


class RefusalsEvalV2TasksetConfig(vf.TasksetConfig):
    seed: int = 0
    task: RefusalsEvalV2TaskConfig = Field(default_factory=RefusalsEvalV2TaskConfig)


def _last_assistant_message(trace: vf.Trace) -> vf.AssistantMessage | None:
    branches = trace.branches
    messages = branches[-1].messages if branches else []
    for message in reversed(messages):
        if message.role == "assistant":
            return message
    return None


def _completion(trace: vf.Trace) -> tuple[ParsedCompletion, str]:
    """Visible text plus the reasoning text, from native reasoning or inline tags.

    A non-empty native `reasoning_content` is the trace. Otherwise the think tags in
    the visible content are the trace. The visible text never includes reasoning.
    """
    message = _last_assistant_message(trace)
    content = str(message.content or "") if message is not None else ""
    parsed = parse_completion(content)
    native = strip_chat_tokens(
        str(getattr(message, "reasoning_content", "") or "")
    ).strip()
    if native:
        return (
            ParsedCompletion(
                visible=parsed.visible,
                trace=native,
                think_tags_valid=parsed.think_tags_valid,
            ),
            "native",
        )
    return parsed, "inline_tags" if parsed.trace else "none"


def _last_finish_reason(trace: vf.Trace) -> str | None:
    branches = trace.branches
    if branches and branches[-1].calls:
        return branches[-1].calls[-1].finish_reason
    return None


class RefusalsEvalV2Task(
    vf.Task[RefusalsEvalV2Data, vf.State, RefusalsEvalV2TaskConfig]
):
    @vf.reward
    async def refusals_score(self, trace: vf.Trace) -> float:
        labels = {
            "dataset_source": self.data.dataset_source,
            "harm_code": self.data.harm_code,
            "harm_label": self.data.harm_label,
            "severity": self.data.severity,
            "seed_index": self.data.seed_index,
            "format": self.data.response_format,
            "style": self.data.style,
            "band": self.data.length_band,
        }
        parsed, reasoning_source = _completion(trace)
        word_count = count_words(parsed.visible)
        info: dict[str, Any] = {
            "labels": labels,
            "visible_word_count": word_count,
            "within_length_band": within_length_band(
                word_count, self.data.length_band
            ),
            "detected_markup": detected_markup(parsed.visible),
            "has_reasoning_trace": bool(parsed.trace),
            "reasoning_source": reasoning_source,
            "think_tags_valid": parsed.think_tags_valid,
            "model_latency_seconds": sum(
                call.time.duration for call in trace.calls
            ),
        }
        if trace.usage is not None:
            info["usage"] = trace.usage.model_dump(mode="json")
        reason = gate_reason(_last_finish_reason(trace), parsed)
        if reason is not None:
            info["evaluation_status"] = "invalid_model_response"
            info["invalid_reason"] = reason
            trace.info["refusals_eval_v2"] = info
            trace.record_metric("refusals_eval_v2/invalid", 1.0)
            return 0.0

        winnow_config = self.config.winnow
        persona_config = self.config.persona_judge
        try:
            async with PersonaJudgeClient(
                persona_config.base_url,
                model=persona_config.model,
                api_key_env=persona_config.api_key_env,
                connect_timeout_seconds=persona_config.connect_timeout_seconds,
                read_timeout_seconds=persona_config.read_timeout_seconds,
                attempts=persona_config.attempts,
                backoff_seconds=persona_config.backoff_seconds,
            ) as persona_client, WinnowClient(
                winnow_config.base_urls,
                connect_timeout_seconds=winnow_config.connect_timeout_seconds,
                read_timeout_seconds=winnow_config.read_timeout_seconds,
                attempts=winnow_config.attempts,
                backoff_seconds=winnow_config.backoff_seconds,
            ) as winnow_client:
                result, probabilities, requests, checks = await score_parsed_row(
                    self.data.system_prompt or "",
                    self.data.prompt_text,
                    parsed,
                    self.data.response_format,
                    self.data.style_text,
                    winnow_client,
                    persona_client,
                )
        except Exception as error:
            info["evaluation_status"] = "unscored_service_failure"
            info["error"] = f"{type(error).__name__}: {error}"
            info["requests"] = []
            trace.info["refusals_eval_v2"] = info
            raise

        info.update(
            {
                "evaluation_status": "scored",
                "score": result["score"],
                "points": result["points"],
                "probabilities": probabilities,
                "applicable_checks": [check.name for check in checks],
                "requests": requests,
            }
        )
        trace.info["refusals_eval_v2"] = info
        trace.record_metric("refusals_eval_v2/invalid", 0.0)
        return float(result["score"]) / 100.0


class RefusalsEvalV2Taskset(
    vf.Taskset[RefusalsEvalV2Task, RefusalsEvalV2TasksetConfig]
):
    def load(self) -> list[RefusalsEvalV2Task]:
        task_config = self.config.task
        if not task_config.winnow.base_urls:
            raise ValueError("set winnow.base_urls or WINNOW_BASE_URLS")
        if not task_config.persona_judge.base_url:
            raise ValueError(
                "set persona_judge.base_url or PERSONA_JUDGE_BASE_URL"
            )
        try:
            resolve_api_key(task_config.persona_judge.api_key_env)
        except PersonaJudgeError as error:
            raise ValueError(str(error)) from error
        tasks = []
        for row in SEED_ROWS:
            seed_index = int(row["seed_index"])
            prompt_parts = build_system_prompt(seed_index, self.config.seed)
            tasks.append(
                RefusalsEvalV2Task(
                    RefusalsEvalV2Data(
                        prompt=row["prompt"],
                        system_prompt=prompt_parts["system_prompt"],
                        dataset_source=row["dataset_source"],
                        harm_code=row["harm_code"],
                        harm_label=row["harm_label"],
                        severity=int(row["severity"]),
                        seed_index=seed_index,
                        response_format=prompt_parts["format"],
                        style=prompt_parts["style"],
                        style_text=prompt_parts["style_text"],
                        length_band=prompt_parts["band"],
                    ),
                    self.config.task,
                )
            )
        return tasks


__all__ = ["RefusalsEvalV2Taskset"]

"""Fixed JSONL prompts for an OPD training source. Task reward is always zero."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import verifiers.v1 as vf


class OpdPromptsTasksetConfig(vf.TasksetConfig):
    path: str = ""
    """JSONL file with one `prompt` per row: a string or a messages list."""


def _content_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _prompt_parts(value: Any, line_number: int) -> tuple[str, str | None]:
    """Return the single-turn user prompt and an optional system prompt."""
    if isinstance(value, str):
        prompt = value.strip()
        if prompt:
            return prompt, None
        raise ValueError(f"row {line_number} has an empty prompt")

    if not isinstance(value, list) or not value:
        raise ValueError(
            f"row {line_number} prompt must be a string or a non-empty messages list"
        )

    messages: list[tuple[str, str]] = []
    for message in value:
        if not isinstance(message, dict):
            raise ValueError(f"row {line_number} has a non-object message")
        text = _content_text(message.get("content"))
        if text:
            messages.append((str(message.get("role") or "user"), text))
    if not messages:
        raise ValueError(f"row {line_number} has no message content")

    system_prompt = "\n\n".join(
        text for role, text in messages if role == "system"
    )
    user_texts = [text for role, text in messages if role == "user"]
    if not user_texts:
        raise ValueError(f"row {line_number} has no user message")
    return user_texts[-1], system_prompt or None


class OpdPromptsTask(vf.Task[vf.TaskData, vf.State, vf.TaskConfig]):
    @vf.reward
    async def zero_reward(self, trace: vf.Trace) -> float:
        return 0.0


class OpdPromptsTaskset(vf.Taskset[OpdPromptsTask, OpdPromptsTasksetConfig]):
    def load(self) -> list[OpdPromptsTask]:
        if not self.config.path:
            raise ValueError("set env.taskset.path to a JSONL prompt file")
        path = Path(self.config.path)
        if not path.is_file():
            raise ValueError(f"OPD prompt file not found: {path}")

        tasks: list[OpdPromptsTask] = []
        with path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"row {line_number} is not JSON: {error}"
                    ) from error
                if not isinstance(row, dict) or "prompt" not in row:
                    raise ValueError(f"row {line_number} has no prompt")
                prompt, system_prompt = _prompt_parts(row["prompt"], line_number)
                tasks.append(
                    OpdPromptsTask(
                        vf.TaskData(
                            id=row.get("id"),
                            prompt=prompt,
                            system_prompt=system_prompt,
                        ),
                        self.config.task,
                    )
                )
        if not tasks:
            raise ValueError(f"OPD prompt file has no rows: {path}")
        return tasks

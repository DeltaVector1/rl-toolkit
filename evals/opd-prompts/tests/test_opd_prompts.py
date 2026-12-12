"""Focused tests for the OPD prompt taskset."""

from __future__ import annotations

import asyncio
import json

import pytest
import verifiers.v1 as vf
from verifiers.v1.graph import MessageNode
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.types import UserMessage
from verifiers.v1.utils.loaders import default_harness_id, taskset_class

from opd_prompts_v1.taskset import (
    OpdPromptsTask,
    OpdPromptsTaskset,
    OpdPromptsTasksetConfig,
)


def write_rows(tmp_path, rows) -> str:
    path = tmp_path / "prompts.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return str(path)


def test_id_and_default_harness():
    assert taskset_class("opd-prompts-v1") is OpdPromptsTaskset
    assert default_harness_id("opd-prompts-v1") == "opd-prompts-v1"


def test_env_config_accepts_the_path_field():
    config = vf.SingleAgentEnvConfig.model_validate(
        {"taskset": {"id": "opd-prompts-v1", "path": "/tmp/prompts.jsonl"}}
    )
    assert config.taskset.path == "/tmp/prompts.jsonl"


def test_loads_string_and_message_prompts(tmp_path):
    path = write_rows(
        tmp_path,
        [
            {"id": "a", "prompt": "Say hi."},
            {
                "id": "b",
                "prompt": [
                    {"role": "system", "content": "Be brief."},
                    {"role": "user", "content": "Old question."},
                    {"role": "assistant", "content": "Old answer."},
                    {"role": "user", "content": "New question."},
                ],
            },
        ],
    )
    tasks = list(
        OpdPromptsTaskset(
            OpdPromptsTasksetConfig(id="opd-prompts-v1", path=path)
        )
    )
    assert len(tasks) == 2
    assert tasks[0].data.prompt == "Say hi."
    assert tasks[0].data.system_prompt is None
    assert tasks[1].data.prompt == "New question."
    assert tasks[1].data.system_prompt == "Be brief."
    assert tasks[1].data.id == "b"


def test_messages_without_a_user_turn_are_rejected(tmp_path):
    path = write_rows(
        tmp_path,
        [{"id": "a", "prompt": [{"role": "assistant", "content": "Hi."}]}],
    )
    with pytest.raises(ValueError, match="no user message"):
        list(
            OpdPromptsTaskset(
                OpdPromptsTasksetConfig(id="opd-prompts-v1", path=path)
            )
        )


def test_zero_reward_and_missing_file():
    data = vf.TaskData(prompt="Say hi.")
    trace = Trace(
        task=TraceTask(type="OpdPromptsTask", data=data),
        agent=AgentInfo(config=vf.AgentConfig()),
        nodes=[MessageNode(message=UserMessage(role="user", content="Say hi."))],
    )
    assert asyncio.run(OpdPromptsTask(data).zero_reward(trace)) == 0.0

    with pytest.raises(ValueError, match="prompt file not found"):
        list(
            OpdPromptsTaskset(
                OpdPromptsTasksetConfig(
                    id="opd-prompts-v1", path="/tmp/missing-opd-file.jsonl"
                )
            )
        )

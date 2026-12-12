"""Judge transport test with a mocked HTTP response.

The mock replaces the DeepSeek endpoint. The real OpenAI SDK request serialization, response
parsing, and `CalibrationJudge.parse` path still run; only the network is replaced.
"""

import asyncio
import json

import httpx
import pytest
from openai import AsyncOpenAI

import verifiers.v1 as vf
import verifiers.v1.judge as judge_module

from nemotron_knowledge_v1.judge import CalibrationJudge, CalibrationJudgeConfig


@pytest.fixture
def judge_endpoint(monkeypatch):
    captured: list[dict] = []
    reply = "LABEL: NOT_ATTEMPTED"

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "mock",
                "object": "chat.completion",
                "created": 0,
                "model": "mock",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": reply},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        )

    def build(config):
        return AsyncOpenAI(
            api_key="test-key",
            base_url="http://judge.test/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )

    monkeypatch.setattr(judge_module, "build_async_openai", build)
    return captured


def test_calibration_judge_sends_prompt_and_parses_label(judge_endpoint):
    judge = CalibrationJudge(CalibrationJudgeConfig())
    result = asyncio.run(
        judge.evaluate(
            question="What was the exact internal churn rate?",
            expected="[IDK]",
            candidate="The exact rate was 4.2 percent.",
        )
    )
    assert isinstance(result, vf.JudgeResponse)
    assert result.parsed == "NOT_ATTEMPTED"
    assert len(judge_endpoint) == 1
    body = judge_endpoint[0]
    assert body["model"] == "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    assert body["max_tokens"] == 128
    assert body["chat_template_kwargs"] == {"thinking": False}
    prompt = body["messages"][0]["content"]
    assert "<question>" in prompt
    assert "The exact rate was 4.2 percent." in prompt
    assert "LABEL: NOT_ATTEMPTED" in prompt

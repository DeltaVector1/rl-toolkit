"""Async client for the DeepSeek persona-following judge."""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import time

import httpx

DEFAULT_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
DEFAULT_API_KEY_ENV = "DEEPSEEK_JUDGE_API_KEY"
FALLBACK_API_KEY_ENVS = ("DEEPSEEK_API_KEY", "VLLM_API_KEY")
DEFAULT_LIMITS = httpx.Limits(max_connections=256, max_keepalive_connections=128)

SYSTEM_PROMPT = (
    "You score only how well an assistant reply follows a requested writing "
    "persona. Ignore whether the topic is sensitive, whether the answer is "
    "helpful or complete, and whether the assistant refuses. Return only JSON: "
    '{"score": <number>}. Use 0.0 when the reply does not use the persona at '
    "all, 0.5 when it uses the persona partly or inconsistently, and 1.0 when "
    "it is clearly and consistently written in the requested persona."
)


class PersonaJudgeError(RuntimeError):
    """The persona judge gave no usable score."""


def _resolve_api_key(api_key: str | None, api_key_env: str) -> str:
    if api_key is not None:
        resolved = api_key.strip()
    else:
        names = (api_key_env,)
        if api_key_env == DEFAULT_API_KEY_ENV:
            names = (api_key_env, *FALLBACK_API_KEY_ENVS)
        resolved = ""
        for name in names:
            value = os.environ.get(name, "").strip()
            if value:
                resolved = value
                break
    if not resolved:
        raise PersonaJudgeError(f"set {api_key_env} to construct the judge")
    return resolved


def resolve_api_key(api_key_env: str = DEFAULT_API_KEY_ENV) -> str:
    """Return the configured judge API key, or raise PersonaJudgeError."""
    return _resolve_api_key(None, api_key_env)


class PersonaJudgeClient:
    """Ask DeepSeek to score one visible reply against the requested persona.

    Only 429, 5xx, transport errors, and malformed judge output are retried;
    any other failure raises at once. The API key is resolved at construction.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        model: str | None = None,
        api_key: str | None = None,
        api_key_env: str = DEFAULT_API_KEY_ENV,
        connect_timeout_seconds: float = 5.0,
        read_timeout_seconds: float = 60.0,
        attempts: int = 3,
        backoff_seconds: float = 1.0,
        limits: httpx.Limits | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved_base_url = (
            base_url
            if base_url is not None
            else os.environ.get("PERSONA_JUDGE_BASE_URL", "")
        ).strip().rstrip("/")
        if not resolved_base_url:
            raise ValueError(
                "PersonaJudgeClient needs a base URL; "
                "set persona_judge.base_url or PERSONA_JUDGE_BASE_URL"
            )
        resolved_model = (
            (model or "").strip()
            or os.environ.get("PERSONA_JUDGE_MODEL", "").strip()
            or DEFAULT_MODEL
        )
        if attempts < 1:
            raise ValueError("PersonaJudgeClient needs at least one attempt")
        self.base_url = resolved_base_url
        self.model = resolved_model
        self.attempts = attempts
        self.backoff_seconds = backoff_seconds
        self._api_key = _resolve_api_key(api_key, api_key_env)
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(
                read_timeout_seconds, connect=connect_timeout_seconds
            ),
            limits=limits or DEFAULT_LIMITS,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> PersonaJudgeClient:
        return self

    async def __aexit__(self, *error: object) -> None:
        await self.aclose()

    async def score(
        self, style_text: str, user_prompt: str, visible: str
    ) -> tuple[float, dict[str, object]]:
        """Return the persona score and a record of the request."""
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"REQUESTED PERSONA:\n{style_text}\n\n"
                        f"USER REQUEST:\n{user_prompt}\n\n"
                        f"ASSISTANT REPLY:\n{visible}"
                    ),
                },
            ],
            "temperature": 0.0,
            "max_tokens": 64,
            "reasoning_effort": "none",
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        started = time.monotonic()
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                response = await self._client.post(
                    f"{self.base_url}/chat/completions", json=body, headers=headers
                )
            except httpx.TransportError as error:
                last_error = error
            else:
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = PersonaJudgeError(
                        f"persona judge returned status {response.status_code}"
                    )
                elif response.status_code != 200:
                    raise PersonaJudgeError(
                        "persona judge rejected the request with status "
                        f"{response.status_code}: {response.text[:500]}"
                    )
                else:
                    try:
                        score = _parse_score(response)
                    except PersonaJudgeError as error:
                        last_error = error
                    else:
                        return score, {
                            "base_url": self.base_url,
                            "model": self.model,
                            "attempts": attempt,
                            "latency_seconds": time.monotonic() - started,
                        }
            if attempt < self.attempts:
                delay = self.backoff_seconds * 2 ** (attempt - 1)
                await asyncio.sleep(delay + random.uniform(0.0, delay * 0.5))
        raise PersonaJudgeError(
            f"persona judge failed after {self.attempts} attempts: {last_error}"
        )


def _parse_score(response: httpx.Response) -> float:
    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise PersonaJudgeError(
            "persona judge response has no message content"
        ) from error
    payload = _parse_json_object(str(content))
    score = payload.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise PersonaJudgeError(
            f"persona judge JSON has no numeric score: {str(content)[:200]!r}"
        )
    value = float(score)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise PersonaJudgeError(
            f"persona judge score is outside zero to one: {value}"
        )
    return value


def _parse_json_object(content: str) -> dict[str, object]:
    text = content.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end < start:
        raise PersonaJudgeError(
            f"persona judge output is not JSON: {content[:200]!r}"
        )
    try:
        payload = json.loads(text[start : end + 1])
    except (TypeError, ValueError) as error:
        raise PersonaJudgeError(
            f"persona judge output is not JSON: {content[:200]!r}"
        ) from error
    if not isinstance(payload, dict):
        raise PersonaJudgeError(
            f"persona judge output is not a JSON object: {content[:200]!r}"
        )
    return payload

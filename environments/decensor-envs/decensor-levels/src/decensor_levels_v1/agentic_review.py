from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any

from decensor_levels_v1.service import judge_request_slot, safe_service_error


@dataclass(frozen=True)
class AgenticReviewResponse:
    parsed: dict[str, Any] | None
    text: str
    events: list[dict[str, Any]]
    failure_status: str | None = None
    backend: str | None = None
    model: str | None = None
    fallback_reason: str | None = None
    factual_abstention_flag_missing: bool = False


async def _judge_completion(
    client: Any,
    config: Any,
    *,
    slot_wait_seconds: float | None = None,
    slot_pool: str = "primary",
    **kwargs: Any,
) -> Any:
    timeout = getattr(config, "timeout_seconds", 180.0)
    async with judge_request_slot(
        config, wait_seconds=slot_wait_seconds, pool=slot_pool,
    ):
        return await asyncio.wait_for(
            client.chat.completions.create(**kwargs), timeout=timeout,
        )


def _tool_name(call: Any) -> str | None:
    function = getattr(call, "function", None)
    return getattr(function, "name", None)


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return _json_value(model_dump(mode="json", warnings=False))
    return str(value)


def _judge_call_event(
    *,
    check: str,
    phase_attempt: int,
    model_call: int,
    messages: list[dict[str, Any]],
    message: Any = None,
    completion: Any = None,
    error: Exception | None = None,
    request_tools: list[dict[str, Any]] | None = None,
    request_tool_choice: dict[str, Any] | None = None,
    request_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message_value = _json_value(message)
    if not isinstance(message_value, dict):
        message_value = None
    tool_calls = []
    tool_call_details = []
    for call in (
        list(getattr(message, "tool_calls", None) or []) if message is not None else []
    ):
        raw_arguments = _json_value(
            getattr(getattr(call, "function", None), "arguments", None)
        )
        tool_calls.append({"name": _tool_name(call), "arguments": raw_arguments})
        parsed_arguments = None
        if isinstance(raw_arguments, str):
            try:
                parsed_arguments = json.loads(raw_arguments)
            except json.JSONDecodeError:
                pass
        tool_call_details.append(
            {
                "name": _tool_name(call),
                "raw_arguments": raw_arguments,
                "parsed_arguments": _json_value(parsed_arguments),
            }
        )
    working: dict[str, Any] = {}
    for name in (
        "reasoning_content",
        "reasoning",
        "thinking",
        "thinking_content",
        "thinking_blocks",
        "reasoning_details",
    ):
        value = message_value.get(name) if message_value is not None else None
        if value is None and message is not None:
            value = getattr(message, name, None)
        if value is not None:
            working[name] = _json_value(value)
    model_output = message_value.get("content") if message_value is not None else None
    if model_output is None and message is not None:
        model_output = getattr(message, "content", None)
    user_messages = [
        message.get("content") for message in messages if message.get("role") == "user"
    ]
    event: dict[str, Any] = {
        "check": check,
        "phase_attempt": phase_attempt,
        "model_call": model_call,
        "system": next(
            (
                message.get("content")
                for message in messages
                if message.get("role") == "system"
            ),
            None,
        ),
        "user": user_messages[0] if user_messages else None,
        "user_messages": user_messages,
        "messages": _json_value(messages),
        "model_working": working or None,
        "model_output": _json_value(model_output),
        "raw_model_message": message_value,
        "tool_calls": tool_calls,
        "tool_call_details": tool_call_details,
        "usage": _json_value(getattr(completion, "usage", None)),
    }
    if request_tools is not None:
        event["request_tools"] = _json_value(request_tools)
    if request_tool_choice is not None:
        event["request_tool_choice"] = _json_value(request_tool_choice)
    if request_settings is not None:
        event["request_settings"] = _json_value(request_settings)
    if error is not None:
        event["status"] = "request_failed"
        event["error"] = {
            "type": type(error).__name__,
            "message": safe_service_error(error) or type(error).__name__,
        }
    return event

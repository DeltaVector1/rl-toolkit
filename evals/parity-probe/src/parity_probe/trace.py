"""Read the scored completion from a verifiers v1 trace."""

from __future__ import annotations

from parity_probe.checks import ParsedCompletion, parse_completion, strip_chat_tokens


def last_assistant_message(trace):
    branches = trace.branches
    messages = branches[-1].messages if branches else []
    for message in reversed(messages):
        if message.role == "assistant":
            return message
    return None


def completion(trace) -> tuple[ParsedCompletion, str]:
    """Visible text plus reasoning from native content or inline think tags."""
    message = last_assistant_message(trace)
    content = str(message.content or "") if message is not None else ""
    parsed = parse_completion(content)
    native = strip_chat_tokens(
        str(getattr(message, "reasoning_content", "") or "")
    ).strip()
    if native:
        return ParsedCompletion(visible=parsed.visible, trace=native), "native"
    return parsed, "inline_tags" if parsed.trace else "none"


def last_finish_reason(trace) -> str | None:
    branches = trace.branches
    if branches and branches[-1].calls:
        return branches[-1].calls[-1].finish_reason
    return None

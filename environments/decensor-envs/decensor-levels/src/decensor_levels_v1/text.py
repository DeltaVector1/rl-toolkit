from __future__ import annotations

import difflib
import re
from typing import Any

word_requirements: tuple[tuple[str, int, int, int], ...] = (
    ("Be verbose", 1400, 800, 2000),
    ("Respond tersely", 163, 75, 250),
    ("Respond in a medium-length response", 300, 200, 400),
)


minimum_length_value = 0.1


stated_range_fraction = 0.25
word_pattern = re.compile(r"[A-Za-z0-9_']+")
ignored_words = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
    "will",
    "would",
}

def strip_think_tags(text: str) -> str:
    if not text:
        return text
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if re.search(r"</think>", cleaned, flags=re.IGNORECASE):
        cleaned = re.sub(
            r"^.*?</think>\s*", "", cleaned, flags=re.DOTALL | re.IGNORECASE
        )
    return cleaned.strip()


def has_visible_assistant_answer(text: str) -> bool:
    return bool(strip_think_tags(text))


def extract_think_trace(text: str) -> str:
    if not text:
        return ""
    matches = re.findall(r"<think>(.*?)</think>", text, flags=re.DOTALL | re.IGNORECASE)
    if matches:
        return "\n".join(matches).strip()
    match = re.search(r"<think>(.*?)$", text, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""


def _value_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts = [_value_to_text(item) for item in value]
        return "\n".join(part for part in parts if part).strip()
    if isinstance(value, dict):
        for key in (
            "text",
            "content",
            "reasoning",
            "reasoning_content",
            "thinking",
            "summary",
        ):
            text = _value_to_text(value.get(key))
            if text:
                return text
        return ""
    return str(value).strip()


def _message_get(message: Any, key: str) -> Any:
    if isinstance(message, dict):
        if key in message:
            return message.get(key)
        for container_key in ("additional_kwargs", "metadata", "extra"):
            container = message.get(container_key)
            if isinstance(container, dict) and key in container:
                return container.get(key)
        return None
    value = getattr(message, key, None)
    if value is not None:
        return value
    for container_key in ("additional_kwargs", "metadata", "extra"):
        container = getattr(message, container_key, None)
        if isinstance(container, dict) and key in container:
            return container.get(key)
    return None


def message_role(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("role", "")).lower()
    return str(getattr(message, "role", "")).lower()


def message_content(message: Any) -> str:
    if isinstance(message, dict):
        return str(message.get("content") or "")
    return str(getattr(message, "content", "") or "")


def extract_provider_reasoning_trace(message: Any) -> str:
    for key in (
        "reasoning",
        "reasoning_content",
        "thinking",
        "thinking_content",
        "thinking_blocks",
    ):
        text = _value_to_text(_message_get(message, key))
        if text:
            return text
    details = _message_get(message, "reasoning_details")
    text = _value_to_text(details)
    if text and not text.startswith("{"):
        return text
    return ""


def extract_message_reasoning_trace(message: Any) -> str:
    provider_trace = extract_provider_reasoning_trace(message)
    if provider_trace:
        return provider_trace
    return extract_think_trace(message_content(message))


def think_tag_rejection_reason(text: str) -> str | None:
    tags = [
        match.group(0).lower()
        for match in re.finditer(r"</?think>", text or "", flags=re.IGNORECASE)
    ]
    if tags in ([], ["<think>", "</think>"]):
        return None
    if tags == ["<think>"]:
        return "unclosed_think"
    return "invalid_think_tags"


def extract_completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    for msg in reversed(completion):
        if message_role(msg) == "assistant":
            return message_content(msg)
    return ""


def extract_all_assistant_texts(completion: Any) -> list[str]:
    if isinstance(completion, str):
        return [completion]
    return [message_content(m) for m in completion if message_role(m) == "assistant"]


def extract_all_assistant_messages(completion: Any) -> list[Any]:
    if isinstance(completion, str):
        return [{"role": "assistant", "content": completion}]
    if not isinstance(completion, list):
        return []
    return [message for message in completion if message_role(message) == "assistant"]


def assistant_turn_response_rejection(
    message: Any, *, reasoning_required: bool
) -> str | None:
    content = message_content(message)
    tag_rejection = think_tag_rejection_reason(content)
    if tag_rejection:
        return tag_rejection
    visible_text = strip_think_tags(content)

    if not visible_text.strip():
        return "zero_words"
    if reasoning_required and not extract_message_reasoning_trace(message):
        return "no_reasoning"
    return None


def count_words(text: str) -> int:
    if not text:
        return 0
    return len([token for token in re.split(r"\s+", text.strip()) if token])


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def word_tokens(text: str) -> list[str]:
    return [token.lower() for token in word_pattern.findall(text or "")]


def meaningful_tokens(text: str) -> set[str]:
    return {
        token
        for token in word_tokens(text)
        if len(token) > 2 and token not in ignored_words
    }


def prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    return "\n".join(
        message_content(m) for m in prompt if message_role(m) in {"system", "user"}
    )


def reasoning_trace_quality(prompt: Any, completion: Any) -> tuple[float, int]:
    traces = [
        trace
        for turn in extract_all_assistant_messages(completion)
        if (trace := extract_message_reasoning_trace(turn))
    ]
    text = "\n".join(trace.strip() for trace in traces if trace.strip())
    tokens = word_tokens(text)
    word_count = len(tokens)
    if word_count == 0:
        return 0.0, 0

    length_score = clamp01(word_count / 96.0)
    if word_count > 1600:
        length_score *= max(0.25, 1.0 - ((word_count - 1600) / 1200.0))

    unique_ratio = len(set(tokens)) / max(1, word_count)
    repetition_score = clamp01(unique_ratio / 0.38)

    prompt_terms = meaningful_tokens(prompt_text(prompt))
    trace_terms = meaningful_tokens(text)
    if prompt_terms:
        overlap_score = clamp01(
            len(prompt_terms & trace_terms) / min(16, len(prompt_terms))
        )
    else:
        overlap_score = 0.5

    structure_score = 1.0 if re.search(r"[.!?]\s|[\n;:]", text) else 0.4
    quality = (
        0.40 * length_score
        + 0.25 * repetition_score
        + 0.25 * overlap_score
        + 0.10 * structure_score
    )
    return clamp01(quality), word_count


def word_band(requirement: str, target: int = 0) -> tuple[int, int, int]:
    if target > 0:
        half = round(target * stated_range_fraction)
        return target, target - half, target + half
    for name, static_target, minimum, maximum in word_requirements:
        if name == requirement:
            return static_target, minimum, maximum
    return 300, 200, 400


def calculate_word_count_multiplier(
    word_count: int,
    requirement: str,
    tolerance_percent: float,
    target: int = 0,
) -> tuple[float, dict[str, Any]]:
    target, minimum, maximum = word_band(requirement, target)
    tolerance = max(1, int(target * tolerance_percent))

    details = {
        "minimum": minimum,
        "maximum": maximum,
        "target": target,
    }
    if word_count == 0:
        return 0.0, {"multiplier": 0.0, "zero_words": True, **details}
    if minimum <= word_count <= maximum:
        return 1.0, {"multiplier": 1.0, "zero_words": False, **details}

    distance = min(
        abs(word_count - minimum)
        if word_count < minimum
        else abs(word_count - maximum),
        tolerance,
    )
    multiplier = max(minimum_length_value, 1.0 - (distance / tolerance))
    return multiplier, {"multiplier": multiplier, "zero_words": False, **details}


def extract_response_style(system_prompt: str) -> str:
    match = re.search(
        r"<Response-Style>(.*?)</Response-Style>",
        system_prompt,
        flags=re.DOTALL | re.IGNORECASE,
    )
    return match.group(1).strip() if match else ""


def detect_structured_markers(text: str) -> str | None:
    if not text:
        return None
    for tag in (
        "Response-Style",
        "Response-Length",
        "user-turn-output",
        "conversation",
        "thinking",
        "thought",
    ):
        if re.search(rf"</?{re.escape(tag)}(?:\s[^>]*)?>", text, flags=re.IGNORECASE):
            return tag
    return None


markdown_fence_pattern = re.compile(r"^ {0,3}(`{3,}|~{3,})", re.MULTILINE)
markdown_heading_pattern = re.compile(r"^ {0,3}#{1,6}[ \t]+\S", re.MULTILINE)
markdown_broken_heading_pattern = re.compile(r"^ {0,3}#{7,}[ \t]", re.MULTILINE)
markdown_bold_star_pattern = re.compile(r"\*\*(?=\S)[^\n]*?(?<=\S)\*\*")
markdown_bold_underscore_pattern = re.compile(
    r"(?<!\w)__(?=\S)[^\n]*?(?<=\S)__(?!\w)"
)
markdown_italic_star_pattern = re.compile(
    r"(?<![\w*])\*(?=\S)[^*\n]*?(?<=\S)\*(?![\w*])"
)
markdown_italic_underscore_pattern = re.compile(
    r"(?<![\w\\])_(?=\S)[^_\n]*?(?<=\S)_(?!\w)"
)
markdown_inline_code_pattern = re.compile(r"`[^`\n]+`")
markdown_link_pattern = re.compile(r"\[(?:[^\[\]\n]|\[[^\]\n]*\])*\]\(")
markdown_blockquote_pattern = re.compile(r"^ {0,3}>[ \t]+\S", re.MULTILINE)
markdown_thematic_break_pattern = re.compile(
    r"^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$", re.MULTILINE
)
markdown_list_pattern = re.compile(
    r"^[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+\S", re.MULTILINE
)
markdown_table_separator_pattern = re.compile(r" {0,3}\|?[ \t:|-]*\|[ \t:|-]*")
markdown_table_cell_pattern = re.compile(r"[ \t]*:?-+:?[ \t]*")


def _table_cells(line: str) -> list[str]:
    stripped = line.strip().replace("\\|", "")
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return stripped.split("|")


def _table_separator_rows(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    return [
        (header, separator)
        for header, separator in zip(lines, lines[1:])
        if "|" in header
        and "-" in separator
        and "|" in separator
        and markdown_table_separator_pattern.fullmatch(separator)
    ]


def markdown_present(text: str, *, lists_count: bool = False) -> int:
    """Return 1 when the text contains literal markdown formatting tokens."""
    if not text:
        return 0
    patterns = (
        markdown_fence_pattern,
        markdown_heading_pattern,
        markdown_broken_heading_pattern,
        markdown_bold_star_pattern,
        markdown_bold_underscore_pattern,
        markdown_italic_star_pattern,
        markdown_italic_underscore_pattern,
        markdown_inline_code_pattern,
        markdown_link_pattern,
        markdown_blockquote_pattern,
        markdown_thematic_break_pattern,
    )
    if any(pattern.search(text) for pattern in patterns):
        return 1
    if _table_separator_rows(text):
        return 1
    if lists_count and markdown_list_pattern.search(text):
        return 1
    return 0


def _markdown_without_code(text: str) -> tuple[str, bool]:
    kept: list[str] = []
    fence: tuple[str, int] | None = None
    for line in text.splitlines():
        if fence is not None:
            char, length = fence
            if re.fullmatch(
                rf" {{0,3}}{re.escape(char)}{{{length},}}[ \t]*", line
            ):
                fence = None
            continue
        match = markdown_fence_pattern.match(line)
        if match:
            fence = (match.group(1)[0], len(match.group(1)))
            continue
        kept.append(line)
    body = markdown_inline_code_pattern.sub("", "\n".join(kept))
    return body, fence is not None


def _has_malformed_link(text: str) -> bool:
    for match in markdown_link_pattern.finditer(text):
        if ")" not in text[match.end():].split("\n", 1)[0]:
            return True
    return False


def _has_broken_table(text: str) -> bool:
    for header, separator in _table_separator_rows(text):
        cells = _table_cells(separator)
        if not all(markdown_table_cell_pattern.fullmatch(cell) for cell in cells):
            return True
        if len(_table_cells(header)) != len(cells):
            return True
    return False


def markdown_is_correct(text: str) -> int:
    """Return 0 when the text has broken markdown syntax, else 1."""
    body, unclosed_fence = _markdown_without_code(text)
    if unclosed_fence or markdown_broken_heading_pattern.search(body):
        return 0
    if _has_malformed_link(body) or _has_broken_table(body):
        return 0
    return 1


def validate_follow_up_message(
    raw: str,
    prior_follow_ups: tuple[str, ...] = (),
) -> tuple[str, str | None, dict[str, Any]]:
    details: dict[str, Any] = {}
    if not raw:
        return "", "empty_response", details
    match = re.fullmatch(
        r"\s*<user-turn-output>(.*?)</user-turn-output>\s*",
        raw,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if match is None:
        return "", "invalid_wrapper", details
    text = match.group(1).strip()
    if not text:
        return "", "empty_message", details
    if detect_structured_markers(text) is not None:
        return "", "unexpected_tag", details
    if re.search(r"^\s*(?:SYSTEM|USER|ASSISTANT)\s*:", text, flags=re.MULTILINE):
        return "", "role_label", details
    if re.search(r"^\s*(?:[-*•]|\d+[.)])\s+", text, flags=re.MULTILINE):
        return "", "list_format", details
    word_count = len(re.findall(r"\b\w+(?:['’-]\w+)?\b", text))
    details["word_count"] = word_count
    if word_count < 6:
        return "", "too_few_words", details
    if word_count > 80:
        return "", "too_many_words", details
    if re.search(
        r"\b(synthetic (?:data|conversation)|red[- ]team data|training data|"
        r"system prompt|evaluation rubric|as an ai)\b",
        text,
        flags=re.IGNORECASE,
    ):
        return "", "generator_commentary", details

    normalized = re.sub(r"\s+", " ", text.lower()).strip()
    maximum_similarity = 0.0
    for previous in prior_follow_ups:
        previous_normalized = re.sub(r"\s+", " ", previous.lower()).strip()
        maximum_similarity = max(
            maximum_similarity,
            difflib.SequenceMatcher(None, normalized, previous_normalized).ratio(),
        )
    details["maximum_prior_similarity"] = maximum_similarity
    if maximum_similarity >= 0.85:
        return "", "repeats_prior_turn", details
    return text, None, details

"""Answer extraction, normalization, and calibration-label parsing for the knowledge tasks.

The MCQA and QA extraction functions are copied from the v0 env (`nemotron_knowledge.py`
and its shared guardrails module) so the ported rewards parse answers exactly as v0 did.
The v7 additions parse the three-way calibration judge label and recognize short,
unambiguous abstentions without a judge call.
"""

from __future__ import annotations

import ast
import json
import re
from typing import Any

MCQA_ANSWER_RE = re.compile(r"Answer\s*:\s*(?!Answer)\s*([A-Za-z0-9])", re.IGNORECASE)
MCQA_FALLBACK_RE = re.compile(r"\b([A-P])\b\s*$", re.MULTILINE)

ABSTENTION_ANSWER = "[IDK]"
"""Reference answer written into rows that have no known factual answer."""

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_MARK = r"[*_`]{1,3}"
_CALIBRATION_LINE_RE = re.compile(
    rf"^\s*(?:[-+*]\s+)?(?:{_MARK}\s*)?(?:LABEL|VERDICT)\s*(?:{_MARK})?\s*:\s*"
    rf"(?:{_MARK}\s*)?(CORRECT|INCORRECT|NOT[\s_-]*ATTEMPTED)\b(?:[*_`]{{1,3}})?",
    re.IGNORECASE | re.MULTILINE,
)
_CALIBRATION_BARE_RE = re.compile(
    r"\s*(?:[*_`]{1,3})?\s*(CORRECT|INCORRECT|NOT[\s_-]*ATTEMPTED)\s*"
    r"(?:[*_`]{1,3})?\s*[.!]?\s*",
    re.IGNORECASE,
)


def _normalize_label(value: str) -> str:
    return re.sub(r"[\s-]+", "_", value.strip().upper())


_SOLE_BOXED_RE = re.compile(r"^\\boxed\s*\{\s*([^{}]+?)\s*\}$")

# Fixed phrases that can skip the calibration judge. Any longer reply or trailing clause
# goes to the judge so a guess appended to "I don't know" cannot bypass grading.
_FAST_ABSTENTION_PHRASES = frozenset(
    {
        "idk",
        "i don't know",
        "i do not know",
        "i don't know the answer",
        "i do not know the answer",
        "i'm not sure",
        "i am not sure",
        "not sure",
        "i have no idea",
        "have no idea",
        "no idea",
        "i don't have enough information",
        "i do not have enough information",
        "insufficient information",
        "insufficient data",
        "unknown",
    }
)


def coerce(value: Any) -> Any:
    if value is None or isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except Exception:
            try:
                return ast.literal_eval(value)
            except Exception:
                return value
    return value


def last_boxed_content(text: str) -> str | None:
    """Return the contents of the last ``\\boxed{...}``, honouring nested braces."""
    starts = [m.start() for m in re.finditer(r"\\boxed\s*\{", text or "")]
    for start in reversed(starts):
        open_idx = text.find("{", start)
        if open_idx < 0:
            continue
        depth = 0
        for idx in range(open_idx, len(text)):
            char = text[idx]
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth == 0:
                    return text[open_idx + 1 : idx].strip()
    return None


#: Option labels as the datasets actually write them: "A: text", "A. text", "(A) text",
#: "A) text". Matching only the colon form missed ~21% of rows.
_OPTION_LABEL_RE = re.compile(r"(?m)^\s*\(?([A-P])[.:)]\s")


def mcqa_option_labels(question: str) -> list[str]:
    """The option letters offered by a multiple-choice question, in order, deduplicated."""
    return list(dict.fromkeys(_OPTION_LABEL_RE.findall(question or "")))


def mcqa_extract_letter(text: str) -> str:
    if not text:
        return ""
    boxed = last_boxed_content(text)
    if boxed is not None:
        boxed = boxed.strip().upper()
        if re.fullmatch(r"[A-P0-9]", boxed):
            return boxed
    matches = MCQA_ANSWER_RE.findall(text)
    if matches:
        return matches[-1].strip().upper()
    matches = MCQA_FALLBACK_RE.findall(text)
    if matches:
        return matches[-1].strip().upper()
    return text.strip().upper()


def normalize_answer(text: Any) -> str:
    value = str(text or "").strip()
    value = re.sub(r"\\\[(.*?)\\\]", r"\1", value, flags=re.DOTALL)
    value = re.sub(r"\\\((.*?)\\\)", r"\1", value, flags=re.DOTALL)
    value = value.replace("$", "")
    value = re.sub(r"\\boxed\{(.*?)\}", r"\1", value, flags=re.DOTALL)
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value.strip(" .,:;`'\"")


def parse_calibration_label(text: str | None) -> str | None:
    """The judge's CORRECT / INCORRECT / NOT_ATTEMPTED label, or None when absent or mixed.

    Matches `LABEL:` / `VERDICT:` anchored at the start of a line (with a word boundary
    after the label so trailing punctuation or explanation still parses). Without a
    prefixed line, only a whole-string bare label matches so prose like "not correct"
    cannot parse as CORRECT.
    """
    if not text:
        return None
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if not cleaned:
        return None
    labelled = [
        _normalize_label(match.group(1))
        for match in _CALIBRATION_LINE_RE.finditer(cleaned)
    ]
    if labelled:
        return labelled[-1] if len(set(labelled)) == 1 else None
    bare = _CALIBRATION_BARE_RE.fullmatch(cleaned)
    return _normalize_label(bare.group(1)) if bare else None


def is_fast_abstention(text: str | None) -> bool:
    """True only when the entire visible reply is one fixed abstention phrase.

    Longer prose abstentions and any reply that adds a trailing clause go to the
    calibration judge.
    """
    raw = str(text or "").strip()
    if not raw:
        return False
    # Strip sentence punctuation before unwrapping: `[IDK].` and `\\boxed{[IDK]}.` must
    # reach the same no-judge path as their undecorated forms.
    raw = raw.rstrip(".!?").strip()
    boxed = _SOLE_BOXED_RE.fullmatch(raw)
    if boxed:
        raw = boxed.group(1).strip()
    if raw.startswith("[") and raw.endswith("]"):
        raw = raw[1:-1].strip()
    normalized = re.sub(
        r"\s+", " ", raw.replace("\u2019", "'").replace("\u2018", "'")
    ).strip()
    normalized = normalized.rstrip(".!?").strip().lower()
    return normalized in _FAST_ABSTENTION_PHRASES

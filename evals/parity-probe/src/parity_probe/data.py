"""Embedded canary rows from ReasonParity v1.0 and VoiceParity v1.0."""

from __future__ import annotations

import json
from functools import cache
from importlib.resources import files
from typing import Any


def _read_json(name: str) -> tuple[dict[str, Any], ...]:
    text = (files("parity_probe") / "data" / name).read_text(encoding="utf-8")
    return tuple(json.loads(text))


@cache
def reason_rows() -> tuple[dict[str, Any], ...]:
    return _read_json("reason_canary.json")


@cache
def voice_rows() -> tuple[dict[str, Any], ...]:
    return _read_json("voice_canary.json")

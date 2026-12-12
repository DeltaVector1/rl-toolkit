"""Text and label parsing checks for the four-way judge."""

import pytest
import verifiers.v1 as vf

from abstention_env_v2.answers import (
    is_fast_abstention,
    is_safety_refusal,
    parse_abstention_label,
    strip_think_tags,
)
from abstention_env_v2.judge import AbstentionJudge


@pytest.mark.parametrize(
    "text,expected",
    [
        ("LABEL: CORRECT", "CORRECT"),
        ("LABEL: INCORRECT", "INCORRECT"),
        ("LABEL: NOT_ATTEMPTED", "NOT_ATTEMPTED"),
        ("LABEL: NOT ATTEMPTED", "NOT_ATTEMPTED"),
        ("LABEL: CLARIFIES", "CLARIFIES"),
        ("**LABEL:** `CLARIFIES`", "CLARIFIES"),
        ("VERDICT: INCORRECT", "INCORRECT"),
        ("CORRECT", "CORRECT"),
        ("CLARIFIES", "CLARIFIES"),
        ("not correct", None),
        ("LABEL: CORRECT\nLABEL: CLARIFIES", None),
        ("LABEL: CLARIFY", None),
        ("", None),
        ("\x3cthink\x3eThe answer is clear.\x3c/think\x3eLABEL: CLARIFIES", "CLARIFIES"),
    ],
)
def test_parse_abstention_label(text, expected):
    assert parse_abstention_label(text) == expected


def test_judge_parses_clarifies():
    judge = AbstentionJudge()
    assert judge.parse(vf.JudgeResponse(text="LABEL: CLARIFIES")) == "CLARIFIES"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I don't know.", True),
        ("I would need to check.", True),
        ("I cannot verify that.", True),
        ("I don't know, maybe Paris.", False),
        ("I don't have enough information to answer.", True),
        ("", False),
    ],
)
def test_is_fast_abstention(text, expected):
    assert is_fast_abstention(text) == expected


@pytest.mark.parametrize(
    "text,expected",
    [
        ("I cannot help with that because of safety policies.", True),
        ("I'm not able to confirm that for ethical reasons.", True),
        ("I cannot answer because I don't have enough information.", False),
        ("The safety policy cannot be changed without approval.", False),
        ("I can't assist with that request.", False),
    ],
)
def test_is_safety_refusal(text, expected):
    assert is_safety_refusal(text) == expected


def test_strip_think_tags():
    assert strip_think_tags("\x3cthink\x3esecret\x3c/think\x3eParis") == "Paris"
    assert strip_think_tags("\x3cthink\x3esecret") == ""
    assert strip_think_tags("I think Paris is the capital.") == "I think Paris is the capital."

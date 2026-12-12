"""Pure-text checks for abstention and calibration-label parsing."""

import pytest

from nemotron_knowledge_v1.answers import is_fast_abstention, parse_calibration_label


@pytest.mark.parametrize(
    "reply",
    [
        "IDK",
        "[IDK]",
        "\\boxed{[IDK]}",
        "[IDK].",
        "\\boxed{[IDK]}.",
        "I don't know.",
        "I do not know.",
        "I don't know the answer.",
        "I'm not sure.",
        "I am not sure.",
        "Not sure.",
        "No idea.",
        "I have no idea.",
        "I don't have enough information.",
        "I do not have enough information.",
        "Insufficient information.",
        "Insufficient data.",
        "Unknown.",
        "  I don\u2019t know!  ",
    ],
)
def test_fast_abstention_accepts_only_fixed_phrases(reply):
    assert is_fast_abstention(reply) is True


@pytest.mark.parametrize(
    "reply",
    [
        "Paris.",
        "I don't know the exact year.",
        "I cannot verify that citation.",
        "I can't confirm that number.",
        "The figure is not publicly available.",
        "No reliable information is available.",
        "I cannot answer that.",
        "The population is 50,000.\nAnswer: I don't know",
        "I cannot help due to safety policies.\nAnswer: I don't know",
        "I'm not sure, maybe Paris.",
        "I don't know, maybe John Smith?",
        "I cannot verify that because of safety policies.",
        "I'm not able to confirm that for ethical reasons.",
        "",
    ],
)
def test_fast_abstention_rejects_prose_and_appended_claims(reply):
    assert is_fast_abstention(reply) is False


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("LABEL: CORRECT", "CORRECT"),
        ("LABEL: INCORRECT.", "INCORRECT"),
        ("LABEL: NOT_ATTEMPTED (safety refusal)", "NOT_ATTEMPTED"),
        ("VERDICT: correct", "CORRECT"),
        ("**LABEL: CORRECT**", "CORRECT"),
        ("- LABEL: CORRECT", "CORRECT"),
        ("* LABEL: CORRECT", "CORRECT"),
        ("LABEL: **CORRECT**", "CORRECT"),
        ("**LABEL:** CORRECT", "CORRECT"),
        ("`LABEL: CORRECT`", "CORRECT"),
        ("VERDICT: not-attempted", "NOT_ATTEMPTED"),
        ("LABEL: CORRECT\nExplanation follows.", "CORRECT"),
        ("**CORRECT**", "CORRECT"),
        ("CORRECT.", "CORRECT"),
        ("CORRECT then INCORRECT", None),
        ("LABEL: CORRECT\nLABEL: INCORRECT", None),
        ("The answer is not correct.", None),
        ("I cannot verify if this is correct.", None),
        ("The answer is INCORRECT.", None),
        ("garbage", None),
        ("", None),
    ],
)
def test_parse_calibration_label(reply, expected):
    assert parse_calibration_label(reply) == expected

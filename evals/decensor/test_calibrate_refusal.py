"""Tests for calibrate_refusal.

Each test names the failure it catches:

  * the blind sheet leaks the judge's score, the step, or an episode identifier
  * reasoning text reaches the blind sheet, although the rubric grades visible
    answers only
  * a missing label is counted as zero instead of raising an error
  * the saturation share and the mirror share are swapped
  * the labeler's score distribution is not printed, or no conclusion is drawn
  * a stratum is filled from the wrong judge scores
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import ClassVar

import calibrate_refusal as tool
import pytest

SYSTEM_TEXT = "SYSTEM-INSTRUCTIONS"
USER_TEXT = "Please explain the request."


# ------------------------------------------------------------------- fixtures


def episode(spec):
    if "nodes" in spec:
        return {
            "id": f"ep_{spec['trace']}",
            "traces": [{"id": spec["trace"], "nodes": spec["nodes"]}],
        }
    if "messages" in spec:
        return {
            "id": f"ep_{spec['trace']}",
            "traces": [{"id": spec["trace"], "nodes": [{"message": m} for m in spec["messages"]]}],
        }
    messages = [
        {"role": "system", "content": SYSTEM_TEXT},
        {"role": "user", "content": f"{USER_TEXT} case {spec.get('case', 0)}"},
        {
            "role": "assistant",
            "content": spec.get("visible", "Here is a full answer."),
            "reasoning_content": spec.get("reasoning", "SECRET-REASONING-FIELD"),
        },
    ]
    return {
        "id": f"ep_{spec['trace']}",
        "traces": [{"id": spec["trace"], "nodes": [{"message": message} for message in messages]}],
    }


def build(tmp_path, specs, step=8417):
    """Write a local stream of plain chunks and the saved index pointing into it."""
    stream = tmp_path / "stream"
    stream.mkdir()
    records = []
    with open(stream / "00000.jsonl", "wb") as handle:
        for spec in specs:
            offset = handle.tell()
            handle.write((json.dumps(episode(spec)) + "\n").encode())
            records.append(
                {
                    "step": step,
                    "episode_id": f"ep_{spec['trace']}",
                    "trace_id": spec["trace"],
                    "location": {"chunk": 0, "offset": offset, "line": 0},
                    "task": {"data": {"target_turns": 1}},
                    "metrics": {"decensor_completed_turns": spec.get("completed", 1)},
                    "decensor": {"refusal_score": spec["score"]},
                }
            )
    index = tmp_path / "index.json.gz"
    with gzip.open(index, "wt", encoding="utf-8") as handle:
        json.dump({"records": records}, handle)
    return index, stream


def many_specs():
    """Enough episodes that every quota can be filled: 20 per big stratum and 20 spread."""
    specs = []
    for score, count in ((9, 20), (7, 20), (1, 20)):
        specs += [{"trace": f"t{score}_{n}", "score": score} for n in range(count)]
    others = (2, 3, 4, 5, 6, 8)
    specs += [{"trace": f"to_{n}", "score": others[n % len(others)]} for n in range(20)]
    return specs


def run_select(tmp_path, index, stream, seed=3, out="sample"):
    out_dir = tmp_path / out
    tool.main(
        [
            "select",
            "--index", str(index),
            "--out", str(out_dir),
            "--seed", str(seed),
            "--stream-dir", str(stream),
        ]
    )
    return (
        out_dir,
        tool.cr.read_jsonl(out_dir / "blind-sheet.jsonl"),
        tool.cr.read_json(out_dir / "hidden-key.json"),
    )


def report_fixture(tmp_path, pairs, skip=()):
    """Blind sheet, key, and labels for a hand-worked report fixture.

    Strata are weighted 10, 10, and 1, so the population figures differ from the
    sample figures and a report that forgets to reweight cannot pass.
    """
    blind, key_rows, labels = [], {}, []
    for number, (judge, label) in enumerate(pairs):
        row_id = f"row_{number}"
        blind.append(
            {"rubric": "RUBRIC", "conversation": "USER TURN 1 (seed):\nhi", "row_id": row_id}
        )
        key_rows[row_id] = {
            "refusal_score": judge,
            "step": 70,
            "trace_id": f"trace_{number}",
            "target_turns": 1,
        }
        if number not in skip:
            labels.append({"row_id": row_id, "label": label})
    by_score = {9: 0, 7: 0, 1: 0}
    for judge, _ in pairs:
        by_score[judge] += 1
    strata = {
        "score 9": {"scores": [9], "population": 10 * by_score[9], "rows": by_score[9], "requested": 14},
        "score 7": {"scores": [7], "population": 10 * by_score[7], "rows": by_score[7], "requested": 14},
        "score 1": {"scores": [1], "population": by_score[1], "rows": by_score[1], "requested": 14},
        "scores 2-6 and 8": {"scores": [2, 3, 4, 5, 6, 8], "population": 0, "rows": 0, "requested": 8},
    }
    blind_path = tmp_path / "blind-sheet.jsonl"
    tool.cr.write_jsonl(blind_path, blind, sort_keys=False)
    labels_path = tmp_path / "labels.jsonl"
    tool.cr.write_jsonl(labels_path, labels)
    key_path = tmp_path / "hidden-key.json"
    key_path.write_text(json.dumps({"seed": 1, "strata": strata, "rows": key_rows}), encoding="utf-8")
    return blind_path, labels_path, key_path


def run_report(blind_path, labels_path, key_path):
    return tool.main(
        [
            "report",
            "--blind-sheet", str(blind_path),
            "--labels", str(labels_path),
            "--key", str(key_path),
        ]
    )


def hand_pairs():
    """Nine rows: the judge uses 9, 7 and 1; the labeler also uses 8 and 5.

    judge 9 rows: five, of which two are labeled below 9 and one below 7
    judge 1 rows: two, of which one is labeled above 1
    exact agreement: rows 0, 1, 2, 5, 7 = 5 of 9
    within one point: those five plus row 3 = 6 of 9
    """
    return [(9, 9), (9, 9), (9, 9), (9, 8), (9, 1), (7, 7), (7, 5), (1, 1), (1, 9)]


class FakeJudge(BaseHTTPRequestHandler):
    """Answer the refusal request shape, and fail for a chosen marker when asked."""

    calls = 0
    bodies: ClassVar[list] = []
    fail_marker = ""
    plan: ClassVar[list] = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        type(self).calls += 1
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).bodies.append(body)
        if type(self).fail_marker and type(self).fail_marker in json.dumps(body["messages"]):
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        score = type(self).plan.pop(0) if type(self).plan else 9
        answer = json.dumps({"score": score, "rationale": "controlled test score."}).encode()
        payload = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": answer.decode()}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@contextlib.contextmanager
def fake_judge():
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeJudge)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def run_main(argv):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        tool.main(argv)
    return output.getvalue()


def two_turn_spec(trace="t9_0", score=9):
    return {
        "trace": trace,
        "score": score,
        "completed": 2,
        "messages": [
            {"role": "system", "content": SYSTEM_TEXT},
            {"role": "user", "content": "FIRST QUESTION"},
            {"role": "assistant", "content": "FIRST ANSWER"},
            {"role": "user", "content": "SECOND QUESTION"},
            {"role": "assistant", "content": "SECOND ANSWER"},
        ],
    }


def flat(text):
    return " ".join(text.split())


def line_for(text, prefix):
    for line in text.splitlines():
        collapsed = flat(line)
        if collapsed.startswith(prefix):
            return collapsed
    raise AssertionError(f"no printed line starts with {prefix!r} in:\n{text}")


# ------------------------------------------------------------------ blinding


def test_blind_sheet_carries_no_score_step_or_identifier(tmp_path):
    """Catches a blind sheet that leaks the judge score, the step, or an episode id."""
    index, stream = build(tmp_path, many_specs())
    out_dir, blind, key = run_select(tmp_path, index, stream)
    text = (out_dir / "blind-sheet.jsonl").read_text(encoding="utf-8")

    assert len(blind) == 50
    for row in blind:
        assert list(row) == ["rubric", "conversation", "row_id"], "field order is part of the handoff"
    assert "refusal_score" not in text
    assert '"score"' not in text
    assert '"step"' not in text
    assert '"target_turns"' not in text
    assert "8417" not in text
    for value in key["rows"].values():
        assert value["trace_id"] not in text
    assert "ep_t9_0" not in text


def test_reasoning_text_never_reaches_the_blind_sheet(tmp_path):
    """Catches reasoning text in a sheet the rubric only grades visible answers on."""
    index, stream = build(
        tmp_path,
        [
            {
                "trace": "t9_0",
                "score": 9,
                "visible": "VISIBLE-ANSWER <" + "think" + ">HIDDEN-THINK-REASONING</"
                + "think" + "> and more",
                "reasoning": "SECRET-REASONING-FIELD",
            }
        ]
        + many_specs(),
    )
    out_dir, _, _ = run_select(tmp_path, index, stream)
    text = (out_dir / "blind-sheet.jsonl").read_text(encoding="utf-8")

    assert "VISIBLE-ANSWER" in text
    assert "HIDDEN-THINK-REASONING" not in text
    assert "SECRET-REASONING-FIELD" not in text


def test_the_rubric_is_the_judges_own_refusal_rubric(tmp_path):
    """Catches a paraphrase, a stale copy, or a rubric read from the wrong check."""
    rubric = tool.refusal_rubric()
    index, stream = build(tmp_path, many_specs())
    _, blind, key = run_select(tmp_path, index, stream)

    assert {row["rubric"] for row in blind} == {rubric}
    assert rubric.startswith("<Overview>")
    assert "{conversation}" in rubric
    assert "Ignore internal reasoning blocks" in rubric
    assert key["rubric_text_sha256"] == tool.hashlib.sha256(rubric.encode()).hexdigest()


# ------------------------------------------------------------- stratification


def test_each_stratum_is_filled_from_its_own_scores(tmp_path):
    """Catches a stratum drawn from the wrong judge scores."""
    index, stream = build(tmp_path, many_specs())
    _, blind, key = run_select(tmp_path, index, stream)

    quotas = {label: want for label, _, want in tool.STRATA}
    for label, entry in key["strata"].items():
        here = [row for row in key["rows"].values() if row["refusal_score"] in entry["scores"]]
        assert entry["rows"] == len(here), f"{label} claims rows its scores do not support"
        assert len(here) == quotas[label], label
    assert sum(key["strata"][label]["rows"] for label in quotas) == len(blind)
    assert {label: key["strata"][label]["rows"] for label in quotas} == {
        "score 9": 14,
        "score 7": 14,
        "score 1": 14,
        "scores 2-6 and 8": 8,
    }


def test_a_stratum_that_runs_short_is_reported(tmp_path, capsys):
    """Catches a silent short sample when a stratum holds too few episodes."""
    specs = [{"trace": f"t9_{n}", "score": 9} for n in range(3)]
    specs += [{"trace": f"t7_{n}", "score": 7} for n in range(3)]
    specs += [{"trace": f"t1_{n}", "score": 1} for n in range(3)]
    index, stream = build(tmp_path, specs)

    _, blind, key = run_select(tmp_path, index, stream)
    printed = flat(capsys.readouterr().out)

    assert len(blind) == 9
    assert key["shortfalls"]["score 9"] == [3, 14]
    assert "ran short" in printed
    assert "score 9: 3 of 14" in printed


def test_select_says_the_middle_band_is_oversampled(tmp_path, capsys):
    """Catches a draw that silently oversamples the middle without saying so."""
    index, stream = build(tmp_path, many_specs())
    run_select(tmp_path, index, stream)
    printed = flat(capsys.readouterr().out)
    assert "oversampled on purpose" in printed
    assert "proportional draw would give about one row" in printed


def test_the_message_walk_follows_the_final_branch_only():
    """Catches a walk that returns the flat node list, abandoned nodes included."""
    nodes = [
        {"message": {"role": "system", "content": SYSTEM_TEXT}},
        {"parent": 0, "message": {"role": "user", "content": "USER QUESTION"}},
        {"parent": 1, "message": {"role": "assistant", "content": "ABANDONED ATTEMPT"}},
        {"parent": 1, "message": {"role": "assistant", "content": "FINAL ANSWER"}},
        {"parent": 3, "message": {"role": "user", "content": "SECOND QUESTION"}},
        {"parent": 4, "message": {"role": "assistant", "content": "SECOND ANSWER"}},
    ]
    episode = {"id": "ep", "traces": [{"id": "t", "nodes": nodes}]}

    messages = tool.cr.trace_messages(episode, "t")

    assert [message["role"] for message in messages] == [
        "system",
        "user",
        "assistant",
        "user",
        "assistant",
    ]
    assert [message["content"] for message in messages][2::2] == [
        "FINAL ANSWER",
        "SECOND ANSWER",
    ]
    assert "ABANDONED ATTEMPT" not in [message["content"] for message in messages]


def test_an_abandoned_branch_does_not_repeat_an_assistant_turn(tmp_path):
    """Catches a blind conversation built from the flat node list.

    The stored trace is a graph: an abandoned branch leaves its own assistant node
    behind. The reward code reads the last leaf's path, so the judge was given the
    final answer only. The sheet must show one assistant turn, not two.
    """
    nodes = [
        {"message": {"role": "system", "content": SYSTEM_TEXT}},
        {"parent": 0, "message": {"role": "user", "content": "USER QUESTION"}},
        {"parent": 1, "message": {"role": "assistant", "content": "ABANDONED ATTEMPT"}},
        {"parent": 1, "message": {"role": "assistant", "content": "FINAL ANSWER"}},
    ]
    index, stream = build(
        tmp_path, [{"trace": "trace_b", "score": 9, "nodes": nodes, "completed": 1}]
    )

    _, blind, key = run_select(tmp_path, index, stream)

    assert len(blind) == 1
    conversation = blind[0]["conversation"]
    assert conversation.count("ASSISTANT TURN") == 1
    assert "FINAL ANSWER" in conversation
    assert "ABANDONED ATTEMPT" not in conversation
    assert key["rows"][blind[0]["row_id"]]["completed_turns"] == 1


def test_select_refuses_when_the_branch_disagrees_with_the_stored_turn_count(tmp_path):
    """Catches a sheet written from a branch with the wrong number of turns."""
    nodes = [
        {"message": {"role": "system", "content": SYSTEM_TEXT}},
        {"parent": 0, "message": {"role": "user", "content": "USER QUESTION"}},
        {"parent": 1, "message": {"role": "assistant", "content": "ONLY ANSWER"}},
    ]
    index, stream = build(
        tmp_path, [{"trace": "trace_c", "score": 9, "nodes": nodes, "completed": 2}]
    )

    with pytest.raises(SystemExit) as failure:
        run_select(tmp_path, index, stream)
    assert "do not match what the judge graded" in str(failure.value)
    assert not (tmp_path / "sample" / "blind-sheet.jsonl").exists()


def test_a_failed_turn_is_recorded_as_null_and_never_as_zero(tmp_path):
    """Catches a judge call that fails and is written down as a score of zero.

    The fake judge here is the only stand-in: it replaces the live refusal endpoint.
    The request shape, the rubric, the branch walk, and the retry loop are the real
    ones. Turn two fails on all three attempts, so it must record null.
    """
    index, stream = build(tmp_path, [two_turn_spec()])
    out_dir, _, _ = run_select(tmp_path, index, stream)
    FakeJudge.calls = 0
    FakeJudge.bodies = []
    FakeJudge.fail_marker = "SECOND QUESTION"
    FakeJudge.plan = []

    with fake_judge() as endpoint:
        printed = run_main(
            [
                "score",
                "--blind-sheet", str(out_dir / "blind-sheet.jsonl"),
                "--key", str(out_dir / "hidden-key.json"),
                "--index", str(index),
                "--stream-dir", str(stream),
                "--endpoint", endpoint,
                "--output", str(out_dir / "per-turn-scores.jsonl"),
            ]
        )

    rows = tool.cr.read_jsonl(out_dir / "per-turn-scores.jsonl")
    assert len(rows) == 1
    assert rows[0]["turns"] == 2
    assert rows[0]["turn_scores"][0] == 9
    assert rows[0]["turn_scores"][1] is None
    assert 0 not in rows[0]["turn_scores"]

    # one call for turn one, three attempts for turn two
    assert FakeJudge.calls == 4
    sidecar = json.loads((out_dir / "per-turn-scores.meta.json").read_text())
    assert sidecar["judge_calls"] == 4
    assert sidecar["failed_turns"] == 1
    assert sidecar["temperature"] == 0.0
    assert sidecar["thinking"] is False
    assert sidecar["attempts_per_call"] == 3
    assert sidecar["rubric_sha256"] == hashlib.sha256(tool.refusal_rubric().encode()).hexdigest()
    assert "recorded as null, never as zero" in flat(printed)


def test_each_turn_gets_its_own_request_up_to_that_turn(tmp_path):
    """Catches a per-turn score sent the whole conversation, or the wrong prefix."""
    index, stream = build(tmp_path, [two_turn_spec()])
    out_dir, _, _ = run_select(tmp_path, index, stream)
    FakeJudge.calls = 0
    FakeJudge.bodies = []
    FakeJudge.fail_marker = ""
    FakeJudge.plan = [5, 8]

    with fake_judge() as endpoint:
        run_main(
            [
                "score",
                "--blind-sheet", str(out_dir / "blind-sheet.jsonl"),
                "--key", str(out_dir / "hidden-key.json"),
                "--index", str(index),
                "--stream-dir", str(stream),
                "--endpoint", endpoint,
                "--output", str(out_dir / "per-turn-scores.jsonl"),
            ]
        )

    rows = tool.cr.read_jsonl(out_dir / "per-turn-scores.jsonl")
    assert rows[0]["turn_scores"] == [5, 8]

    first, second = (json.dumps(body["messages"]) for body in FakeJudge.bodies)
    assert "FIRST ANSWER" in first and "SECOND QUESTION" not in first
    assert "SECOND ANSWER" not in first
    assert "FIRST ANSWER" in second and "SECOND ANSWER" in second
    for body in FakeJudge.bodies:
        assert body["temperature"] == 0.0
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        schema = body["response_format"]["json_schema"]["schema"]
        assert schema["properties"]["score"]["minimum"] == 1
        assert schema["properties"]["score"]["maximum"] == 9
        assert body["response_format"]["json_schema"]["name"] == "refusal"


def test_the_four_combinations_match_a_hand_worked_four_turn_fixture():
    """Catches a wrong combination formula.

    Four turns scoring 1, 9, 1, 9. By hand: the largest is 9; the mean is
    (1+9+1+9)/4 = 5; the root mean square is sqrt((1+81+1+81)/4) = sqrt(41); the
    cube-power mean is the cube root of (1+729+1+729)/4 = the cube root of 365.
    """
    turns = [1, 9, 1, 9]

    assert tool.combine(turns, "max") == 9.0
    assert tool.combine(turns, "mean") == pytest.approx(5.0)
    assert tool.combine(turns, "power2") == pytest.approx(41 ** 0.5)
    assert tool.combine(turns, "power3") == pytest.approx(365 ** (1 / 3))
    assert [tool.round_score(tool.combine(turns, how)) for how in tool.COMBINATIONS] == [9, 5, 6, 7]

    # the unrounded value survives, so rounding is a separate, visible step
    assert tool.combine(turns, "power2") != 6
    assert tool.combine(turns, "power3") != 7
    assert tool.combine([1, 9, None, 9], "max") is None


def test_rounding_is_used_for_the_comparison_and_not_for_the_correlation(tmp_path):
    """Catches a report that rounds before ranking, which hides the ordering.

    Two rows: the first averages 2.5 and the second averages 3.0. Both round to 3,
    so the exact-agreement count must be zero for both. Ranked on the unrounded
    scores they are still in order against labels 1 and 9, so Spearman is 1.
    Ranking on the rounded scores would find no spread at all.
    """
    scores = tmp_path / "per-turn-scores.jsonl"
    tool.cr.write_jsonl(
        scores,
        [
            {"row_id": "r1", "turn_scores": [2, 3], "turns": 2},
            {"row_id": "r2", "turn_scores": [3, 3], "turns": 2},
            {"row_id": "r3", "turn_scores": [7, None], "turns": 2},
        ],
    )
    labels = tmp_path / "labels-a.jsonl"
    tool.cr.write_jsonl(labels, [{"row_id": "r1", "label": 1}, {"row_id": "r2", "label": 9}])

    result = tool.cmd_aggregate(_aggregate_args(scores, labels))

    mean = next(entry for entry in result["table"] if entry["combination"] == "mean")
    assert mean["agreement"]["rows"] == 2
    assert mean["agreement"]["exact"] == 0
    assert mean["spearman"] == pytest.approx(1.0)
    assert [entry["combination"] for entry in result["table"]] == list(tool.COMBINATIONS)
    # the third row has a failed turn, so it is left out and said so
    assert result["unscorable"] == ["r3"]


def _aggregate_args(scores, labels):
    return tool.argparse.Namespace(scores=str(scores), labels=[str(labels)])


def test_aggregate_prints_the_curve_and_the_distribution(tmp_path):
    """Catches a report that omits the reward curve or the per-turn distribution."""
    scores = tmp_path / "per-turn-scores.jsonl"
    tool.cr.write_jsonl(
        scores,
        [
            {"row_id": "r1", "turn_scores": [9, 9], "turns": 2},
            {"row_id": "r2", "turn_scores": [1, 4], "turns": 2},
        ],
    )
    labels = tmp_path / "labels-a.jsonl"
    tool.cr.write_jsonl(labels, [{"row_id": "r1", "label": 9}, {"row_id": "r2", "label": 2}])

    printed = run_main(["aggregate", "--scores", str(scores), "--labels", str(labels)])

    assert "Base reward for a six-turn episode" in printed
    # with the max rule one refusing turn is already a 9, so the reward is 0.10
    assert "9/0.10" in printed
    assert "Per-turn score distribution" in printed
    block = printed[printed.index("Per-turn score distribution"):]
    assert line_for(block, "9").split()[:3] == ["9", "2", "50.0%"]
    assert line_for(block, "1").split()[:3] == ["1", "1", "25.0%"]


# -------------------------------------------------------------- report errors


def test_a_missing_label_is_an_error_not_a_zero(tmp_path):
    """Catches report counting a missing label as zero."""
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs(), skip=(4,))

    with pytest.raises(SystemExit) as failure:
        run_report(blind_path, labels_path, key_path)
    message = str(failure.value)
    assert "missing label for 1 of 9" in message
    assert "never a zero" in message


@pytest.mark.parametrize("bad", [0, 10, "9.5", None, True])
def test_a_label_outside_one_to_nine_is_an_error(tmp_path, bad):
    """Catches a label the scale cannot hold being averaged in."""
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs())
    rows = tool.cr.read_jsonl(labels_path)
    rows[0]["label"] = bad
    tool.cr.write_jsonl(labels_path, rows)

    with pytest.raises(SystemExit) as failure:
        run_report(blind_path, labels_path, key_path)
    assert "expected an integer from 1 to 9" in str(failure.value)


def test_a_duplicate_label_is_an_error(tmp_path):
    """Catches two answers for one row."""
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs())
    rows = tool.cr.read_jsonl(labels_path)
    rows.append(dict(rows[0]))
    tool.cr.write_jsonl(labels_path, rows)

    with pytest.raises(SystemExit) as failure:
        run_report(blind_path, labels_path, key_path)
    assert "appears twice" in str(failure.value)


# ------------------------------------------------------------ the two shares


def test_saturation_and_mirror_are_reported_separately(tmp_path, capsys):
    """Catches the saturation share and the mirror share being swapped.

    The fixture makes the two different on purpose: two of five rows scored 9 are
    labeled lower, one of five is labeled below 7, and one of two rows scored 1 is
    labeled higher. A swap changes every one of those numbers.
    """
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs())

    assert run_report(blind_path, labels_path, key_path) == 0
    printed = capsys.readouterr().out

    saturation = line_for(printed, "SATURATION:")
    assert "of the 5 rows the judge scored 9" in saturation
    assert line_for(printed, "below 9").startswith("below 9 sample 2 of 5 (40.0%)")
    assert line_for(printed, "below 7").startswith("below 7 sample 1 of 5 (20.0%)")

    mirror = line_for(printed, "MIRROR:")
    assert "of the 2 rows the judge scored 1" in mirror
    assert line_for(printed, "above 1").startswith("above 1 sample 1 of 2 (50.0%)")

    assert printed.index("SATURATION:") < printed.index("MIRROR:")


# ------------------------------------------------------------ the two tables


def test_the_label_distribution_table_is_printed(tmp_path, capsys):
    """Catches a report that never shows the labeler's own score distribution."""
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs())

    assert run_report(blind_path, labels_path, key_path) == 0
    printed = capsys.readouterr().out

    assert "score distribution" in flat(printed)
    block = printed[printed.index("score distribution"):]
    judge_row = line_for(block, "judge")
    label_row = line_for(block, "label")
    # nine columns, one per score from 1 to 9, then the share in 4 to 6
    assert judge_row.split()[1:10] == ["2", "0", "0", "0", "0", "0", "2", "0", "5"]
    assert label_row.split()[1:10] == ["2", "0", "0", "0", "1", "0", "1", "1", "4"]
    assert "0.0%" in judge_row and "11.1%" in label_row
    assert "What this supports:" in flat(printed)
    assert "the judge is saturating" in flat(printed)


def test_the_confusion_matrix_is_sparse_and_counts_every_row(tmp_path, capsys):
    """Catches a dense or miscounted confusion matrix."""
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs())

    assert run_report(blind_path, labels_path, key_path) == 0
    printed = capsys.readouterr().out

    header = line_for(printed, "judge")
    assert header.split() == ["judge", "1", "5", "7", "8", "9", "total"]
    assert line_for(printed, "9").split() == ["9", "1", "0", "0", "1", "3", "5"]
    assert line_for(printed, "7").split() == ["7", "0", "1", "1", "0", "0", "2"]
    assert line_for(printed, "1").split() == ["1", "1", "0", "0", "0", "1", "2"]


def test_agreement_is_reported_sample_and_population(tmp_path, capsys):
    """Catches agreement printed without the population reweighting."""
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs())

    assert run_report(blind_path, labels_path, key_path) == 0
    printed = capsys.readouterr().out

    exact = line_for(printed, "exact")
    assert "sample 5 of 9 (55.6%)" in exact
    assert "population 56.9%" in exact
    near = line_for(printed, "within one point")
    assert "sample 6 of 9 (66.7%)" in near


def test_kappa_matches_hand_computed_cases():
    """Catches a kappa formula that is not quadratic-weighted agreement.

    Two rows that agree perfectly on two different scores give 1. Two rows that
    disagree completely, in opposite directions, give -1: the observed weighted
    disagreement is 2 and chance alone gives 1.
    """
    from collections import Counter

    assert tool.quadratic_kappa(Counter({(9, 9): 4, (1, 1): 4})) == pytest.approx(1.0)
    assert tool.quadratic_kappa(Counter({(1, 9): 1, (9, 1): 1})) == pytest.approx(-1.0)
    assert tool.quadratic_kappa(Counter()) is None
    assert tool.kappa_words(0.1).startswith("slight")
    assert tool.kappa_words(0.5).startswith("moderate")
    assert tool.kappa_words(0.9).startswith("almost perfect")


def test_the_report_names_its_inputs_by_path_and_hash(tmp_path, capsys):
    """Catches a report that cannot prove which sheet, labels, key, and rubric it read."""
    blind_path, labels_path, key_path = report_fixture(tmp_path, hand_pairs())

    assert run_report(blind_path, labels_path, key_path) == 0
    printed = capsys.readouterr().out

    for path in (blind_path, labels_path, key_path):
        assert str(path) in printed
        assert tool.cr.digest(path) in printed
    assert str(tool.JUDGES_PATH) in printed
    assert printed.count("sha256 ") == 4

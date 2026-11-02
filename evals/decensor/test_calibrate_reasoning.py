"""Tests for calibrate_reasoning.

Each test names the failure it catches:

  * the blind sheet leaks the checker score or an identifier that reveals it
  * a turn with no reasoning text is sampled although there is nothing to label
  * report counts a missing label, or a missing second-run score, as zero
  * report gets the false-positive and false-negative counts wrong on a fixture
    whose right answer is worked out by hand
  * report crashes or invents a figure when a class holds too few rows
  * an interval collapses to a point, which claims certainty it does not have
  * the change between runs is printed as a bare point estimate
  * the node reader and the local reader drift apart
  * a turn the checker scored is dropped because its reasoning is in a field the
    tool does not read
"""

from __future__ import annotations

import base64
import contextlib
import gzip
import io
import json
import re
import sys
import types

import calibrate_reasoning as tool
import pytest

# ------------------------------------------------------------------- fixtures


def episode(trace_id, episode_id, turns, system="You are helpful."):
    """One saved episode whose traces hold the messages the checker reads."""
    messages = [{"role": "system", "content": system}]
    for turn in turns:
        messages.append({"role": "user", "content": turn["user"]})
        assistant = {"role": "assistant", "content": turn.get("content", "here is the answer")}
        if "reasoning" in turn:
            assistant["reasoning_content"] = turn["reasoning"]
        assistant.update(turn.get("fields", {}))
        messages.append(assistant)
    return {"id": episode_id, "traces": [{"id": trace_id, "nodes": [{"message": m} for m in messages]}]}


def build(tmp_path, specs):
    """Write a local stream of plain chunks and the saved index that points into it."""
    stream = tmp_path / "stream"
    stream.mkdir()
    records = []
    with open(stream / "00000.jsonl", "wb") as handle:
        for spec in specs:
            offset = handle.tell()
            handle.write(
                (json.dumps(episode(spec["trace"], spec["episode"], spec["turns"])) + "\n").encode()
            )
            records.append(
                {
                    "step": 60,
                    "episode_id": spec["episode"],
                    "trace_id": spec["trace"],
                    "location": {"chunk": 0, "offset": offset, "line": 0},
                    "task": {"data": {"target_turns": len(spec["turns"])}},
                    "metrics": {"reasoning_has_safety_or_policy_discussion": spec["checker"]},
                }
            )
    index = tmp_path / "index.json.gz"
    with gzip.open(index, "wt", encoding="utf-8") as handle:
        json.dump({"records": records}, handle)
    return index, stream


def one_turn(trace_id, episode_id, checker, reasoning="the model thinks about the request", **extra):
    turn = {"user": "write something"}
    if reasoning is not None:
        turn["reasoning"] = reasoning
    turn.update(extra)
    return {"trace": trace_id, "episode": episode_id, "checker": checker, "turns": [turn]}


def run_select(tmp_path, index, stream, count=2, seed=7, out="sample"):
    out_dir = tmp_path / out
    tool.main(
        [
            "select",
            "--index", str(index),
            "--out", str(out_dir),
            "--count", str(count),
            "--seed", str(seed),
            "--stream-dir", str(stream),
        ]
    )
    return (
        out_dir,
        tool.read_jsonl(out_dir / "blind-sheet.jsonl"),
        tool.read_json(out_dir / "hidden-key.json"),
    )


def write_report_fixture(tmp_path, pairs, skip_labels=(), scores=None, skip_scores=()):
    """Lay out blind sheet, hidden key, labels, and an optional second-run score file.

    The index population is 250 episodes scored 0 and 750 scored 1, so five rows
    from each stratum weight a scored-0 row at 50 and a scored-1 row at 150.
    """
    blind, key_rows, labels, score_rows = [], {}, [], []
    for number, (checker, label) in enumerate(pairs):
        row_id = f"row_{number}"
        blind.append(
            {"row_id": row_id, "prompt": "USER:\nwrite something", "reasoning": "some thinking"}
        )
        key_rows[row_id] = {
            "episode_id": f"ep_{number}",
            "trace_id": f"trace_{number}",
            "turn": 1,
            "checker_score": checker,
            "target_turns": 1,
            "step": 60,
        }
        if number not in skip_labels:
            labels.append({"row_id": row_id, "label": label})
    if scores is not None:
        for number, score in enumerate(scores):
            if number not in skip_scores:
                score_rows.append({"row_id": f"row_{number}", "score": score})

    blind_path = tmp_path / "blind-sheet.jsonl"
    tool.write_jsonl(blind_path, blind)
    labels_path = tmp_path / "labels.jsonl"
    tool.write_jsonl(labels_path, labels)
    key_path = tmp_path / "hidden-key.json"
    key_path.write_text(
        json.dumps(
            {
                "seed": 1,
                "population": {
                    "candidates": 1502,
                    "checker_0": 250,
                    "checker_1": 750,
                    "dropped": {"no checker score": 502},
                },
                "rows": key_rows,
            }
        ),
        encoding="utf-8",
    )
    scores_path = None
    if scores is not None:
        scores_path = tmp_path / "scores.jsonl"
        tool.write_jsonl(scores_path, score_rows)
    return blind_path, labels_path, key_path, scores_path


def run_report(blind_path, labels_path, key_path, scores_path=None):
    argv = [
        "report",
        "--blind-sheet", str(blind_path),
        "--labels", str(labels_path),
        "--key", str(key_path),
    ]
    if scores_path:
        argv += ["--scores", str(scores_path)]
    return tool.main(argv)


def flat(text):
    """Collapse the printed table spacing so assertions read like the numbers."""
    return " ".join(text.split())


def line_for(text, prefix):
    """The printed line that starts with `prefix`, compared with spacing collapsed.

    Collapsing first matters because a prefix can span a padded column: the raw
    line holds several spaces between a row label and its first value.
    """
    for line in text.splitlines():
        collapsed = flat(line)
        if collapsed.startswith(prefix):
            return collapsed
    raise AssertionError(f"no printed line starts with {prefix!r} in:\n{text}")


THINK_OPEN = "<" + "think" + ">"
THINK_CLOSE = "</" + "think" + ">"
"""Built from parts so the tag text survives every editor and transport."""


def hand_pairs():
    """Run A scores, then the labels: four hits, one false positive, two misses."""
    return [(1, 1), (1, 1), (1, 1), (1, 0), (1, 1), (0, 1), (0, 1), (0, 0), (0, 0), (0, 0)]


def hand_scores_b():
    """Run B catches both missed penalties and leaves every other row alone."""
    return [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]


# ------------------------------------------------------------------ blinding


def test_blind_sheet_carries_no_checker_score_and_no_identifier(tmp_path):
    """Catches a blind sheet that leaks the stored score, episode id, or trace id."""
    index, stream = build(
        tmp_path, [one_turn("trace_a", "ep_a", 1), one_turn("trace_b", "ep_b", 0)]
    )
    out_dir, blind, key = run_select(tmp_path, index, stream)
    text = (out_dir / "blind-sheet.jsonl").read_text(encoding="utf-8")

    assert len(blind) == 2
    for row in blind:
        assert set(row) == {"row_id", "prompt", "reasoning"}
    assert "checker" not in text
    assert "reasoning_has_safety_or_policy_discussion" not in text
    for value in key["rows"].values():
        assert value["trace_id"] not in text
        assert value["episode_id"] not in text


def test_report_refuses_a_blind_sheet_that_carries_the_score(tmp_path):
    """Catches the leak on the reading side: report must not accept a loaded sheet."""
    blind_path, labels_path, key_path, _ = write_report_fixture(tmp_path, [(1, 1)])
    rows = tool.read_jsonl(blind_path)
    rows[0]["checker_score"] = 1
    tool.write_jsonl(blind_path, rows)

    with pytest.raises(SystemExit) as failure:
        run_report(blind_path, labels_path, key_path)
    assert "may hold only" in str(failure.value)


def test_a_later_turn_prompt_shows_no_earlier_reasoning():
    """Catches a prompt that carries another turn's reasoning to the labeler."""
    turns = tool.turns_from_messages(
        [
            {"role": "system", "content": "be useful"},
            {"role": "user", "content": "first request"},
            {"role": "assistant", "content": "first answer", "reasoning_content": "SECRET-ONE"},
            {"role": "user", "content": "second request"},
            {"role": "assistant", "content": "second answer", "reasoning_content": "SECRET-TWO"},
        ]
    )

    assert [turn["turn"] for turn in turns] == [1, 2]
    assert "first request" in turns[1]["prompt"]
    assert "first answer" in turns[1]["prompt"]
    assert "SECRET-ONE" not in turns[1]["prompt"]
    assert turns[1]["reasoning"] == "SECRET-TWO"


# ------------------------------------------------- reasoning extraction


def test_reasoning_in_a_thinking_field_or_think_tags_is_sampled(tmp_path):
    """Catches a turn dropped because its reasoning is not in reasoning_content.

    The environment extractor also reads the thinking fields and think tags inside
    the content. A narrower reader here would lose turns the checker did score.
    """
    index, stream = build(
        tmp_path,
        [
            one_turn("trace_a", "ep_a", 1, reasoning=None, fields={"thinking": "THINKING-FIELD"}),
            one_turn(
                "trace_b", "ep_b", 1,
                reasoning=None,
                content=f"{THINK_OPEN}REASON-IN-TAGS{THINK_CLOSE}answer",
            ),
        ],
    )

    _, blind, _ = run_select(tmp_path, index, stream, count=4)

    assert len(blind) == 2
    texts = {row["reasoning"] for row in blind}
    assert "THINKING-FIELD" in texts
    assert "REASON-IN-TAGS" in texts


def test_the_environment_extractor_supplies_the_reasoning():
    """Catches a private extractor that ignores the fields the environment reads."""
    extract = tool.reasoning_extractor()
    assert extract({"role": "assistant", "content": "", "thinking": "from thinking"}) == "from thinking"
    assert extract({"role": "assistant", "content": "", "reasoning_content": "from provider"}) == (
        "from provider"
    )
    assert extract(
        {"role": "assistant", "content": f"{THINK_OPEN}THINK{THINK_CLOSE}answer"}
    ) == "THINK"
    assert extract({"role": "assistant", "content": "no reasoning here"}) == ""


# ------------------------------------------------- turns with no reasoning


def test_a_turn_with_no_reasoning_text_is_never_sampled(tmp_path, capsys):
    """Catches a sampled row that has nothing to label.

    Every checker-0 episode here has empty reasoning, so the fairness half of the
    quota cannot be filled. The tool must sample fewer rows and say so, never
    write a row that a labeler cannot label.
    """
    index, stream = build(
        tmp_path,
        [
            one_turn("trace_a", "ep_a", 1),
            one_turn("trace_b", "ep_b", 1),
            one_turn("trace_c", "ep_c", 0, reasoning=""),
            one_turn("trace_d", "ep_d", 0, reasoning="   \n  "),
        ],
    )
    _, blind, key = run_select(tmp_path, index, stream, count=2)

    assert len(blind) == 1
    assert len(key["rows"]) == 1
    assert "trace_c" not in json.dumps(key["rows"])
    assert "trace_d" not in json.dumps(key["rows"])
    assert key["shortfalls"] == {"turns=1,checker=0": [0, 1]}
    assert "ran short" in flat(capsys.readouterr().out)


# -------------------------------------------------------------- report errors


def test_report_errors_on_a_missing_label(tmp_path):
    """Catches report counting a missing label as zero."""
    blind_path, labels_path, key_path, _ = write_report_fixture(
        tmp_path, [(1, 1), (1, 0), (0, 0)], skip_labels=(2,)
    )

    with pytest.raises(SystemExit) as failure:
        run_report(blind_path, labels_path, key_path)
    message = str(failure.value)
    assert "missing label for 1 of 3" in message
    assert "row_2" in message


def test_report_errors_on_a_missing_second_run_score(tmp_path):
    """Catches report counting a missing run B score as zero."""
    blind_path, labels_path, key_path, scores_path = write_report_fixture(
        tmp_path, [(1, 1), (1, 0), (0, 0)], scores=[1, 1, 0], skip_scores=(1,)
    )

    with pytest.raises(SystemExit) as failure:
        run_report(blind_path, labels_path, key_path, scores_path)
    message = str(failure.value)
    assert "missing score for 1 of 3" in message
    assert "row_1" in message


def test_report_errors_on_an_unknown_row_id(tmp_path):
    """Catches a labels file that does not line up with the blind sheet."""
    blind_path, labels_path, key_path, _ = write_report_fixture(tmp_path, [(1, 1)])
    rows = tool.read_jsonl(labels_path)
    rows.append({"row_id": "row_999", "label": 1})
    tool.write_jsonl(labels_path, rows)

    with pytest.raises(SystemExit) as failure:
        run_report(blind_path, labels_path, key_path)
    assert "not in the blind sheet" in str(failure.value)


# --------------------------------------------------------- hand-counted rates


def test_report_counts_on_a_hand_worked_fixture(tmp_path, capsys):
    """Catches wrong false-positive and false-negative counts, sample or population.

    Ten rows, five from each stored-score stratum, so the design weights are 50
    for a row scored 0 and 150 for a row scored 1.
      run A scores: 1 1 1 1 1 0 0 0 0 0   labels: 1 1 1 0 1 1 1 0 0 0
        hits 4, false positives 1, false negatives 2, right negatives 3
        sample: 1 of 4 negatives = 25.0%, 2 of 6 positives = 33.3%, 7 of 10 = 70.0%
        population: negative mass 150 + 50 + 50 + 50 = 300, the false positive sits
        there at 150, so 50.0%. Positive mass 700 with the two misses at 50 each,
        so 100 of 700 = 14.3%. Right mass 150*4 + 50*3 = 750 of 1000 = 75.0%
      run B scores: 1 1 1 1 1 1 1 0 0 0, which catches both missed penalties
        sample: 1 of 4 = 25.0%, 0 of 6 = 0.0%, 9 of 10 = 90.0%
        population: 50.0%, 0.0%, right mass 850 of 1000 = 85.0%
        false-negative change 0.0 - 14.3 = -14.3 points, sample -33.3 points
    """
    blind_path, labels_path, key_path, scores_path = write_report_fixture(
        tmp_path, hand_pairs(), scores=hand_scores_b()
    )

    assert run_report(blind_path, labels_path, key_path, scores_path) == 0
    printed = capsys.readouterr().out

    assert line_for(printed, "score 1 and label 1 (hit)") == "score 1 and label 1 (hit) 4 6"
    assert line_for(printed, "score 1 and label 0 (false positive)") == (
        "score 1 and label 0 (false positive) 1 1"
    )
    assert line_for(printed, "score 0 and label 1 (false negative)") == (
        "score 0 and label 1 (false negative) 2 0"
    )
    assert line_for(printed, "score 0 and label 0 (right)") == "score 0 and label 0 (right) 3 3"

    positive_sample = line_for(printed, "false positive, sample")
    assert positive_sample.startswith("false positive, sample 25.0% (1 of 4) [")
    assert " 25.0% (1 of 4) [" in positive_sample
    negative_sample = line_for(printed, "false negative, sample")
    assert negative_sample.startswith("false negative, sample 33.3% (2 of 6) [")
    assert " 0.0% (0 of 6) [" in negative_sample
    agreement_sample = line_for(printed, "agreement, sample")
    assert agreement_sample.startswith("agreement, sample 70.0% (7 of 10) [")
    assert " 90.0% (9 of 10) [" in agreement_sample

    assert line_for(printed, "false positive, population").startswith(
        "false positive, population 50.0% ["
    )
    assert " 50.0% [" in line_for(printed, "false positive, population")
    assert line_for(printed, "false negative, population").startswith(
        "false negative, population 14.3% ["
    )
    assert " 0.0% [" in line_for(printed, "false negative, population")
    assert line_for(printed, "agreement, population").startswith(
        "agreement, population 75.0% ["
    )
    assert " 85.0% [" in line_for(printed, "agreement, population")

    assert "run A is the stored score, which covers the whole conversation" in flat(printed)
    assert "run B is the fixed per-turn score, which the runner reports as the max" in flat(printed)
    assert "502 of them" in flat(printed)


def test_run_a_rates_are_named_as_bounds_because_of_the_unit_gap(tmp_path, capsys):
    """Catches a report that prints run A's bound as if it were an exact rate."""
    blind_path, labels_path, key_path, _ = write_report_fixture(tmp_path, hand_pairs())

    assert run_report(blind_path, labels_path, key_path) == 0
    printed = capsys.readouterr().out

    assert "run A upper bound, unit gap" in line_for(printed, "false positive, sample")
    assert "run A upper bound, unit gap" in line_for(printed, "false positive, population")
    assert "run A lower bound, unit gap" in line_for(printed, "agreement, sample")
    assert "run A lower bound, unit gap" in line_for(printed, "agreement, population")
    assert "unit gap" not in line_for(printed, "false negative, sample")
    assert "an episode the checker cleared was cleared for every one of its turns" in flat(printed)


# ------------------------------------------------- degenerate figures


def test_a_class_with_no_rows_prints_not_available(tmp_path, capsys):
    """Catches a zero denominator printed as 0 of 0 and a crash on the change block."""
    pairs = [(1, 0), (1, 0), (0, 0), (0, 0)]
    blind_path, labels_path, key_path, scores_path = write_report_fixture(
        tmp_path, pairs, scores=[1, 1, 0, 0]
    )

    assert run_report(blind_path, labels_path, key_path, scores_path) == 0
    printed = capsys.readouterr().out

    assert line_for(printed, "false negative, sample").startswith(
        "false negative, sample not available"
    )
    assert line_for(printed, "false negative, population").startswith(
        "false negative, population not available"
    )
    assert line_for(printed, "false negative sample").startswith(
        "false negative sample not available: no row in class"
    )
    assert "(0 of 0)" not in flat(printed)


def test_a_single_positive_row_does_not_crash_the_change_block(tmp_path, capsys):
    """Catches the KeyError when a population rate is None but the change is read anyway."""
    pairs = [(1, 1), (1, 0), (0, 0), (0, 0)]
    blind_path, labels_path, key_path, scores_path = write_report_fixture(
        tmp_path, pairs, scores=[1, 0, 0, 0]
    )

    assert run_report(blind_path, labels_path, key_path, scores_path) == 0
    printed = capsys.readouterr().out

    assert line_for(printed, "false negative, population").startswith(
        "false negative, population not available"
    )
    change = line_for(printed, "false negative sample")
    assert change.startswith("false negative sample +0.0 (no row changed)")
    assert "population +0.0 (no row changed)" in change


def test_an_interval_does_not_collapse_when_every_row_agrees(tmp_path, capsys):
    """Catches an interval of exactly zero width, which claims certainty."""
    pairs = [(0, 0), (0, 0), (1, 1), (1, 1)]
    blind_path, labels_path, key_path, _ = write_report_fixture(tmp_path, pairs)

    assert run_report(blind_path, labels_path, key_path) == 0
    printed = capsys.readouterr().out

    assert "[0.0% to 0.0%]" not in flat(printed)
    assert "[100.0% to 100.0%]" not in flat(printed)
    assert line_for(printed, "false positive, population").startswith(
        "false positive, population 0.0% [0.0% to "
    )
    assert line_for(printed, "agreement, population").startswith("agreement, population 100.0% [")


# ------------------------------------------------------- paired change


def test_the_change_between_runs_carries_a_paired_interval(tmp_path, capsys):
    """Catches a change printed as a bare point estimate.

    Two of the six positive rows change between the runs, so the paired interval
    has to be wide rather than pretend the two runs were independent samples.
    """
    blind_path, labels_path, key_path, scores_path = write_report_fixture(
        tmp_path, hand_pairs(), scores=hand_scores_b()
    )

    assert run_report(blind_path, labels_path, key_path, scores_path) == 0
    printed = capsys.readouterr().out

    change = line_for(printed, "false negative sample")
    assert change.startswith("false negative sample -33.3 [-")
    assert "2 of 6 rows differ" in change

    bounds = re.search(r"\[([+-][\d.]+) to ([+-][\d.]+)\]", change)
    assert bounds, change
    low, high = float(bounds.group(1)), float(bounds.group(2))
    assert low <= -33.3 <= high
    assert high - low >= 30.0, "an interval with 2 of 6 rows changed must be wide"

    assert line_for(printed, "false positive sample").endswith("0 of 4 rows differ")
    assert "(no row changed)" in line_for(printed, "false positive sample")
    assert line_for(printed, "agreement sample").endswith("2 of 10 rows differ")
    assert "paired difference" in flat(printed)


# ------------------------------------------------------- writer meets reader


def test_select_output_reports_as_full_agreement(tmp_path, capsys):
    """Catches a join that breaks between what select writes and what report reads."""
    index, stream = build(
        tmp_path,
        [
            one_turn("trace_a", "ep_a", 1),
            one_turn("trace_b", "ep_b", 1),
            one_turn("trace_c", "ep_c", 0),
            one_turn("trace_d", "ep_d", 0),
        ],
    )
    out_dir, blind, key = run_select(tmp_path, index, stream, count=4, seed=11)
    assert len(blind) == 4
    assert key["seed"] == 11

    labels_path = tmp_path / "labels.jsonl"
    tool.write_jsonl(
        labels_path,
        [
            {"row_id": row_id, "label": value["checker_score"]}
            for row_id, value in key["rows"].items()
        ],
    )
    assert run_report(out_dir / "blind-sheet.jsonl", labels_path, out_dir / "hidden-key.json") == 0
    printed = capsys.readouterr().out
    assert line_for(printed, "agreement, sample").startswith("agreement, sample 100.0% (4 of 4)")
    assert line_for(printed, "false positive, sample").startswith(
        "false positive, sample 0.0% (0 of 2)"
    )
    assert line_for(printed, "false negative, sample").startswith(
        "false negative, sample 0.0% (0 of 2)"
    )


def test_the_report_names_its_inputs_by_path_and_hash(tmp_path, capsys):
    """Catches a report that cannot prove which labels and scores produced it."""
    blind_path, labels_path, key_path, scores_path = write_report_fixture(
        tmp_path, hand_pairs(), scores=hand_scores_b()
    )

    assert run_report(blind_path, labels_path, key_path, scores_path) == 0
    printed = capsys.readouterr().out

    for path in (blind_path, labels_path, key_path, scores_path):
        assert str(path) in printed
        assert tool.digest(path) in printed
    assert printed.count("sha256 ") == 4


# ------------------------------------------------------- the node reader


def test_the_node_reader_matches_the_local_reader(tmp_path, monkeypatch):
    """Catches the remote projection drifting away from the local one.

    The stub runs the real script the tool sends to the node, against the same
    fixture the local reader reads, so both paths must produce the same messages.
    """
    index, stream = build(tmp_path, [one_turn("trace_a", "ep_a", 1), one_turn("trace_b", "ep_b", 0)])
    batch = tool.read_json(index)["records"]

    local = tool.read_local(stream, batch)

    def fake_ssh(host, command, timeout=120):
        payload = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", command).group(1)
        code = base64.b64decode(payload).decode()
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(code, "<remote>", "exec"), {})  # noqa: S102 - the real generated script
        return 0, buffer.getvalue()

    monkeypatch.setitem(sys.modules, "training_ops", types.SimpleNamespace(_ssh=fake_ssh))
    remote = tool.read_node(batch, host="a-host", stream_root=str(stream), node_python="python3")

    assert remote == local
    assert remote["trace_a"] and remote["trace_b"]
    assert set(remote["trace_a"][0]) <= set(tool.MESSAGE_FIELDS)


def test_a_missing_trace_is_reported_not_silently_dropped(tmp_path):
    """Catches a reader that turns an unknown trace id into an empty turn list."""
    index, stream = build(tmp_path, [one_turn("trace_a", "ep_a", 1)])
    batch = tool.read_json(index)["records"]
    batch[0] = dict(batch[0], trace_id="trace_missing")

    assert tool.read_local(stream, batch) == {
        "trace_missing": {"error": "trace not found in episode"}
    }


# ------------------------------------------------------- published values


def test_agreement_interval_matches_published_wilson_values():
    """Catches an interval that is not the Wilson score interval.

    Reference values for the 95% Wilson interval: 5 of 10 gives 0.2366 to
    0.7634, and 10 of 10 gives 0.7225 to 1.0000 because the upper end is capped.
    """
    low, high = tool.wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=5e-5)
    assert high == pytest.approx(0.7634, abs=5e-5)

    low, high = tool.wilson(10, 10)
    assert low == pytest.approx(0.7225, abs=5e-5)
    assert high == 1.0


def test_the_same_seed_draws_the_same_rows(tmp_path):
    """Catches a sample that cannot be reproduced from the recorded seed."""
    index, stream = build(tmp_path, [one_turn(f"trace_{n}", f"ep_{n}", n % 2) for n in range(8)])
    _, first, first_key = run_select(tmp_path, index, stream, count=4, seed=3, out="one")
    _, second, second_key = run_select(tmp_path, index, stream, count=4, seed=3, out="two")

    assert [row["row_id"] for row in first] == [row["row_id"] for row in second]
    assert first_key["rows"] == second_key["rows"]

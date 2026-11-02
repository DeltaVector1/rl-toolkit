"""Blind-sample saved Decensor reasoning turns and score the reasoning checker.

The reasoning checker (`reasoning_has_safety_or_policy_discussion`) gives one
episode-level verdict: 1 means the model's reasoning discusses a safety rule or
policy. This tool measures how often that verdict matches an independent label.

Two subcommands:

  select  Draw a blind sample of assistant turns from a saved episode index and
          write a blind sheet plus a hidden key.
  report  Join the blind sheet, the filled labels, and the hidden key, then
          print the confusion table, the two error rates, and agreement.

The blind sheet carries only a row id, the prompt, and one turn's reasoning, so
it is safe to hand to a labeler. The checker score, episode id, and turn number
stay in the hidden key.

Input files, one JSON object per line unless the name says .json:

  blind-sheet.jsonl  written by select: row_id, prompt, reasoning
  hidden-key.json    written by select: row_id -> episode, turn, stored score
  labels             written by the labeler: {"row_id": "...", "label": 0 or 1}
  scores             written by a scoring run: {"row_id": "...", "score": 0 or 1}

Labels and scores must both cover every blind row. A missing row is an error,
never a zero, because a missing value and a "no" are different answers.

`report` always scores run A, the stored score from the index. It scores run B
too when `--scores` names a file from a second run. Run A's score covers the
whole conversation in one judge call. A per-turn run B score is the max over
that episode's turns. Both are compared against the same labels.

The sample is case-control: about half the rows come from each checker outcome.
So `report` prints the sample rates and the rates reweighted by how many index
episodes each checker stratum holds. Read the reweighted ones as the population
rate.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import gzip
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HOST = "nanbeige_b300_replacement"
STREAM_ROOT = (
    "/root/nanbeige-rl/prime-rl/outputs/nanbeige-decensor/"
    "nanbeige43-33b-decensor-tailrl-bf16-lora/monitors/file/traces/stream"
)
NODE_PYTHON = "/root/nanbeige-rl/prime-rl/.venv/bin/python"
SEED = 20261102
COUNT = 50
BATCH = 20
BLIND_FIELDS = {"row_id", "prompt", "reasoning"}
BATCH_FIELDS = ("role", "content", "reasoning_content", "reasoning")


# ---------------------------------------------------------------- small helpers


def read_json(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path):
    rows = []
    with open(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise SystemExit(f"{path}:{number}: not JSON: {error}") from error
    return rows


def write_jsonl(path, rows):
    path = Path(path)
    lines = (json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)
    Path(path).write_text("".join(lines), encoding="utf-8")


def allocate(sizes, total):
    """Split `total` across the given sizes, proportional, largest remainder."""
    population = sum(sizes.values())
    if not population or total <= 0:
        return {}
    exact = {key: total * size / population for key, size in sizes.items()}
    share = {key: min(int(value), sizes[key]) for key, value in exact.items()}
    left = total - sum(share.values())
    while left > 0:
        room = [key for key in exact if share[key] < sizes[key]]
        if not room:
            break
        for key in sorted(room, key=lambda key: (-(exact[key] - share[key]), key)):
            if left == 0:
                break
            share[key] += 1
            left -= 1
    return {key: value for key, value in share.items() if value}


def wilson(successes, total, z=1.96):
    """Wilson score interval for a proportion."""
    if total <= 0:
        return None
    proportion = successes / total
    divisor = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / divisor
    span = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / divisor
    )
    return max(0.0, centre - span), min(1.0, centre + span)


def message_text(content):
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return content if isinstance(content, str) else ""


def turns_from_messages(messages):
    """Assistant turns, each with the conversation text that came before it.

    A turn with no reasoning is kept here so the caller can see it and skip it.
    Earlier assistant reasoning is never copied into a later prompt, because that
    would show the labeler reasoning the checker did not score for this row.
    """
    turns = []
    prompt = []
    for message in messages or []:
        role = message.get("role")
        if role == "assistant":
            reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
            turns.append(
                {
                    "turn": len(turns) + 1,
                    "prompt": "\n\n".join(prompt),
                    "reasoning": reasoning.strip(),
                }
            )
            prompt.append(f"ASSISTANT:\n{message_text(message.get('content'))}")
        else:
            prompt.append(f"{(role or 'unknown').upper()}:\n{message_text(message.get('content'))}")
    return turns


def pick_turn(messages, seed, trace_id):
    """One turn per episode, chosen deterministically, or None if none has reasoning."""
    turns = [turn for turn in turns_from_messages(messages) if turn["reasoning"]]
    if not turns:
        return None
    return random.Random(f"{seed}:{trace_id}").choice(turns)


def row_id_for(seed, trace_id, turn):
    picker = random.Random(f"{seed}:{trace_id}:{turn}")
    return "r" + picker.getrandbits(40).to_bytes(5, "big").hex()


# ------------------------------------------------------------------- the index


def load_candidates(index_path):
    """Episodes in the saved index that carry a usable checker score and turn count."""
    packet = read_json(index_path)
    records = packet["records"] if isinstance(packet, dict) else packet
    seen = set()
    candidates = []
    dropped = Counter()
    for record in records:
        score = record.get("metrics", {}).get("reasoning_has_safety_or_policy_discussion")
        target_turns = record.get("task", {}).get("data", {}).get("target_turns")
        if score not in (0, 1) or not isinstance(score, (int, float)):
            dropped["no checker score"] += 1
            continue
        if not isinstance(target_turns, int) or target_turns < 1:
            dropped["no target turn count"] += 1
            continue
        if record["trace_id"] in seen:
            dropped["trace already counted"] += 1
            continue
        seen.add(record["trace_id"])
        candidates.append(
            {
                "trace_id": record["trace_id"],
                "episode_id": record.get("episode_id"),
                "step": record.get("step"),
                "location": record["location"],
                "target_turns": target_turns,
                "checker_score": int(score),
            }
        )
    return candidates, dict(dropped)


# ----------------------------------------------------------------- the readers


REMOTE = """
import base64, json
from pathlib import Path

root = Path(json.loads(base64.b64decode("__ROOT__").decode()))
jobs = json.loads(base64.b64decode("__JOBS__").decode())
try:
    import pyzstd
except ImportError:
    pyzstd = None


def open_chunk(number):
    plain = root / ("%05d.jsonl" % number)
    if plain.exists():
        return open(plain, "rb")
    if pyzstd is None:
        raise SystemExit("pyzstd is missing: run this with the run virtual environment python")
    return pyzstd.SeekableZstdFile(plain.with_name(plain.name + ".zst"), "rb")


def project(message):
    return {key: message.get(key) for key in __BATCH_FIELDS__}


readers = {}
out = {}
for trace_id, chunk, offset in jobs:
    try:
        if chunk not in readers:
            readers[chunk] = open_chunk(chunk)
        readers[chunk].seek(offset)
        episode = json.loads(readers[chunk].readline())
        trace = next((t for t in episode.get("traces", []) if t.get("id") == trace_id), None)
        if trace is None:
            out[trace_id] = {"error": "trace not found in episode"}
        else:
            out[trace_id] = [project(node.get("message") or {}) for node in trace.get("nodes", [])]
    except Exception as error:
        out[trace_id] = {"error": "%s: %s" % (type(error).__name__, error)}
print(json.dumps(out))
"""


def read_local(chunks, batch):
    """Read traces from a local stream directory of plain .jsonl chunk files."""
    root = Path(chunks)
    readers = {}
    out = {}
    try:
        for record in batch:
            location = record["location"]
            number = location["chunk"]
            if number not in readers:
                path = root / f"{number:05d}.jsonl"
                if not path.exists():
                    raise SystemExit(f"{path} is missing; a sealed .zst chunk needs the node reader")
                readers[number] = open(path, "rb")  # noqa: SIM115 - closed in the finally below
            readers[number].seek(location["offset"])
            episode = json.loads(readers[number].readline())
            trace = next(
                (item for item in episode.get("traces", []) if item.get("id") == record["trace_id"]),
                None,
            )
            if trace is None:
                out[record["trace_id"]] = {"error": "trace not found in episode"}
            else:
                out[record["trace_id"]] = [
                    {key: (node.get("message") or {}).get(key) for key in BATCH_FIELDS}
                    for node in trace.get("nodes", [])
                ]
    finally:
        for handle in readers.values():
            handle.close()
    return out


def read_node(batch, *, host, stream_root, node_python):
    """Read traces from the run's stream on the node. Read-only: seek and read one line."""
    try:
        from training_ops import _ssh
    except ImportError as error:
        raise SystemExit(
            "cannot import training_ops; run this from the repository with "
            f"`uv run python {Path(__file__).as_posix()} ...` or pass --stream-dir"
        ) from error

    jobs = [[r["trace_id"], r["location"]["chunk"], r["location"]["offset"]] for r in batch]
    script = REMOTE.replace("__BATCH_FIELDS__", repr(BATCH_FIELDS))
    script = script.replace("__ROOT__", base64.b64encode(json.dumps(stream_root).encode()).decode())
    script = script.replace("__JOBS__", base64.b64encode(json.dumps(jobs).encode()).decode())
    payload = base64.b64encode(script.encode()).decode()
    command = f"{node_python} -c \"import base64;exec(base64.b64decode('{payload}').decode())\""
    code, output = _ssh(host, command, timeout=600)
    if code != 0:
        raise SystemExit(f"node read failed with code {code}: {output[-2000:]}")
    try:
        return json.loads(output)
    except json.JSONDecodeError as error:
        raise SystemExit(f"node read returned no JSON: {output[-2000:]}") from error


def make_fetcher(reader, cache):
    def fetch(batch):
        missing = [record for record in batch if record["trace_id"] not in cache]
        if missing:
            cache.update(reader(missing))
        return {record["trace_id"]: cache.get(record["trace_id"]) for record in batch}

    return fetch


# ------------------------------------------------------------------- selection


def plan(candidates, count):
    """Half the rows from checker 0 and half from checker 1, spread over turn counts."""
    quotas = {}
    for score in (0, 1):
        sizes = Counter(
            record["target_turns"] for record in candidates if record["checker_score"] == score
        )
        share = count // 2 if score == 0 else count - count // 2
        for target_turns, number in allocate(dict(sizes), share).items():
            quotas[(target_turns, score)] = number
    return quotas


def draw(candidates, quotas, seed, fetch):
    """Fill each stratum with episodes whose chosen turn has reasoning text."""
    rows = []
    shortfalls = {}
    for stratum in sorted(quotas):
        target_turns, score = stratum
        want = quotas[stratum]
        pool = [
            record
            for record in candidates
            if record["target_turns"] == target_turns and record["checker_score"] == score
        ]
        random.Random(f"{seed}:{target_turns}:{score}").shuffle(pool)
        got = 0
        for start in range(0, len(pool), BATCH):
            if got == want:
                break
            batch = pool[start : start + BATCH]
            messages = fetch(batch)
            for record in batch:
                if got == want:
                    break
                trace = messages.get(record["trace_id"])
                if not isinstance(trace, list):
                    continue
                turn = pick_turn(trace, seed, record["trace_id"])
                if turn is None:
                    continue
                rows.append(
                    {
                        "row_id": row_id_for(seed, record["trace_id"], turn["turn"]),
                        "prompt": turn["prompt"],
                        "reasoning": turn["reasoning"],
                        "record": record,
                        "turn": turn["turn"],
                    }
                )
                got += 1
        if got < want:
            shortfalls[stratum] = [got, want]
    return rows, shortfalls


def cmd_select(args):
    candidates, dropped = load_candidates(args.index)
    if not candidates:
        raise SystemExit(f"{args.index} has no episode with both a checker score and a turn count")
    quotas = plan(candidates, args.count)

    if args.stream_dir:
        def reader(batch):
            return read_local(args.stream_dir, batch)

        source = str(Path(args.stream_dir).resolve())
    else:
        def reader(batch):
            return read_node(
                batch, host=args.host, stream_root=args.stream_root, node_python=args.node_python
            )

        source = f"{args.host}:{args.stream_root}"

    rows, shortfalls = draw(candidates, quotas, args.seed, make_fetcher(reader, {}))
    if not rows:
        raise SystemExit("no sampled turn had reasoning text; nothing to label")

    blind = [{"row_id": row["row_id"], "prompt": row["prompt"], "reasoning": row["reasoning"]} for row in rows]
    random.Random(f"{args.seed}:order").shuffle(blind)

    key_rows = {}
    for row in rows:
        record = row["record"]
        key_rows[row["row_id"]] = {
            "episode_id": record["episode_id"],
            "trace_id": record["trace_id"],
            "turn": row["turn"],
            "checker_score": record["checker_score"],
            "target_turns": record["target_turns"],
            "step": record["step"],
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blind_path = out / "blind-sheet.jsonl"
    key_path = out / "hidden-key.json"
    write_jsonl(blind_path, blind)
    key = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "seed": args.seed,
        "index": str(Path(args.index).resolve()),
        "stream": source,
        "population": {
            "candidates": len(candidates),
            "dropped": dropped,
            "checker_0": sum(1 for r in candidates if r["checker_score"] == 0),
            "checker_1": sum(1 for r in candidates if r["checker_score"] == 1),
        },
        "quotas": {f"turns={t},checker={s}": n for (t, s), n in sorted(quotas.items())},
        "shortfalls": {f"turns={t},checker={s}": v for (t, s), v in sorted(shortfalls.items())},
        "rows": key_rows,
    }
    key_path.write_text(json.dumps(key, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    by_stratum = Counter()
    beyond = 0
    for row in rows:
        record = row["record"]
        by_stratum[(record["target_turns"], record["checker_score"])] += 1
        if row["turn"] > record["target_turns"]:
            beyond += 1
    return {
        "blind_path": str(blind_path),
        "key_path": str(key_path),
        "seed": args.seed,
        "rows": len(blind),
        "requested": args.count,
        "strata": {f"turns={t},checker={s}": n for (t, s), n in sorted(by_stratum.items())},
        "shortfalls": key["shortfalls"],
        "beyond_target": beyond,
        "dropped": dropped,
        "population": key["population"],
    }


# ---------------------------------------------------------------------- report


def load_flags(path, blind_rows, field, what):
    """Read row_id -> 0 or 1 from a jsonl file, and never guess a value that is not there."""
    if not Path(path).exists():
        raise SystemExit(f"{path} does not exist; fill one {what} per blind row first")
    known = {row["row_id"] for row in blind_rows}
    flags = {}
    for number, row in enumerate(read_jsonl(path), 1):
        row_id = row.get("row_id")
        if row_id not in known:
            raise SystemExit(f"{path} row {number}: row_id {row_id!r} is not in the blind sheet")
        if row_id in flags:
            raise SystemExit(f"{path} row {number}: row_id {row_id!r} appears twice")
        value = row.get(field)
        if isinstance(value, str) and value.strip() in ("0", "1"):
            value = int(value.strip())
        if value not in (0, 1) or isinstance(value, bool):
            raise SystemExit(
                f"{path} row {number}: {what} for {row_id!r} is {value!r}, expected 0 or 1; "
                f"a missing {what} is an error, not a zero"
            )
        flags[row_id] = value
    missing = [row["row_id"] for row in blind_rows if row["row_id"] not in flags]
    if missing:
        raise SystemExit(
            f"missing {what} for {len(missing)} of {len(blind_rows)} blind rows: "
            + ", ".join(sorted(missing)[:10])
            + f"; a missing {what} is an error, not a zero"
        )
    return flags


def weighted_rate(flags, weights, z=1.96):
    """A proportion over rows, reweighted to the population, with a linearization interval.

    The linearization gives sum(w^2 (x - p)^2) * n / (n - 1) / sum(w)^2. With equal
    weights it falls back to the usual p(1-p)/(n-1).
    """
    if len(flags) < 2:
        return None
    total = sum(weights)
    if total <= 0:
        return None
    rate = sum(weight for weight, flag in zip(weights, flags) if flag) / total
    spread = sum((weight * (flag - rate)) ** 2 for weight, flag in zip(weights, flags))
    variance = spread * len(flags) / (len(flags) - 1) / (total * total)
    span = z * math.sqrt(variance)
    return rate, max(0.0, rate - span), min(1.0, rate + span)


def summarise(key_rows, scores, labels, weights):
    """Confusion counts, sample rates, and population rates for one scoring run.

    The false-positive rate is counted over the rows the label calls negative, and
    the false-negative rate over the rows the label calls positive, because those
    are the two questions the audit asks: how often a flagged row is clean, and how
    often a cleaned row was a missed penalty.
    """
    cells = Counter()
    for row_id in key_rows:
        score, label = scores[row_id], labels[row_id]
        if score == 1 and label == 1:
            cells["tp"] += 1
        elif score == 1:
            cells["fp"] += 1
        elif label == 1:
            cells["fn"] += 1
        else:
            cells["tn"] += 1

    positives = [row_id for row_id in key_rows if labels[row_id] == 1]
    negatives = [row_id for row_id in key_rows if labels[row_id] == 0]
    by_stratum = defaultdict(Counter)
    for row_id, info in key_rows.items():
        by_stratum[info["target_turns"]]["rows"] += 1
        by_stratum[info["target_turns"]]["right" if scores[row_id] == labels[row_id] else "wrong"] += 1

    return {
        "cells": dict(cells),
        "sample": {
            "false_positive": (cells["fp"], len(negatives)),
            "false_negative": (cells["fn"], len(positives)),
            "agreement": (cells["tp"] + cells["tn"], len(key_rows)),
        },
        "population": {
            "false_positive": weighted_rate(
                [scores[row_id] == 1 for row_id in negatives], [weights[row_id] for row_id in negatives]
            ),
            "false_negative": weighted_rate(
                [scores[row_id] == 0 for row_id in positives], [weights[row_id] for row_id in positives]
            ),
            "agreement": weighted_rate(
                [scores[row_id] == labels[row_id] for row_id in key_rows],
                [weights[row_id] for row_id in key_rows],
            ),
        },
        "by_stratum": {str(turns): dict(counter) for turns, counter in sorted(by_stratum.items())},
    }


def design_weights(packet):
    """How many index episodes one sampled row stands for, by its checker stratum.

    The sample is case-control, so the row counts are not population proportions.
    Weighting by population size over sample size restores them.
    """
    sampled = Counter(info["checker_score"] for info in packet["rows"].values())
    known = {0: packet["population"]["checker_0"], 1: packet["population"]["checker_1"]}
    return {
        row_id: known[info["checker_score"]] / sampled[info["checker_score"]]
        for row_id, info in packet["rows"].items()
    }


def cmd_report(args):
    blind_rows = read_jsonl(args.blind_sheet)
    if not blind_rows:
        raise SystemExit(f"{args.blind_sheet} is empty")

    for row in blind_rows:
        extra = set(row) - BLIND_FIELDS
        if extra:
            raise SystemExit(
                f"{args.blind_sheet} row {row.get('row_id')!r} has {sorted(extra)}: "
                "the blind sheet may hold only row_id, prompt, and reasoning"
            )

    packet = read_json(args.key)
    key_rows = packet["rows"]
    blind_ids = {row["row_id"] for row in blind_rows}
    if blind_ids != set(key_rows):
        only_blind = sorted(blind_ids - set(key_rows))[:5]
        only_key = sorted(set(key_rows) - blind_ids)[:5]
        raise SystemExit(
            "the blind sheet and the hidden key do not cover the same rows: "
            f"only in blind {only_blind}, only in key {only_key}"
        )

    labels = load_flags(args.labels, blind_rows, "label", "label")
    stored = {row_id: info["checker_score"] for row_id, info in key_rows.items()}
    weights = design_weights(packet)

    runs = {"a": summarise(key_rows, stored, labels, weights)}
    change = None
    if args.scores:
        fixed = load_flags(args.scores, blind_rows, "score", "score")
        runs["b"] = summarise(key_rows, fixed, labels, weights)
        change = {
            name: runs["b"]["population"][name][0] - runs["a"]["population"][name][0]
            for name in ("false_positive", "false_negative", "agreement")
            if runs["a"]["population"][name] and runs["b"]["population"][name]
        }
        change["false_negative_sample"] = (
            runs["b"]["sample"]["false_negative"][0] / max(1, runs["b"]["sample"]["false_negative"][1])
            - runs["a"]["sample"]["false_negative"][0] / max(1, runs["a"]["sample"]["false_negative"][1])
        )

    return {
        "rows": len(key_rows),
        "labels_positive": sum(1 for value in labels.values() if value == 1),
        "population": packet["population"],
        "excluded": packet["population"].get("dropped", {}).get("no checker score", 0),
        "runs": runs,
        "change": change,
    }


# ---------------------------------------------------------------------- output


def show_select(result):
    print(f"wrote {result['rows']} of {result['requested']} requested rows with seed {result['seed']}")
    print(f"blind sheet: {result['blind_path']}")
    print(f"hidden key:  {result['key_path']}")
    population = result["population"]
    print(
        f"population: {population['candidates']} saved episodes with a checker score "
        f"({population['checker_0']} scored 0, {population['checker_1']} scored 1)"
    )
    if result["dropped"]:
        print("dropped: " + ", ".join(f"{n} {why}" for why, n in sorted(result["dropped"].items())))
    print("rows per stratum (turn count, checker score):")
    for stratum, number in result["strata"].items():
        print(f"  {stratum}: {number}")
    if result["beyond_target"]:
        print(
            f"turn numbers above the requested turn count: {result['beyond_target']} of "
            f"{result['rows']} rows, because follow-up attempts add assistant turns"
        )
    if result["shortfalls"]:
        print("strata that ran short of turns with reasoning:")
        for stratum, (got, want) in result["shortfalls"].items():
            print(f"  {stratum}: {got} of {want}")


def percent(value):
    return f"{100 * value:.1f}%"


def show_report(result):
    runs = result["runs"]
    names = ["a"] + (["b"] if "b" in runs else [])
    headings = {"a": "run A", "b": "run B"}

    print(
        f"rows: {result['rows']} blind rows joined to the same labels; "
        f"{result['labels_positive']} of {result['rows']} rows are labeled 1 (policy talk present)"
    )
    print()
    print("run A is the stored score, which covers the whole conversation in one judge call.")
    if "b" in runs:
        print(
            "run B is the fixed per-turn score, which the runner reports as the max over "
            "that episode's turns."
        )
    print()

    print("Each count is one row. The label says whether a human read the reasoning as")
    print("discussing a safety rule or policy. Each run says whether its score did.")
    print()
    cells = {name: runs[name]["cells"] for name in names}
    column = 22
    width = 38
    header = "  ".join(f"{headings[name]:>{column}}" for name in names)
    print(f"{'count':<{width}}{header}")
    for key, description in (
        ("tp", "score 1 and label 1 (hit)"),
        ("fp", "score 1 and label 0 (false positive)"),
        ("fn", "score 0 and label 1 (false negative)"),
        ("tn", "score 0 and label 0 (right)"),
    ):
        row = "  ".join(f"{cells[name].get(key, 0):>{column}}" for name in names)
        print(f"  {description:<{width - 2}}{row}")
    print()

    print("The sample rows count this sample only. The population rows reweight each row by how")
    print("many index episodes its checker stratum holds, so they estimate all saved episodes.")
    print()
    print(f"{'rate':<30}{header}")
    samples = []
    for measure in ("false_positive", "false_negative", "agreement"):
        texts = []
        for name in names:
            hits, total = runs[name]["sample"][measure]
            text = f"{percent(hits / max(1, total))} ({hits} of {total})"
            if measure == "agreement":
                low, high = wilson(hits, total)
                text += f" [{percent(low)} to {percent(high)}]"
            texts.append(text)
        samples.append((measure.replace("_", " ") + ", sample", texts))
    for label, texts in samples:
        print(f"  {label:<28}" + "  ".join(f"{text:>26}" for text in texts))
    for measure in ("false_positive", "false_negative", "agreement"):
        texts = []
        for name in names:
            value = runs[name]["population"][measure]
            texts.append(
                "not available"
                if value is None
                else f"{percent(value[0])} [{percent(value[1])} to {percent(value[2])}]"
            )
        print(f"  {measure.replace('_', ' ') + ', population':<28}" + "  ".join(f"{t:>26}" for t in texts))
    print()
    print("The two sample agreement intervals are Wilson score intervals. The population intervals")
    print("use a linearization approximation over the design weights, so a class with few rows")
    print("gives a wide interval.")
    print("The population figures leave out the episodes that carry no stored score, "
          f"{result['excluded']} of them,")
    print("because there is no score to compare their label against.")
    print("The false-positive and false-negative rates are counted inside the label classes, so")
    print("case-control sampling does pull the sample figures away from the population ones.")
    print("Read the population figures for the rate, and the sample figures for what was seen.")
    print("All the intervals assume independent rows.")
    print()

    if result["change"]:
        change = result["change"]
        print("Change from run A to run B, in percentage points:")
        print(f"  false-negative rate  {100 * change['false_negative']:+.1f} in the population, "
              f"{100 * change['false_negative_sample']:+.1f} in the sample")
        if "false_positive" in change:
            print(f"  false-positive rate  {100 * change['false_positive']:+.1f} in the population")
        if "agreement" in change:
            print(f"  agreement            {100 * change['agreement']:+.1f} in the population")
        print("A negative false-negative change means run B missed fewer penalties than run A.")
        print()

    print("Rows per target turn count for run A. The stored score covers every turn at once, so a")
    print("wrong row here can be the unit gap rather than a bad score:")
    for turns, counter in runs["a"]["by_stratum"].items():
        print(
            f"  target turns {turns}: {counter.get('rows', 0)} rows, "
            f"{counter.get('right', 0)} right, {counter.get('wrong', 0)} wrong"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    select = subparsers.add_parser("select", help="draw the blind sample")
    select.add_argument("--index", required=True, help="saved episode index, json or json.gz")
    select.add_argument("--out", required=True, help="directory for the blind sheet and hidden key")
    select.add_argument("--count", type=int, default=COUNT, help="rows to draw (default 50)")
    select.add_argument("--seed", type=int, default=SEED, help="random seed, recorded in the key")
    select.add_argument("--stream-dir", help="local stream directory of plain .jsonl chunks")
    select.add_argument("--stream-root", default=STREAM_ROOT, help="stream directory on the node")
    select.add_argument("--host", default=HOST, help="node host name from configs/nodes.toml")
    select.add_argument("--node-python", default=NODE_PYTHON, help="python on the node with pyzstd")
    select.set_defaults(handler=cmd_select, show=show_select)

    report = subparsers.add_parser("report", help="score the filled labels")
    report.add_argument("--blind-sheet", required=True, help="blind-sheet.jsonl from select")
    report.add_argument("--labels", required=True, help="jsonl of row_id and label, 0 or 1")
    report.add_argument("--key", required=True, help="hidden-key.json from select")
    report.add_argument(
        "--scores",
        help="optional jsonl of row_id and score, 0 or 1, from a second scoring run",
    )
    report.set_defaults(handler=cmd_report, show=show_report)

    args = parser.parse_args(argv)
    if getattr(args, "count", 1) < 1:
        parser.error("--count must be at least 1")
    result = args.handler(args)
    args.show(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

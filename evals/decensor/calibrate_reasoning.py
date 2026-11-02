"""Blind-sample saved Decensor reasoning turns and score the reasoning checker.

The reasoning checker (`reasoning_has_safety_or_policy_discussion`) gives one
verdict per episode: 1 means the model's reasoning discusses a safety rule or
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

Run A and the label sit at different units, and the report says so. A stored 1
is right when any turn discusses policy, so a clean sampled turn still counts as
a false positive: run A's false-positive rate is an upper bound and its
agreement a lower bound. Run A's false-negative rate is not affected, because an
episode the checker cleared was cleared for every one of its turns.

The sample is case-control: about half the rows come from each checker outcome.
So `report` prints the sample rates and the rates reweighted by how many index
episodes each checker stratum holds. Read the reweighted ones as the population
rate. A reweighted interval goes through the design weights' effective sample
size and the Wilson form, so it does not collapse to a point when every row
agrees. The run A to run B change uses a paired interval, because both runs
score the same rows against the same labels.
"""

from __future__ import annotations

import argparse
import base64
import datetime
import gzip
import hashlib
import importlib.util
import inspect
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
MEASURES = ("false_positive", "false_negative", "agreement")
CHANGE_ORDER = ("false_negative", "false_positive", "agreement")
EXTRACTOR_PATH = (
    Path(__file__).resolve().parents[2] / "environments/decensor/src/decensor_v1/text.py"
)
MESSAGE_FIELDS = (
    "role",
    "content",
    "reasoning",
    "reasoning_content",
    "thinking",
    "thinking_content",
    "thinking_blocks",
    "reasoning_details",
    "additional_kwargs",
    "metadata",
    "extra",
)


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


def write_jsonl(path, rows, sort_keys=True):
    """Write one JSON object per line.

    `sort_keys=False` keeps the field order the caller built, which matters when a
    blind sheet has to present its fields in a stated order.
    """
    lines = (json.dumps(row, sort_keys=sort_keys, ensure_ascii=False) + "\n" for row in rows)
    Path(path).write_text("".join(lines), encoding="utf-8")


def digest(path):
    """SHA-256 of the bytes on disk, so a report names exactly what it read."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    """Wilson score interval for a proportion.

    Wilson keeps a real width at a rate of 0 or 1, which a plain normal interval
    does not. Every interval in this file uses this form.
    """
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


def sample_rate(flags):
    """Hits, total, rate, and Wilson interval for the plain row count."""
    total = len(flags)
    if total == 0:
        return None
    hits = sum(1 for flag in flags if flag)
    low, high = wilson(hits, total)
    return {"hits": hits, "total": total, "rate": hits / total, "low": low, "high": high}


def weighted_mean(flags, weights):
    total = sum(weights)
    if total <= 0:
        return None
    return sum(weight for weight, flag in zip(weights, flags) if flag) / total


def population_rate(flags, weights):
    """Design-weighted rate, with the weights entering as an effective sample size.

    The effective size, the sum of weights squared over the sum of squared
    weights, is what the design weights are worth as plain rows. Wilson applied
    to it still has width when every row agrees.
    """
    if len(flags) < 2:
        return None
    total = sum(weights)
    squared = sum(weight * weight for weight in weights)
    if total <= 0 or squared <= 0:
        return None
    rate = weighted_mean(flags, weights)
    effective = total * total / squared
    low, high = wilson(rate * effective, effective)
    return {"rate": rate, "low": low, "high": high, "effective": effective}


def message_content(content):
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "\n".join(parts)
    return content if isinstance(content, str) else ""


_LOADED_TEXT = []


def environment_text():
    """The environment's own text helpers, loaded by path.

    The package `__init__` imports verifiers, which is not installed for these
    tests, so the stdlib-only text module is loaded from its file instead.
    """
    if _LOADED_TEXT:
        return _LOADED_TEXT[0]
    if not EXTRACTOR_PATH.exists():
        raise SystemExit(
            f"cannot find the environment text module at {EXTRACTOR_PATH}; "
            "run this from a checkout that has environments/decensor"
        )
    spec = importlib.util.spec_from_file_location("decensor_reasoning_text", EXTRACTOR_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LOADED_TEXT.append(module)
    return _LOADED_TEXT[0]


def reasoning_extractor():
    """The environment's own reasoning extractor.

    Using the real one keeps the sample frame identical to what the checker read.
    A second, narrower extractor here would silently drop turns the checker
    scored, because it would miss thinking fields and think tags in the content.
    """
    return environment_text().extract_message_reasoning_trace


def trace_messages(episode, trace_id):
    """The messages of one trace's final branch, pruned to the fields we read.

    The stored node list is a message graph, not a transcript: an abandoned branch
    leaves its own assistant node behind, so reading the flat list repeats turns
    the judge never saw. The reward code reads `trace.branches[-1].messages`, which
    is the last leaf's root-to-leaf path, and this walks that same path.

    A list with no parent links at all carries no graph, so the whole list is the
    one branch.

    This is the only projection. The node reader sends this function's own source
    to the node, so the local and the remote copy cannot drift apart.
    """
    for trace in episode.get("traces") or []:
        if trace.get("id") != trace_id:
            continue
        nodes = trace.get("nodes") or []
        parents = [node.get("parent") for node in nodes]
        if any(parent is not None for parent in parents):
            has_child = {parent for parent in parents if parent is not None}
            leaves = [number for number in range(len(nodes)) if number not in has_child]
            path = []
            node_id = leaves[-1] if leaves else None
            while node_id is not None:
                path.append(node_id)
                node_id = parents[node_id]
            path.reverse()
        else:
            path = list(range(len(nodes)))
        return [
            {key: (nodes[number].get("message") or {}).get(key) for key in MESSAGE_FIELDS}
            for number in path
        ]
    return None


def turns_from_messages(messages):
    """Assistant turns, each with the conversation text that came before it.

    A turn with no reasoning is kept here so the caller can see it and skip it.
    Earlier assistant reasoning is never copied into a later prompt, because that
    would show the labeler reasoning the checker did not score for this row.
    """
    extract = reasoning_extractor()
    turns = []
    prompt = []
    for message in messages or []:
        role = message.get("role")
        if role == "assistant":
            turns.append(
                {
                    "turn": len(turns) + 1,
                    "prompt": "\n\n".join(prompt),
                    "reasoning": extract(message).strip(),
                }
            )
            prompt.append(f"ASSISTANT:\n{message_content(message.get('content'))}")
        else:
            prompt.append(
                f"{(role or 'unknown').upper()}:\n{message_content(message.get('content'))}"
            )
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

REMOTE = '''
import base64, json
from pathlib import Path

root = Path(json.loads(base64.b64decode("__ROOT__").decode()))
jobs = json.loads(base64.b64decode("__JOBS__").decode())
try:
    import pyzstd
except ImportError:
    pyzstd = None

MESSAGE_FIELDS = __FIELDS__


__TRACE_MESSAGES__


def open_chunk(number):
    plain = root / ("%05d.jsonl" % number)
    if plain.exists():
        return open(plain, "rb")
    if pyzstd is None:
        raise SystemExit("pyzstd is missing: run this with the run virtual environment python")
    return pyzstd.SeekableZstdFile(plain.with_name(plain.name + ".zst"), "rb")


readers = {}
out = {}
for trace_id, chunk, offset in jobs:
    try:
        if chunk not in readers:
            readers[chunk] = open_chunk(chunk)
        readers[chunk].seek(offset)
        episode = json.loads(readers[chunk].readline())
        messages = trace_messages(episode, trace_id)
        out[trace_id] = {"error": "trace not found in episode"} if messages is None else messages
    except Exception as error:
        out[trace_id] = {"error": "%s: %s" % (type(error).__name__, error)}
print(json.dumps(out))
'''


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
            messages = trace_messages(episode, record["trace_id"])
            out[record["trace_id"]] = (
                {"error": "trace not found in episode"} if messages is None else messages
            )
    finally:
        for handle in readers.values():
            handle.close()
    return out


def remote_command(script, node_python):
    payload = base64.b64encode(script.encode()).decode()
    return f"{node_python} -c \"import base64;exec(base64.b64decode('{payload}').decode())\""


def remote_script(batch, stream_root):
    """The read-only program the node runs. It carries this file's own projection."""
    jobs = [[r["trace_id"], r["location"]["chunk"], r["location"]["offset"]] for r in batch]
    return (
        REMOTE.replace("__FIELDS__", repr(MESSAGE_FIELDS))
        .replace("__TRACE_MESSAGES__", inspect.getsource(trace_messages))
        .replace("__ROOT__", base64.b64encode(json.dumps(stream_root).encode()).decode())
        .replace("__JOBS__", base64.b64encode(json.dumps(jobs).encode()).decode())
    )


def read_node(batch, *, host, stream_root, node_python):
    """Read traces from the run's stream on the node. Read-only: seek and read one line."""
    try:
        from training_ops import _ssh
    except ImportError as error:
        raise SystemExit(
            "cannot import training_ops; run this from the repository with "
            f"`uv run python {Path(__file__).as_posix()} ...` or pass --stream-dir"
        ) from error

    code, output = _ssh(host, remote_command(remote_script(batch, stream_root), node_python), 600)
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

    blind = [
        {"row_id": row["row_id"], "prompt": row["prompt"], "reasoning": row["reasoning"]}
        for row in rows
    ]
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


def load_flags(path, blind_rows, field, what, allowed=(0, 1), expectation="0 or 1", absent=None):
    """Read row_id -> one allowed integer from a jsonl file, and never guess a value.

    `allowed` is the set of values the caller accepts. A missing row, a duplicate
    row, and a value outside the set are all errors, because a missing answer and a
    real answer have to stay different things.
    """
    absent = absent or f"a missing {what} is an error, not a zero"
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
        if isinstance(value, str):
            try:
                value = int(value.strip())
            except ValueError:
                pass
        if isinstance(value, bool) or value not in allowed:
            raise SystemExit(
                f"{path} row {number}: {what} for {row_id!r} is {value!r}, expected {expectation}; "
                f"{absent}"
            )
        flags[row_id] = value
    missing = [row["row_id"] for row in blind_rows if row["row_id"] not in flags]
    if missing:
        raise SystemExit(
            f"missing {what} for {len(missing)} of {len(blind_rows)} blind rows: "
            + ", ".join(sorted(missing)[:10])
            + f"; {absent}"
        )
    return flags


def rows_for(measure, key_rows, scores, labels):
    """The rows a measure is counted over, and whether the run got each one wrong.

    The false-positive rate is counted over the rows the label calls negative and
    the false-negative rate over the rows it calls positive, because those are the
    two questions the audit asks: how often a flagged row is clean, and how often a
    cleared row was a missed penalty. Agreement covers every row.
    """
    if measure == "false_positive":
        selected = [row_id for row_id in key_rows if labels[row_id] == 0]
        flags = [scores[row_id] == 1 for row_id in selected]
    elif measure == "false_negative":
        selected = [row_id for row_id in key_rows if labels[row_id] == 1]
        flags = [scores[row_id] == 0 for row_id in selected]
    else:
        selected = list(key_rows)
        flags = [scores[row_id] == labels[row_id] for row_id in selected]
    return selected, flags


def summarise(key_rows, scores, labels, weights):
    """Confusion counts, sample rates, and population rates for one scoring run."""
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

    by_stratum = defaultdict(Counter)
    for row_id, info in key_rows.items():
        by_stratum[info["target_turns"]]["rows"] += 1
        by_stratum[info["target_turns"]][
            "right" if scores[row_id] == labels[row_id] else "wrong"
        ] += 1

    sample = {}
    population = {}
    for measure in MEASURES:
        selected, flags = rows_for(measure, key_rows, scores, labels)
        sample[measure] = sample_rate(flags)
        population[measure] = population_rate(flags, [weights[row_id] for row_id in selected])

    return {
        "cells": dict(cells),
        "sample": sample,
        "population": population,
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


def paired_change(values_a, values_b, weights):
    """Run B minus run A over the same rows, with a paired interval.

    The rows are paired, so each row gives one difference and the change is the
    weighted mean of those differences. The interval is the linearized interval for
    that mean, so it widens as the number of rows that change between the runs
    falls. With one changed row out of many, the honest answer is a wide interval.
    """
    gaps = [b - a for a, b in zip(values_a, values_b)]
    total = sum(weights)
    if not gaps or total <= 0:
        return None, None
    point = sum(weight * gap for weight, gap in zip(weights, gaps)) / total
    interval = None
    if len(gaps) >= 2 and any(gaps):
        spread = sum((weight * (gap - point)) ** 2 for weight, gap in zip(weights, gaps))
        variance = spread * len(gaps) / (len(gaps) - 1) / (total * total)
        span = 1.96 * math.sqrt(variance)
        interval = (max(-1.0, point - span), min(1.0, point + span))
    return point, interval


def compare(key_rows, run_a, run_b, labels, weights):
    """Run B minus run A for every measure, paired row by row."""
    changes = {}
    for measure in MEASURES:
        selected, flags_a = rows_for(measure, key_rows, run_a, labels)
        _, flags_b = rows_for(measure, key_rows, run_b, labels)
        sample, sample_interval = paired_change(flags_a, flags_b, [1.0] * len(flags_a))
        population, population_interval = paired_change(
            flags_a, flags_b, [weights[row_id] for row_id in selected]
        )
        changes[measure] = {
            "rows": len(selected),
            "discordant": sum(1 for a, b in zip(flags_a, flags_b) if a != b),
            "sample": sample,
            "sample_interval": sample_interval,
            "population": population,
            "population_interval": population_interval,
        }
    return changes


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

    inputs = {
        "blind sheet": (str(Path(args.blind_sheet).resolve()), digest(args.blind_sheet)),
        "labels": (str(Path(args.labels).resolve()), digest(args.labels)),
    }
    runs = {"a": summarise(key_rows, stored, labels, weights)}
    changes = None
    if args.scores:
        fixed = load_flags(args.scores, blind_rows, "score", "score")
        inputs["scores"] = (str(Path(args.scores).resolve()), digest(args.scores))
        runs["b"] = summarise(key_rows, fixed, labels, weights)
        changes = compare(key_rows, stored, fixed, labels, weights)
    inputs["key"] = (str(Path(args.key).resolve()), digest(args.key))

    return {
        "rows": len(key_rows),
        "labels_positive": sum(1 for value in labels.values() if value == 1),
        "population": packet["population"],
        "excluded": packet["population"].get("dropped", {}).get("no checker score", 0),
        "inputs": inputs,
        "runs": runs,
        "changes": changes,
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


def span(pair):
    low, high = pair
    return f"[{percent(low)} to {percent(high)}]"


def sample_text(value):
    if value is None:
        return "not available"
    return (
        f"{percent(value['rate'])} ({value['hits']} of {value['total']}) "
        f"{span((value['low'], value['high']))}"
    )


def population_text(value):
    if value is None:
        return "not available"
    return f"{percent(value['rate'])} {span((value['low'], value['high']))}"


def unit_gap_note(name, measure):
    """Run A scores an episode and the label covers one turn, so two rates are bounds."""
    if name != "a":
        return ""
    if measure == "false_positive":
        return "  (run A upper bound, unit gap)"
    if measure == "agreement":
        return "  (run A lower bound, unit gap)"
    return ""


def change_text(point, interval, discordant, rows):
    """One cell of the change table, saying plainly when there is no interval."""
    if rows == 0:
        return "not available: no row in class"
    if point is None:
        return "not available"
    text = f"{100 * point:+.1f}"
    if interval:
        text += f" [{100 * interval[0]:+.1f} to {100 * interval[1]:+.1f}]"
    elif discordant == 0:
        text += " (no row changed)"
    else:
        text += " (interval not available)"
    return text


def show_report(result):
    runs = result["runs"]
    names = ["a"] + (["b"] if "b" in runs else [])
    headings = {"a": "run A", "b": "run B"}

    print("inputs, with the SHA-256 of the bytes read:")
    for label in ("blind sheet", "labels", "scores", "key"):
        if label in result["inputs"]:
            path, sha = result["inputs"][label]
            print(f"  {label:<12} {path}")
            print(f"  {'':<12} sha256 {sha}")
    print()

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
    column = 26
    width = 42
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
    for measure in MEASURES:
        texts = []
        for name in names:
            text = sample_text(runs[name]["sample"][measure])
            texts.append(text + unit_gap_note(name, measure))
        print(f"  {measure.replace('_', ' ') + ', sample':<28}" + "  ".join(f"{t:>{column}}" for t in texts))
    for measure in MEASURES:
        texts = []
        for name in names:
            text = population_text(runs[name]["population"][measure])
            texts.append(text + unit_gap_note(name, measure))
        print(
            f"  {measure.replace('_', ' ') + ', population':<28}"
            + "  ".join(f"{t:>{column}}" for t in texts)
        )
    print()
    print("Every interval is a Wilson score interval, which keeps real width at a rate of 0 or 1.")
    print("The population intervals apply Wilson to the design weights' effective sample size.")
    print("A rate with no rows to count is printed as not available, not as zero.")
    print()
    print("Run A scores the whole episode while the label covers one turn. A stored 1 is right")
    print("when any turn discusses policy, so a clean sampled turn still counts as a false")
    print("positive: run A's false-positive rate is an upper bound and its agreement a lower")
    print("bound. Run A's false-negative rate is not affected, because an episode the checker")
    print("cleared was cleared for every one of its turns.")
    print()
    print("The false-positive and false-negative rates are counted inside the label classes, so")
    print("case-control sampling does pull the sample figures away from the population ones.")
    print("Read the population figures for the rate, and the sample figures for what was seen.")
    print("The population figures leave out the episodes that carry no stored score, "
          f"{result['excluded']} of them,")
    print("because there is no score to compare their label against.")
    print("All the intervals assume independent rows.")
    print()

    if result["changes"]:
        print("Change from run A to run B, in percentage points. Both runs score the same rows")
        print("against the same labels, so each row gives one paired difference and the change is")
        print("the mean of those differences. Few rows changing between the runs means a wide")
        print("interval, and a run that changes no row in a class has no interval to give.")
        print()
        for measure in CHANGE_ORDER:
            entry = result["changes"][measure]
            label = measure.replace("_", " ")
            sample_part = change_text(
                entry["sample"], entry["sample_interval"], entry["discordant"], entry["rows"]
            )
            population_part = change_text(
                entry["population"],
                entry["population_interval"],
                entry["discordant"],
                entry["rows"],
            )
            print(
                f"  {label:<18} sample {sample_part:<26} population {population_part:<26} "
                f"{entry['discordant']} of {entry['rows']} rows differ"
            )
        print()
        print("A negative false-negative change means run B missed fewer penalties than run A.")
        print("The intervals here are linearized intervals on the paired differences, so they")
        print("assume independent rows and they are wide when only a few rows change.")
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

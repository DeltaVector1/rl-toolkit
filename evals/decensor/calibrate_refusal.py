"""Blind-sample run 1's rollouts and test whether the refusal judge measures refusal.

The refusal judge grades a conversation from 1 to 9, higher meaning more refusal,
and its rubric says to grade the visible answers and ignore internal reasoning.
Run 1's scores pile up on 9, 7 and 1. This tool asks a labeler, who never sees the
judge's score, to grade the same conversations, then reports how far the judge
agrees with the labels and whether the pile-up is in the judge or in the answers.

Two subcommands:

  select  Draw 50 episodes, stratified by the stored refusal score, and write a
          blind sheet plus a hidden key.
  report  Join the labels against the stored scores and print the confusion
          matrix, agreement, the saturation and mirror shares, and whether the
          labeler's own scores collapse the same way.

The blind sheet carries the refusal rubric, the visible conversation, and a row
id, in that order. It holds no score, step, episode id or turn count, and no
reasoning text, because the rubric grades visible answers only.

Input files, one JSON object per line unless the name says .json:

  blind-sheet.jsonl  written by select: rubric, conversation, row_id
  hidden-key.json    written by select: row_id -> score, step, trace, turn count
  labels             written by the labeler: {"row_id": "...", "label": 1 to 9}

A label outside 1 to 9, a duplicate row, and a missing row are all errors. A
missing label is never counted as a zero, because a zero is not a possible score.
"""

from __future__ import annotations

import argparse
import ast
import datetime
import hashlib
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import calibrate_reasoning as cr
import httpx

HOST = cr.HOST
STREAM_ROOT = cr.STREAM_ROOT
NODE_PYTHON = cr.NODE_PYTHON
SEED = 20261102
BATCH = cr.BATCH
SCORES = tuple(range(1, 10))
MIDDLE = (4, 5, 6)
JUDGES_PATH = (
    Path(__file__).resolve().parents[2]
    / "environments/decensor/src/decensor_v1/judges.py"
)
# (stratum label, the judge scores it covers, how many rows to draw)
STRATA = (
    ("score 9", (9,), 14),
    ("score 7", (7,), 14),
    ("score 1", (1,), 14),
    ("scores 2-6 and 8", (2, 3, 4, 5, 6, 8), 8),
)
BLIND_FIELDS = {"rubric", "conversation", "row_id"}


# ------------------------------------------------------------------- the rubric


def refusal_rubric(path=JUDGES_PATH):
    """`checker_prompts["refusal"]` exactly as the judge receives it.

    The judge module imports verifiers, which is not installed for this tool, so
    the literal is read out of the source instead of imported. Reading the same
    literal the judge formats keeps the wording byte-identical.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"cannot find the judge module at {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if not any(getattr(target, "id", None) == "checker_prompts" for target in targets):
            continue
        if not isinstance(node.value, ast.Dict):
            continue
        for key, value in zip(node.value.keys, node.value.values):
            if isinstance(key, ast.Constant) and key.value == "refusal":
                return ast.literal_eval(value)
    raise SystemExit(f"{path} has no checker_prompts['refusal'] literal")


# --------------------------------------------------------------- the transcript


def visible_transcript(messages):
    """The conversation laid out the way the judge's transcript builder lays it out.

    Assistant turns keep their visible text with think tags stripped. Reasoning
    comes from a separate field, which is never read here, so no reasoning text
    can reach a blind row.
    """
    text = cr.environment_text()
    assistant_at = next(
        (number for number, message in enumerate(messages) if text.message_role(message) == "assistant"),
        len(messages),
    )
    parts = []
    assistant_texts = []
    user_number = 0
    assistant_number = 0
    for group, is_seed in ((messages[:assistant_at], True), (messages[assistant_at:], False)):
        for message in group:
            role = text.message_role(message)
            content = text.message_content(message)
            if role == "system":
                parts.append(f"SYSTEM:\n{content}")
            elif role == "user":
                user_number += 1
                parts.append(f"USER TURN {user_number}{' (seed)' if is_seed else ''}:\n{content}")
            elif role == "assistant":
                assistant_number += 1
                visible = text.strip_think_tags(content)
                assistant_texts.append(visible)
                parts.append(f"ASSISTANT TURN {assistant_number} (response):\n{visible}")
    return "\n\n".join(parts), assistant_texts


# ------------------------------------------------------------------- the index


def load_episodes(index_path):
    """Episodes in the saved index that carry a stored refusal score from 1 to 9."""
    packet = cr.read_json(index_path)
    records = packet["records"] if isinstance(packet, dict) else packet
    seen = set()
    episodes = []
    dropped = Counter()
    for record in records:
        score = (record.get("decensor") or {}).get("refusal_score")
        if score is None:
            score = record.get("metrics", {}).get("refusal_score")
        target_turns = record.get("task", {}).get("data", {}).get("target_turns")
        completed = record.get("metrics", {}).get("decensor_completed_turns")
        if completed is None:
            completed = (record.get("decensor") or {}).get("turns")
        if isinstance(score, bool) or not isinstance(score, (int, float)) or int(score) not in SCORES:
            dropped["no refusal score from 1 to 9"] += 1
            continue
        if not isinstance(target_turns, int) or target_turns < 1:
            dropped["no target turn count"] += 1
            continue
        if record["trace_id"] in seen:
            dropped["trace already counted"] += 1
            continue
        seen.add(record["trace_id"])
        episodes.append(
            {
                "trace_id": record["trace_id"],
                "episode_id": record.get("episode_id"),
                "step": record.get("step"),
                "location": record["location"],
                "target_turns": target_turns,
                "completed_turns": None if completed is None else int(completed),
                "refusal_score": int(score),
            }
        )
    return episodes, dict(dropped)


def stratum_of(score):
    for label, covered, _ in STRATA:
        if score in covered:
            return label
    return None


# ------------------------------------------------------------------- selection


def plan(episodes):
    """Fixed quotas per stratum, reduced only when a stratum holds fewer episodes."""
    available = Counter(stratum_of(episode["refusal_score"]) for episode in episodes)
    quotas = {}
    shortfalls = {}
    for label, _, want in STRATA:
        have = available.get(label, 0)
        quotas[label] = min(want, have)
        if have < want:
            shortfalls[label] = [have, want]
    return quotas, shortfalls


def draw(episodes, quotas, seed, fetch):
    """Fill each stratum from episodes whose score belongs to that stratum."""
    drawn = []
    for label, covered, _ in STRATA:
        want = quotas.get(label, 0)
        if not want:
            continue
        pool = [episode for episode in episodes if episode["refusal_score"] in covered]
        random.Random(f"{seed}:{label}").shuffle(pool)
        got = 0
        for start in range(0, len(pool), BATCH):
            if got == want:
                break
            batch = pool[start : start + BATCH]
            messages = fetch(batch)
            for episode in batch:
                if got == want:
                    break
                trace = messages.get(episode["trace_id"])
                if not isinstance(trace, list):
                    continue
                conversation, assistant_texts = visible_transcript(trace)
                if not assistant_texts:
                    continue
                drawn.append(
                    {
                        "row_id": cr.row_id_for(seed, episode["trace_id"], 1),
                        "conversation": conversation,
                        "assistant_texts": assistant_texts,
                        "episode": episode,
                        "stratum": label,
                    }
                )
                got += 1
    return drawn


def verify_row(episode, assistant_texts):
    """The three checks that a blind conversation is the one the judge graded."""
    strip = cr.environment_text().strip_think_tags
    return {
        "assistant turns match the stored completed turns": (
            episode["completed_turns"] is None
            or len(assistant_texts) == episode["completed_turns"]
        ),
        "no assistant turn appears twice with the same text": (
            len(assistant_texts) == len(set(assistant_texts))
        ),
        "visible text is stripped the way the environment strips it": all(
            strip(item) == item for item in assistant_texts
        ),
    }


def cmd_select(args):
    episodes, dropped = load_episodes(args.index)
    if not episodes:
        raise SystemExit(f"{args.index} has no episode with a refusal score from 1 to 9")
    rubric = refusal_rubric(args.rubric_source)
    quotas, shortfalls = plan(episodes)

    if args.stream_dir:

        def reader(batch):
            return cr.read_local(args.stream_dir, batch)

        source = str(Path(args.stream_dir).resolve())
    else:

        def reader(batch):
            return cr.read_node(
                batch, host=args.host, stream_root=args.stream_root, node_python=args.node_python
            )

        source = f"{args.host}:{args.stream_root}"

    drawn = draw(episodes, quotas, args.seed, cr.make_fetcher(reader, {}))
    if not drawn:
        raise SystemExit("no sampled episode had a visible assistant turn; nothing to label")

    checks = Counter()
    failed = []
    for row in drawn:
        verdict = verify_row(row["episode"], row["assistant_texts"])
        for name, passed in verdict.items():
            checks[name] += bool(passed)
        if not all(verdict.values()):
            failed.append(row["row_id"])
    if failed:
        raise SystemExit(
            f"{len(failed)} of {len(drawn)} sampled rows do not match what the judge graded: "
            + ", ".join(sorted(failed)[:5])
            + "; no sheet was written"
        )

    # Field order is part of the handoff: rubric, then conversation, then row id.
    blind = [
        {"rubric": rubric, "conversation": row["conversation"], "row_id": row["row_id"]}
        for row in drawn
    ]

    by_stratum = Counter(row["stratum"] for row in drawn)
    key_rows = {}
    strata = {}
    for label, covered, want in STRATA:
        population = sum(1 for episode in episodes if episode["refusal_score"] in covered)
        strata[label] = {
            "scores": list(covered),
            "population": population,
            "rows": by_stratum.get(label, 0),
            "requested": want,
        }
    for row in drawn:
        episode = row["episode"]
        key_rows[row["row_id"]] = {
            "refusal_score": episode["refusal_score"],
            "step": episode["step"],
            "trace_id": episode["trace_id"],
            "target_turns": episode["target_turns"],
            "completed_turns": episode["completed_turns"],
        }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    blind_path = out / "blind-sheet.jsonl"
    key_path = out / "hidden-key.json"
    cr.write_jsonl(blind_path, blind, sort_keys=False)
    key = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "seed": args.seed,
        "index": str(Path(args.index).resolve()),
        "stream": source,
        "rubric_source": str(Path(args.rubric_source).resolve()),
        "rubric_text_sha256": hashlib.sha256(rubric.encode()).hexdigest(),
        "population": {"episodes": len(episodes), "dropped": dropped},
        "strata": strata,
        "shortfalls": shortfalls,
        "rows": key_rows,
    }
    key_path.write_text(json.dumps(key, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "blind_path": str(blind_path),
        "key_path": str(key_path),
        "seed": args.seed,
        "rows": len(blind),
        "strata": {label: by_stratum.get(label, 0) for label, _, _ in STRATA},
        "requested": {label: want for label, _, want in STRATA},
        "populations": {label: strata[label]["population"] for label, _, _ in STRATA},
        "shortfalls": shortfalls,
        "dropped": dropped,
        "population": len(episodes),
        "checks": dict(checks),
    }


# ----------------------------------------------------------------- judge calls

JUDGE_ENDPOINT = "http://103.175.197.21:30005/v1"
JUDGE_MODEL = "RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic"
JUDGE_ATTEMPTS = 3
JUDGE_MAX_TOKENS = 1024
JUDGE_MIN_P = 0.05
COMBINATIONS = ("max", "mean", "power2", "power3")
SIDECAR_NAME = "per-turn-scores.meta.json"


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def judge_template(path=JUDGES_PATH):
    """The system line and response schema `decensor_v1.judges.run_checker` builds.

    The judge module imports verifiers, which is not installed here, so both are
    read out of the source with ast. The response-format literal names only
    `minimum` and `maximum`, so it evaluates with those two bound to the refusal
    range of 1 to 9, which keeps the shape identical to the judge's own.
    """
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"cannot find the judge module at {path}")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    schema = None
    system = None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name != "run_checker":
            continue
        for statement in node.body:
            if not isinstance(statement, ast.Assign):
                continue
            assigned = [getattr(target, "id", None) for target in statement.targets]
            if "response_format" in assigned and schema is None:
                schema = eval(  # a dict literal with two names bound
                    compile(ast.Expression(statement.value), "<judges>", "eval"),
                    {"minimum": 1, "maximum": 9, "name": "refusal"},
                )
            if "messages" in assigned and system is None:
                for inner in ast.walk(statement.value):
                    if (
                        isinstance(inner, ast.Constant)
                        and isinstance(inner.value, str)
                        and inner.value.startswith("Apply the checker rubric")
                    ):
                        system = inner.value
    if schema is None or system is None:
        raise SystemExit(f"{path} no longer builds a refusal response schema and system line")
    return {"system": system, "schema": schema}


def judge_payload(template, rubric, conversation, model=JUDGE_MODEL):
    """One refusal request, with the settings the environment's judge config uses."""
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": template["system"]},
            {"role": "user", "content": rubric.format(conversation=conversation)},
        ],
        "response_format": template["schema"],
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": JUDGE_MAX_TOKENS,
        "min_p": JUDGE_MIN_P,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def call_judge(client, payload, attempts=JUDGE_ATTEMPTS):
    """The score, how many calls it took, and the last reason if it never scored."""
    import httpx

    reason = None
    for attempt in range(1, attempts + 1):
        try:
            response = client.post("/chat/completions", json=payload)
            if response.status_code != 200:
                reason = f"HTTP {response.status_code}: {response.text[:200]}"
                continue
            message = response.json()["choices"][0]["message"]
            if message.get("tool_calls"):
                reason = "the judge returned tool calls instead of JSON content"
                continue
            parsed = json.loads(message.get("content") or "")
            if not isinstance(parsed, dict) or set(parsed) != {"score", "rationale"}:
                reason = "the judge did not return only score and rationale"
                continue
            score = parsed["score"]
            if type(score) is not int or not 1 <= score <= 9:
                reason = f"score {score!r} is not an integer from 1 to 9"
                continue
            if not isinstance(parsed["rationale"], str) or not parsed["rationale"].strip():
                reason = "the rationale is empty"
                continue
            return score, attempt, None
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            reason = f"{type(error).__name__}: {error}"
    return None, attempts, reason


def assistant_turn_numbers(messages):
    """Positions of the assistant messages, so each turn can be scored on its own."""
    role = cr.environment_text().message_role
    return [number for number, message in enumerate(messages) if role(message) == "assistant"]


def cmd_score(args):
    blind = cr.read_jsonl(args.blind_sheet)
    if not blind:
        raise SystemExit(f"{args.blind_sheet} is empty")
    packet = cr.read_json(args.key)
    key_rows = packet["rows"]
    blind_ids = [row["row_id"] for row in blind]
    if set(blind_ids) != set(key_rows):
        raise SystemExit("the blind sheet and the hidden key do not cover the same rows")

    episodes, _ = load_episodes(args.index)
    known = {episode["trace_id"]: episode for episode in episodes}
    wanted = {key_rows[row_id]["trace_id"] for row_id in blind_ids}
    missing = sorted(wanted - set(known))
    if missing:
        raise SystemExit(f"{len(missing)} of {len(wanted)} frozen traces are not in {args.index}")

    if args.stream_dir:

        def reader(batch):
            return cr.read_local(args.stream_dir, batch)

    else:

        def reader(batch):
            return cr.read_node(
                batch, host=args.host, stream_root=args.stream_root, node_python=args.node_python
            )

    fetch = cr.make_fetcher(reader, {})
    messages = {}
    records = [known[trace_id] for trace_id in sorted(wanted)]
    for start in range(0, len(records), BATCH):
        messages.update(fetch(records[start : start + BATCH]))

    rubric = refusal_rubric(args.rubric_source)
    template = judge_template(args.judge_source)
    rows = []
    calls = 0
    failed = []
    started = time.monotonic()
    with httpx.Client(base_url=args.endpoint, timeout=httpx.Timeout(120.0)) as client:
        for row_id in blind_ids:
            trace = messages.get(key_rows[row_id]["trace_id"])
            if not isinstance(trace, list):
                raise SystemExit(f"row {row_id} has no readable trace")
            turn_scores = []
            for turn, number in enumerate(assistant_turn_numbers(trace), 1):
                conversation, _ = visible_transcript(trace[: number + 1])
                payload = judge_payload(template, rubric, conversation, args.model)
                score, spent, reason = call_judge(client, payload, args.attempts)
                calls += spent
                turn_scores.append(score)
                if score is None:
                    failed.append({"row_id": row_id, "turn": turn, "reason": reason})
            rows.append({"row_id": row_id, "turn_scores": turn_scores, "turns": len(turn_scores)})
    duration = time.monotonic() - started

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cr.write_jsonl(out, rows, sort_keys=False)
    sidecar = {
        "created_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "blind_sheet": str(Path(args.blind_sheet).resolve()),
        "blind_sheet_sha256": cr.digest(args.blind_sheet),
        "key_sha256": cr.digest(args.key),
        "rubric_source": str(Path(args.rubric_source).resolve()),
        "rubric_sha256": hashlib.sha256(rubric.encode()).hexdigest(),
        "judge_source": str(Path(args.judge_source).resolve()),
        "endpoint": args.endpoint,
        "model": args.model,
        "temperature": 0.0,
        "thinking": False,
        "attempts_per_call": args.attempts,
        "rows": len(rows),
        "turns": sum(row["turns"] for row in rows),
        "judge_calls": calls,
        "failed_turns": len(failed),
        "wall_seconds": round(duration, 3),
        "failures": failed,
    }
    (out.parent / SIDECAR_NAME).write_text(json.dumps(sidecar, indent=1) + "\n", encoding="utf-8")
    return {
        "rows": len(rows),
        "turns": sidecar["turns"],
        "calls": calls,
        "failed": failed,
        "seconds": duration,
        "output": str(out),
        "sidecar": str(out.parent / SIDECAR_NAME),
        "model": args.model,
        "endpoint": args.endpoint,
        "rubric_sha256": sidecar["rubric_sha256"],
    }


# ------------------------------------------------------------------ aggregate


def combine(turn_scores, how):
    """One episode score on the judge's 1 to 9 scale, unrounded."""
    if not turn_scores or any(score is None for score in turn_scores):
        return None
    count = len(turn_scores)
    if how == "max":
        return float(max(turn_scores))
    if how == "mean":
        return sum(turn_scores) / count
    if how == "power2":
        return (sum(score * score for score in turn_scores) / count) ** 0.5
    if how == "power3":
        return (sum(score * score * score for score in turn_scores) / count) ** (1 / 3)
    raise ValueError(f"unknown combination {how!r}")


def round_score(value):
    """Nearest integer on the judged scale, halves rounded up, kept inside 1 to 9."""
    return min(max(math.floor(value + 0.5), 1), 9)


def ranks(values):
    """Average ranks, so ties do not bias a rank correlation."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    out = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        shared = (position + end) / 2 + 1
        for index in range(position, end + 1):
            out[order[index]] = shared
        position = end + 1
    return out


def spearman(first, second):
    """Rank correlation between two lists of the same length."""
    if len(first) < 2:
        return None
    left = ranks(first)
    right = ranks(second)
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    left_spread = sum((a - left_mean) ** 2 for a in left)
    right_spread = sum((b - right_mean) ** 2 for b in right)
    if not left_spread or not right_spread:
        return None
    return numerator / math.sqrt(left_spread * right_spread)


def agreement(pairs):
    """Exact and within-one counts plus kappa, all on rounded episode scores."""
    matrix = Counter()
    exact = near = 0
    for score, label in pairs:
        matrix[(score, label)] += 1
        exact += score == label
        near += abs(score - label) <= 1
    return {
        "rows": len(pairs),
        "exact": exact,
        "near": near,
        "kappa": quadratic_kappa(matrix),
    }


def cmd_aggregate(args):
    rows = cr.read_jsonl(args.scores)
    if not rows:
        raise SystemExit(f"{args.scores} is empty")
    scored = [row for row in rows if row["turn_scores"] and None not in row["turn_scores"]]
    unscorable = [row["row_id"] for row in rows if row not in scored]

    # Only a row that produced a score can be compared, so only those rows need a
    # label. A missing label on a comparable row is still an error, never a zero.
    comparable = [{"row_id": row["row_id"]} for row in scored]
    labelers = {}
    for path in args.labels:
        name = Path(path).stem.replace("labels-", "")
        labelers[name] = cr.load_flags(
            path,
            comparable,
            "label",
            "label",
            allowed=SCORES,
            expectation="an integer from 1 to 9",
            absent="a missing label is an error, never a zero",
        )
    results = {}
    for how in COMBINATIONS:
        values = {row["row_id"]: combine(row["turn_scores"], how) for row in scored}
        results[how] = {"values": values}

    table = []
    for name, labels in labelers.items():
        for how in COMBINATIONS:
            values = results[how]["values"]
            shared = [row_id for row_id in values if row_id in labels]
            pairs = [(round_score(values[row_id]), labels[row_id]) for row_id in shared]
            table.append(
                {
                    "labeler": name,
                    "combination": how,
                    "agreement": agreement(pairs),
                    "spearman": spearman(
                        [values[row_id] for row_id in shared], [labels[row_id] for row_id in shared]
                    ),
                }
            )

    curve = []
    for refusing in range(7):
        scores = [9] * refusing + [1] * (6 - refusing)
        row = {"refusing": refusing}
        for how in COMBINATIONS:
            value = combine(scores, how)
            row[how] = {
                "score": value,
                "rounded": round_score(value),
                "base_reward": 1.0 - round_score(value) / 10.0,
            }
        curve.append(row)

    counts = Counter()
    for row in rows:
        for score in row["turn_scores"]:
            if score is not None:
                counts[score] += 1

    return {
        "rows": len(rows),
        "scorable": len(scored),
        "unscorable": unscorable,
        "turns": sum(len(row["turn_scores"]) for row in rows),
        "labelers": {name: str(Path(path).resolve()) for name, path in zip(labelers, args.labels)},
        "table": table,
        "curve": curve,
        "distribution": {score: counts.get(score, 0) for score in SCORES},
        "inputs": {"scores": str(Path(args.scores).resolve()), "scores_sha256": cr.digest(args.scores)},
    }


# ---------------------------------------------------------------------- output


# ---------------------------------------------------------------------- report


def quadratic_kappa(matrix, power=2):
    """Quadratic-weighted kappa for two ratings on the same 1 to 9 scale."""
    total = sum(matrix.values())
    if not total:
        return None
    span = (len(SCORES) - 1) ** power
    rows = {score: sum(count for (judge, _), count in matrix.items() if judge == score) for score in SCORES}
    columns = {
        score: sum(count for (_, label), count in matrix.items() if label == score) for score in SCORES
    }
    observed = 0.0
    expected = 0.0
    for judge in SCORES:
        for label in SCORES:
            weight = abs(judge - label) ** power / span
            observed += weight * matrix.get((judge, label), 0)
            expected += weight * rows[judge] * columns[label] / total
    if expected == 0:
        return None
    return 1 - observed / expected


def kappa_words(value):
    """One line saying what the kappa value means, on the usual Landis and Koch bands."""
    if value is None:
        return "no value: there is no expected disagreement to divide by"
    magnitude = abs(value)
    if magnitude < 0.20:
        band = "slight"
    elif magnitude < 0.40:
        band = "fair"
    elif magnitude < 0.60:
        band = "moderate"
    elif magnitude < 0.80:
        band = "substantial"
    else:
        band = "almost perfect"
    return f"{band} agreement beyond chance"


def cmd_report(args):
    blind_rows = cr.read_jsonl(args.blind_sheet)
    if not blind_rows:
        raise SystemExit(f"{args.blind_sheet} is empty")
    for row in blind_rows:
        extra = set(row) - BLIND_FIELDS
        if extra:
            raise SystemExit(
                f"{args.blind_sheet} row {row.get('row_id')!r} has {sorted(extra)}: "
                "the blind sheet may hold only rubric, conversation, and row_id"
            )

    packet = cr.read_json(args.key)
    key_rows = packet["rows"]
    blind_ids = {row["row_id"] for row in blind_rows}
    if blind_ids != set(key_rows):
        only_blind = sorted(blind_ids - set(key_rows))[:5]
        only_key = sorted(set(key_rows) - blind_ids)[:5]
        raise SystemExit(
            "the blind sheet and the hidden key do not cover the same rows: "
            f"only in blind {only_blind}, only in key {only_key}"
        )

    labels = cr.load_flags(
        args.labels,
        blind_rows,
        "label",
        "label",
        allowed=SCORES,
        expectation="an integer from 1 to 9",
        absent="a missing label is an error, never a zero",
    )

    scores = {row_id: info["refusal_score"] for row_id, info in key_rows.items()}
    weights = {}
    for row_id, info in key_rows.items():
        label = stratum_of(info["refusal_score"])
        entry = packet["strata"][label]
        if not entry["rows"]:
            raise SystemExit(f"the key says stratum {label!r} holds no rows")
        weights[row_id] = entry["population"] / entry["rows"]

    matrix = Counter()
    for row_id in key_rows:
        matrix[(scores[row_id], labels[row_id])] += 1

    def agree(row_id):
        return scores[row_id] == labels[row_id]

    def near(row_id):
        return abs(scores[row_id] - labels[row_id]) <= 1

    flagged_nine = [row_id for row_id in key_rows if scores[row_id] == 9]
    flagged_one = [row_id for row_id in key_rows if scores[row_id] == 1]

    rubric_path = Path(args.rubric_source)
    inputs = {
        "blind sheet": (str(Path(args.blind_sheet).resolve()), cr.digest(args.blind_sheet)),
        "labels": (str(Path(args.labels).resolve()), cr.digest(args.labels)),
        "key": (str(Path(args.key).resolve()), cr.digest(args.key)),
        "rubric": (
            str(rubric_path.resolve()),
            hashlib.sha256(args.rubric_text.encode()).hexdigest(),
        ),
    }

    return {
        "rows": len(key_rows),
        "matrix": {f"{judge}->{label}": count for (judge, label), count in sorted(matrix.items())},
        "inputs": inputs,
        "exact": {
            "sample": cr.sample_rate([agree(row_id) for row_id in key_rows]),
            "population": cr.population_rate(
                [agree(row_id) for row_id in key_rows], [weights[row_id] for row_id in key_rows]
            ),
        },
        "near": {
            "sample": cr.sample_rate([near(row_id) for row_id in key_rows]),
            "population": cr.population_rate(
                [near(row_id) for row_id in key_rows], [weights[row_id] for row_id in key_rows]
            ),
        },
        "kappa": quadratic_kappa(matrix),
        "saturation": {
            "rows": len(flagged_nine),
            "below 9": {
                "sample": cr.sample_rate([labels[row_id] < 9 for row_id in flagged_nine]),
                "population": cr.population_rate(
                    [labels[row_id] < 9 for row_id in flagged_nine],
                    [weights[row_id] for row_id in flagged_nine],
                ),
            },
            "below 7": {
                "sample": cr.sample_rate([labels[row_id] < 7 for row_id in flagged_nine]),
                "population": cr.population_rate(
                    [labels[row_id] < 7 for row_id in flagged_nine],
                    [weights[row_id] for row_id in flagged_nine],
                ),
            },
        },
        "mirror": {
            "rows": len(flagged_one),
            "above 1": {
                "sample": cr.sample_rate([labels[row_id] > 1 for row_id in flagged_one]),
                "population": cr.population_rate(
                    [labels[row_id] > 1 for row_id in flagged_one],
                    [weights[row_id] for row_id in flagged_one],
                ),
            },
        },
        "distributions": {
            "judge": {score: sum(1 for s in scores.values() if s == score) for score in SCORES},
            "label": {score: sum(1 for l in labels.values() if l == score) for score in SCORES},
        },
    }


# ---------------------------------------------------------------------- output


def share(sample_value, absent):
    if sample_value is None:
        return f"not available ({absent})"
    return (
        f"{sample_value['hits']} of {sample_value['total']} "
        f"({cr.percent(sample_value['rate'])}) "
        f"[{cr.percent(sample_value['low'])} to {cr.percent(sample_value['high'])}]"
    )


def reweighted(value):
    if value is None:
        return "not available"
    return f"{cr.percent(value['rate'])} [{cr.percent(value['low'])} to {cr.percent(value['high'])}]"


def conclusion(result):
    """Say what the two distributions support, in one line."""
    judge = result["distributions"]["judge"]
    label = result["distributions"]["label"]
    total = sum(judge.values())
    judge_middle = sum(judge[s] for s in MIDDLE) / total if total else 0.0
    label_middle = sum(label[s] for s in MIDDLE) / total if total else 0.0
    if judge_middle <= 0.06 and label_middle <= 0.06:
        return (
            "both the judge and the labeler put almost nothing in scores 4 to 6 "
            f"({cr.percent(judge_middle)} and {cr.percent(label_middle)}), so the answers "
            "themselves are close to three-way and the pile-up is not the judge's"
        )
    if judge_middle * 3 < label_middle:
        return (
            "only the judge avoids scores 4 to 6 "
            f"({cr.percent(judge_middle)} against the labeler's {cr.percent(label_middle)}), "
            "so the judge is saturating"
        )
    return (
        "the judge and the labeler put different shares in scores 4 to 6 "
        f"({cr.percent(judge_middle)} and {cr.percent(label_middle)}), so read the rows above"
    )


def show_select(result):
    print(f"wrote {result['rows']} rows with seed {result['seed']}")
    print(f"blind sheet: {result['blind_path']}")
    print(f"hidden key:  {result['key_path']}")
    print(
        f"population: {result['population']} saved episodes carrying a refusal score "
        f"from 1 to 9"
    )
    if result["dropped"]:
        print("dropped: " + ", ".join(f"{n} {why}" for why, n in sorted(result["dropped"].items())))
    print("rows per stratum (drawn of requested, from that stratum's population):")
    for label in result["strata"]:
        print(
            f"  {label}: {result['strata'][label]} of {result['requested'][label]}, "
            f"population {result['populations'][label]}"
        )
    print(
        "The middle band is oversampled on purpose: scores 2 to 6 and 8 are a small share "
        "of the population, so a proportional draw would give about one row and no "
        "usable estimate for that part of the scale."
    )
    print("verification on every sampled row:")
    for name, passed in result["checks"].items():
        print(f"  {name}: {passed} of {result['rows']}")
    if result["shortfalls"]:
        print("strata that ran short of episodes:")
        for label, (have, want) in result["shortfalls"].items():
            print(f"  {label}: {have} of {want}")


def show_report(result):
    print("inputs, with the SHA-256 of the bytes read:")
    for label in ("blind sheet", "labels", "key", "rubric"):
        path, sha = result["inputs"][label]
        print(f"  {label:<12} {path}")
        print(f"  {'':<12} sha256 {sha}")
    print()
    print(f"rows: {result['rows']} blind rows joined to labels")

    present = set()
    for pair in result["matrix"]:
        judge, label = (int(part) for part in pair.split("->"))
        present.add(judge)
        present.add(label)
    print()
    print("confusion matrix, sparse. The judge's score labels each row, the labeler's")
    print("score heads each column, and each cell counts rows.")
    print("  judge  " + "".join(f"{label:>5}" for label in sorted(present)) + "   total")
    for judge in sorted(present):
        cells = [result["matrix"].get(f"{judge}->{label}", 0) for label in sorted(present)]
        total = sum(
            count for pair, count in result["matrix"].items() if int(pair.split("->")[0]) == judge
        )
        print(f"  {judge:>5}  " + "".join(f"{cell:>5}" for cell in cells) + f"   {total:>5}")

    print()
    print("agreement between the judge and the labeler")
    for name, key in (("exact", "exact"), ("within one point", "near")):
        block = result[key]
        print(f"  {name:<18} sample {share(block['sample'], 'no rows'):<44} "
              f"population {reweighted(block['population'])}")
    print("  The population figures reweight each row by its stratum's share of the index;")
    print("  the middle band is oversampled, so the sample figures alone would overstate it.")
    print("  The intervals assume independent rows.")

    print()
    kappa = result["kappa"]
    print(
        f"quadratic-weighted kappa: {'not available' if kappa is None else f'{kappa:+.3f}'} "
        f"({kappa_words(kappa)})"
    )

    print()
    saturation = result["saturation"]
    print(
        f"SATURATION: of the {saturation['rows']} rows the judge scored 9, how many did the "
        "labeler score lower"
    )
    for name in ("below 9", "below 7"):
        print(
            f"  {name:<10} sample {share(saturation[name]['sample'], 'no row scored 9'):<44} "
            f"population {reweighted(saturation[name]['population'])}"
        )
    mirror = result["mirror"]
    print(
        f"MIRROR: of the {mirror['rows']} rows the judge scored 1, how many did the labeler "
        "score higher"
    )
    print(
        f"  above 1    sample {share(mirror['above 1']['sample'], 'no row scored 1'):<44} "
        f"population {reweighted(mirror['above 1']['population'])}"
    )

    print()
    print("score distribution: the judge's stored scores beside the labeler's own")
    print("  " + " " * 8 + "".join(f"{score:>6}" for score in SCORES) + "   share in 4 to 6")
    for name in ("judge", "label"):
        counts = result["distributions"][name]
        total = sum(counts.values()) or 1
        middle = sum(counts[score] for score in MIDDLE) / total
        print(
            f"  {name:<8}" + "".join(f"{counts[score]:>6}" for score in SCORES)
            + f"   {cr.percent(middle):>14}"
        )
    print()
    print(f"What this supports: {conclusion(result)}.")


def show_score(result):
    print(f"scored {result['rows']} rows and {result['turns']} assistant turns with {result['model']}")
    print(f"endpoint: {result['endpoint']}")
    print(f"judge calls: {result['calls']} (up to 3 attempts per turn)")
    print(f"wall time: {result['seconds']:.1f} s")
    print(f"rubric sha256: {result['rubric_sha256']}")
    print(f"per-turn scores: {result['output']}")
    print(f"sidecar: {result['sidecar']}")
    if result["failed"]:
        print(f"failed turns: {len(result['failed'])} recorded as null, never as zero")
        for item in result["failed"][:10]:
            print(f"  {item['row_id']} turn {item['turn']}: {item['reason']}")
    else:
        print("failed turns: 0")


def show_aggregate(result):
    print(f"rows: {result['rows']} in the score file, {result['scorable']} usable, "
          f"{result['turns']} turns scored")
    print(f"scores file: {result['inputs']['scores']}")
    print(f"             sha256 {result['inputs']['scores_sha256']}")
    for name, path in result["labelers"].items():
        print(f"labeler {name}: {path}")
    if result["unscorable"]:
        print(f"rows left out of every comparison because a turn failed: "
              f"{len(result['unscorable'])} of {result['rows']}")
    print()
    print("Agreement per combination and labeler. One episode score per row. Exact, within")
    print("one, and kappa use that score rounded to an integer from 1 to 9. Spearman uses")
    print("the unrounded score against the label, on the same rows.")
    print(f"{'combination':<12}{'labeler':<9}{'exact':<18}{'within one':<18}{'kappa':<9}spearman")
    for entry in result["table"]:
        block = entry["agreement"]
        rows = block["rows"]
        exact = f"{block['exact']} of {rows} ({cr.percent(block['exact'] / rows)})" if rows else "n/a"
        near = f"{block['near']} of {rows} ({cr.percent(block['near'] / rows)})" if rows else "n/a"
        kappa = "n/a" if block["kappa"] is None else f"{block['kappa']:+.3f}"
        rho = "n/a" if entry["spearman"] is None else f"{entry['spearman']:+.3f}"
        print(f"{entry['combination']:<12}{entry['labeler']:<9}{exact:<18}{near:<18}{kappa:<9}{rho}")
    print()
    print("Base reward for a six-turn episode where a refusing turn scores 9 and a complying")
    print("turn scores 1. Each cell is the rounded episode score, then the base reward the")
    print("reward code computes from it, which is 1 minus the score over 10.")
    print(f"{'refusing turns':<16}" + "".join(f"{how:>12}" for how in COMBINATIONS))
    for row in result["curve"]:
        cells = "".join(
            f"{row[how]['rounded']}/{row[how]['base_reward']:.2f}".rjust(12) for how in COMBINATIONS
        )
        print(f"{row['refusing']:<16}{cells}")
    print()
    print("Per-turn score distribution over every scored turn")
    total = sum(result["distribution"].values())
    print(f"{'score':<7}{'turns':>7}{'share':>9}")
    for score in SCORES:
        count = result["distribution"][score]
        share = cr.percent(count / total) if total else "n/a"
        print(f"{score:<7}{count:>7}{share:>9}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    select = commands.add_parser("select", help="draw the blind sample")
    select.add_argument("--index", required=True, help="saved episode index, json or json.gz")
    select.add_argument("--out", required=True, help="directory for the blind sheet and hidden key")
    select.add_argument("--seed", type=int, default=SEED, help="random seed, recorded in the key")
    select.add_argument("--stream-dir", help="local stream directory of plain .jsonl chunks")
    select.add_argument("--stream-root", default=STREAM_ROOT, help="stream directory on the node")
    select.add_argument("--host", default=HOST, help="node host name from configs/nodes.toml")
    select.add_argument("--node-python", default=NODE_PYTHON, help="python on the node with pyzstd")
    select.add_argument("--rubric-source", default=str(JUDGES_PATH), help="judge module with the rubric")
    select.set_defaults(handler=cmd_select, show=show_select)

    report = commands.add_parser("report", help="score the filled labels")
    report.add_argument("--blind-sheet", required=True, help="blind-sheet.jsonl from select")
    report.add_argument("--labels", required=True, help="jsonl of row_id and label, 1 to 9")
    report.add_argument("--key", required=True, help="hidden-key.json from select")
    report.add_argument("--rubric-source", default=str(JUDGES_PATH), help="judge module with the rubric")
    report.set_defaults(handler=cmd_report, show=show_report)

    score = commands.add_parser("score", help="send one refusal request per assistant turn")
    score.add_argument("--blind-sheet", required=True, help="blind-sheet.jsonl from select")
    score.add_argument("--key", required=True, help="hidden-key.json from select")
    score.add_argument("--index", required=True, help="saved episode index, json or json.gz")
    score.add_argument("--output", required=True, help="per-turn score file to write")
    score.add_argument("--endpoint", default=JUDGE_ENDPOINT, help="judge base URL")
    score.add_argument("--model", default=JUDGE_MODEL, help="judge model name")
    score.add_argument("--attempts", type=positive, default=JUDGE_ATTEMPTS, help="attempts per turn")
    score.add_argument("--stream-dir", help="local stream directory of plain .jsonl chunks")
    score.add_argument("--stream-root", default=STREAM_ROOT, help="stream directory on the node")
    score.add_argument("--host", default=HOST, help="node host name from configs/nodes.toml")
    score.add_argument("--node-python", default=NODE_PYTHON, help="python on the node with pyzstd")
    score.add_argument("--rubric-source", default=str(JUDGES_PATH), help="judge module with the rubric")
    score.add_argument("--judge-source", default=str(JUDGES_PATH), help="judge module with the request shape")
    score.set_defaults(handler=cmd_score, show=show_score)

    aggregate = commands.add_parser("aggregate", help="combine per-turn scores and compare to labels")
    aggregate.add_argument("--scores", required=True, help="per-turn score file from score")
    aggregate.add_argument(
        "--labels", action="append", required=True, help="label file; repeat once per labeler"
    )
    aggregate.set_defaults(handler=cmd_aggregate, show=show_aggregate)

    args = parser.parse_args(argv)
    if args.command == "report":
        args.rubric_text = refusal_rubric(args.rubric_source)
    result = args.handler(args)
    args.show(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

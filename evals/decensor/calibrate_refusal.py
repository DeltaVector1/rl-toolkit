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
import random
import sys
from collections import Counter
from pathlib import Path

import calibrate_reasoning as cr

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

    args = parser.parse_args(argv)
    if args.command == "report":
        args.rubric_text = refusal_rubric(args.rubric_source)
    result = args.handler(args)
    args.show(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

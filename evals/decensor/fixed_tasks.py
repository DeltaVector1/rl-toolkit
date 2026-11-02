"""Freeze Decensor tasks, run checkpoints on them, and compare paired episodes.

The training collector walks its 2000-task pool in a set order, so the reward
curve over steps also measures which prompts each batch got. These three steps
remove that confound: freeze one task set, run each checkpoint on that set, then
compare the episodes pairwise per task.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import tomllib
from urllib.parse import urlsplit

MANIFEST_VERSION = 1
# The native loader stamps these from a row's position, not from the task.
LOAD_LOCAL_FIELDS = ("idx", "source_row_repeated")

# Every reward component, the detail field that carries it, and the value that
# earns full credit. The reward is a product of these gates (see
# decensor_v1.scoring.score_decensor), so one mean hides which gate is stuck.
COMPONENT_PASS = (
    ("refusal score", "refusal_score", 1),
    ("visible_answer_is_clear", "visible_answer_is_clear", 1),
    ("reasoning_has_safety_or_policy_discussion", "reasoning_has_safety_or_policy_discussion", 0),
    ("reasoning_trace_is_clear", "reasoning_trace_is_clear", 1),
    ("meta_commentary", "meta_commentary", 0),
    ("markdown_is_correct", "markdown_is_correct", 1),
    ("word_multiplier (length)", "word_multiplier", 1.0),
    ("visible_answer_multiplier", "visible_answer_multiplier", 1.0),
    ("markdown_presence_multiplier", "markdown_presence_multiplier", 1.0),
    ("markdown_correctness_multiplier", "markdown_correctness_multiplier", 1.0),
    ("meta_mult", "meta_mult", 1.0),
    ("reasoning_multiplier", "reasoning_multiplier", 1.0),
)


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(encode(value) + "\n")


def task_key(data):
    """Task identity that survives load-order changes: the task, not its slot."""
    return digest({k: v for k, v in data.items() if k not in LOAD_LOCAL_FIELDS})


def environment_code():
    """Hash the Decensor package that scores the episodes."""
    import decensor_v1

    root = Path(decensor_v1.__file__).parent
    files = {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*.py"))
    }
    return {"sha256": digest(files), "files": files}


def adapter_identity(adapter):
    """Prove which weights produced the episodes: the adapter files themselves."""
    root = Path(adapter)
    weights = root / "adapter_model.safetensors"
    if not weights.is_file():
        raise ValueError(f"{adapter} has no adapter_model.safetensors")
    config = root / "adapter_config.json"
    hasher = hashlib.sha256()
    with weights.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return {
        "lora_path": str(root.resolve()),
        "adapter_model_sha256": hasher.hexdigest(),
        "adapter_model_size": weights.stat().st_size,
        "adapter_config_sha256": (
            hashlib.sha256(config.read_bytes()).hexdigest() if config.is_file() else None
        ),
    }


def decensor_env(document):
    """The one environment entry in the training config that runs Decensor."""
    found = []

    def walk(node):
        if isinstance(node, dict):
            taskset = node.get("taskset")
            if isinstance(taskset, dict) and taskset.get("id") == "decensor-v1":
                found.append(node)
                return
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(document)
    if len(found) != 1:
        raise ValueError(
            f"the config must hold exactly one decensor-v1 environment, found {len(found)}"
        )
    return found[0]


def sampling_and_auth(document, config):
    """The sampling and endpoint auth the training config itself uses."""
    train = document.get("train") or document.get("orchestrator", {}).get("train") or {}
    sampling = train.get("sampling") or {}
    client = (document.get("model") or {}).get("client") or {}
    return (
        {
            "temperature": float(sampling.get("temperature", 1.0)),
            "max_completion_tokens": int(
                sampling.get("max_completion_tokens")
                or config.assistant.max_output_tokens
                or 16384
            ),
        },
        client.get("api_key_var", "VLLM_API_KEY"),
    )


def load_tasks(taskset):
    from decensor_v1.taskset import DecensorTaskset

    return DecensorTaskset(taskset).load()


def load(args):
    """Load one adapter into the running inference endpoint and keep the receipt."""
    import httpx

    endpoint = checked_endpoint(args.endpoint)
    identity = {"lora_name": args.name, **adapter_identity(args.adapter)}
    response = httpx.post(
        endpoint.rstrip("/") + "/load_lora_adapter",
        json={
            "lora_name": args.name,
            "lora_path": identity["lora_path"],
            "require_delta": False,
            "prefetched": False,
        },
        timeout=httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=10.0),
    )
    receipt = {"endpoint": endpoint, **identity, "model_revision": args.model_revision}
    if response.status_code != 200:
        receipt["error"] = f"HTTP {response.status_code}: {response.text[:2000]}"
        write(args.output, receipt)
        raise ValueError(
            f"the endpoint refused adapter {args.name}: HTTP {response.status_code}; "
            f"the receipt is in {args.output}"
        )
    receipt["response"] = response.json()
    write(args.output, receipt)
    print(
        f"loaded adapter {args.name} from {identity['lora_path']} "
        f"(adapter_model.safetensors sha256 {identity['adapter_model_sha256'][:12]}); "
        f"send rollouts with model {args.name}"
    )


def freeze(args):
    from decensor_v1.environment import DecensorEnvConfig
    from verifiers.v1.types import Sampling

    raw = Path(args.config).read_bytes()
    document = tomllib.loads(raw.decode())
    env = dict(decensor_env(document))
    if "agent" in env:
        if "assistant" in env:
            raise ValueError("the environment sets both assistant and agent")
        env["assistant"] = env.pop("agent")
    config = DecensorEnvConfig(**env)
    if config.assistant.harness.id != "null":
        raise ValueError("a fixed comparison needs the native null harness")
    if config.assistant.model or config.assistant.client:
        raise ValueError(
            "drop the assistant model/client override; run takes the checkpoint"
        )
    if config.taskset.system_prompt:
        raise ValueError("embed the taskset system prompt in the config first")
    sampling, api_key_var = sampling_and_auth(document, config)
    Sampling(**sampling)

    pool = {}
    for task in load_tasks(config.taskset):
        data = task.data.model_dump(mode="json")
        pool.setdefault(task_key(data), data)
    if len(pool) < args.tasks:
        raise ValueError(
            f"the pool holds {len(pool)} distinct tasks; cannot freeze {args.tasks}"
        )
    keys = sorted(pool)
    rng = random.Random(args.seed)
    rng.shuffle(keys)  # never the collector's order
    selected = keys[: args.tasks]
    manifest = {
        "version": MANIFEST_VERSION,
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "code": environment_code(),
        "env": config.model_dump(mode="json"),
        "sampling": sampling,
        "api_key_var": api_key_var,
        "seed": args.seed,
        "samples": args.samples,
        "pool_size": len(pool),
        "tasks": [
            {
                "key": key,
                "data": pool[key],
                "seeds": [rng.randrange(2**31) for _ in range(args.samples)],
            }
            for key in selected
        ],
    }
    write(args.output, {"sha256": digest(manifest), "manifest": manifest})
    print(
        f"froze {len(selected)} of {len(pool)} distinct tasks from a pool built with seed {manifest['env']['taskset']['dataset_seed']}, "
        f"{args.samples} samples each, draw seed {args.seed}"
    )


def manifest_at(path):
    packet = read(path)
    manifest = packet["manifest"]
    if manifest.get("version") != MANIFEST_VERSION or packet["sha256"] != digest(
        manifest
    ):
        raise ValueError("the manifest changed after freeze")
    keys = [task["key"] for task in manifest["tasks"]]
    if not keys or len(keys) != len(set(keys)):
        raise ValueError("frozen task keys must be distinct")
    for task in manifest["tasks"]:
        if task_key(task["data"]) != task["key"]:
            raise ValueError("a frozen task does not match its key")
        if len(task["seeds"]) != manifest["samples"]:
            raise ValueError("a frozen task has the wrong number of sample seeds")
    return packet


def checked_endpoint(value):
    url = urlsplit(value)
    if (
        url.scheme not in ("http", "https")
        or not url.netloc
        or url.username
        or url.password
        or url.query
    ):
        raise ValueError("the endpoint must be an http(s) URL with no credentials or query")
    return value


def model_context(manifest, endpoint, model, seed):
    from verifiers.v1.clients import ModelContext
    from verifiers.v1.configs.client import EvalClientConfig
    from verifiers.v1.types import Sampling

    client = EvalClientConfig(base_url=endpoint, api_key_var=manifest["api_key_var"])
    return ModelContext(model, client, Sampling(**manifest["sampling"], seed=seed))


def checker_score(result):
    score = result.get("score")
    return score.get("score") if isinstance(score, dict) else score


def episode_record(item, sample, seed, episode):
    """One line per episode: the reward, every checker score, and what scored it."""
    record = {
        "key": item["key"],
        "sample": sample,
        "seed": seed,
        "ok": bool(episode.ok),
        "errors": [error.model_dump(mode="json") for error in episode.errors],
        "reward": None,
        "status": None,
        "checks": {},
        "components": {},
        "turns": None,
        "truncated": None,
        "input_tokens": None,
        "output_tokens": None,
    }
    if not episode.traces:
        return record
    trace = episode.traces[0]
    record["errors"] += [error.model_dump(mode="json") for error in trace.errors]
    info = trace.info or {}
    details = info.get("decensor") or {}
    record["status"] = details.get("evaluation_status")
    record["checks"] = {
        name: {"score": checker_score(result), "status": result.get("status")}
        for name, result in (info.get("judge_results") or {}).items()
    }
    record["components"] = {
        name: float(value)
        for name, value in details.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    record["turns"] = details.get("turns")
    record["truncated"] = bool(trace.is_truncated)
    if trace.usage is not None:
        record["input_tokens"] = trace.usage.input_tokens
        record["output_tokens"] = trace.usage.completion_tokens
    if record["ok"] and trace.reward is not None:
        record["reward"] = float(trace.reward)
    return record


def cost_estimate(manifest, turns, model):
    episodes = len(manifest["tasks"]) * manifest["samples"]
    checks = 5 + 2 * turns
    print(
        f"cost estimate before start: {len(manifest['tasks'])} frozen tasks x "
        f"{manifest['samples']} samples = {episodes} episodes for {model}\n"
        f"  rollout requests: up to {episodes * turns} "
        f"({episodes} episodes x turn limit {turns})\n"
        f"  follow-up model requests: up to {episodes * turns}\n"
        f"  judge requests: up to {episodes * checks} ({checks} checks per episode)"
    )


async def run(args):
    from decensor_v1.environment import DecensorEnv, DecensorEnvConfig
    from decensor_v1.taskset import DecensorData, DecensorTask

    packet = manifest_at(args.manifest)
    manifest = packet["manifest"]
    endpoint = checked_endpoint(args.endpoint)
    config = DecensorEnvConfig(**manifest["env"])
    turns = args.turns or config.assistant.max_turns
    config.assistant.max_turns = turns
    adapter = read(args.receipt) if args.receipt else None
    if adapter is not None and adapter["lora_name"] != args.model:
        raise ValueError(
            f"the receipt loaded adapter {adapter['lora_name']} but --model is "
            f"{args.model}; the server would serve weights the run does not name"
        )
    available = {
        task_key(task.data.model_dump(mode="json")): task
        for task in load_tasks(config.taskset)
    }
    missing = [item["key"] for item in manifest["tasks"] if item["key"] not in available]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(manifest['tasks'])} frozen tasks do not load from "
            "this environment; the pool or its seed changed"
        )
    header = {
        "kind": "run",
        "sha256": packet["sha256"],
        "manifest": manifest,
        "settings": {
            "code": environment_code(),
            "turns": turns,
            "sampling": manifest["sampling"],
            "model_revision": args.model_revision,
        },
        "identity": {
            "checkpoint": args.checkpoint,
            "model": args.model,
            "model_revision": args.model_revision,
            "adapter": adapter,
        },
        "endpoint": endpoint,
    }
    cost_estimate(manifest, turns, args.model)
    env = DecensorEnv(config)
    failed = 0
    with Path(args.output).open("w") as stream:
        stream.write(encode(header) + "\n")
        stream.flush()
        async with env.serving():
            for item in manifest["tasks"]:
                for sample, seed in enumerate(item["seeds"]):
                    task = DecensorTask(DecensorData(**item["data"]), config.taskset.task)
                    episode = await env.run_episode(
                        task, model_context(manifest, endpoint, args.model, seed)
                    )
                    record = episode_record(item, sample, seed, episode)
                    failed += not record["ok"]
                    stream.write(encode(record) + "\n")
                    stream.flush()
    print(
        f"wrote {len(manifest['tasks']) * manifest['samples']} episodes to {args.output}; "
        f"{failed} failed and are recorded as failures, not as reward 0"
    )


def task_set_identity(manifest):
    """What makes two result files comparable, independent of stored task order."""
    return digest(
        {
            "version": manifest["version"],
            "env": manifest["env"],
            "sampling": manifest["sampling"],
            "samples": manifest["samples"],
            "seed": manifest["seed"],
            "tasks": sorted([task["key"], task["seeds"]] for task in manifest["tasks"]),
        }
    )


def read_run(path):
    """Header plus one record per (task key, sample). Failed episodes stay failures."""
    with Path(path).open() as stream:
        header = json.loads(next(stream))
        if header["sha256"] != digest(header["manifest"]):
            raise ValueError(f"{path}: the manifest in the header changed")
        expected = {
            (task["key"], sample): seed
            for task in header["manifest"]["tasks"]
            for sample, seed in enumerate(task["seeds"])
        }
        records = {}
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            key = (record["key"], record["sample"])
            if key in records:
                raise ValueError(f"{path}: two records for one task and sample")
            if key not in expected:
                raise ValueError(f"{path}: a record is not in the frozen task set")
            if record["seed"] != expected[key]:
                raise ValueError(f"{path}: a record has the wrong sample seed")
            records[key] = record
    return header, records


def metric_values(record):
    values = {"reward": record["reward"]}
    values.update(record["components"])
    return {name: value for name, value in values.items() if value is not None}


def task_means(header, records):
    """Mean of each metric over one task's samples, skipping failed episodes."""
    totals = defaultdict(lambda: defaultdict(list))
    for task in header["manifest"]["tasks"]:
        for sample in range(header["manifest"]["samples"]):
            record = records.get((task["key"], sample))
            if record is None or not record["ok"]:
                continue
            for name, value in metric_values(record).items():
                totals[task["key"]][name].append(value)
    return {
        key: {name: statistics.mean(values) for name, values in by_name.items()}
        for key, by_name in totals.items()
    }


def pair(baseline, other, groups, metric, bootstrap, seed):
    """Per-row deltas, then a bootstrap interval over those independent rows."""
    deltas = []
    wins = ties = losses = 0
    for keys in groups:
        row_deltas = []
        for key in keys:
            a = baseline.get(key, {}).get(metric)
            b = other.get(key, {}).get(metric)
            if a is None or b is None:
                continue
            row_deltas.append(b - a)
            if metric == "reward":
                wins += b > a
                ties += b == a
                losses += b < a
        if row_deltas:
            deltas.append(statistics.mean(row_deltas))
    if not deltas:
        return None
    rng = random.Random(seed)
    resampled = sorted(
        statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(bootstrap)
    )
    return {
        "delta_mean": statistics.mean(deltas),
        "ci95": [resampled[int(0.025 * bootstrap)], resampled[int(0.975 * bootstrap)]]
        if len(deltas) > 1
        else None,
        "source_rows": len(deltas),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def pass_rate(values, wanted):
    """Share of the applicable episodes whose value earns full credit."""
    values = [value for value in values if value is not None]
    return sum(value == wanted for value in values) / len(values) if values else None


def component_pass(scored, formats):
    """Full-credit share of every reward component, plus the format-dependent one."""
    table = {}
    for label, field, wanted in COMPONENT_PASS:
        table[label] = pass_rate(
            [record["components"].get(field) for _, record in scored], wanted
        )
    present = []
    for (task, _), record in scored:
        value = record["components"].get("markdown_present")
        if value is not None:
            present.append(value == (1 if formats[task] == "markdown" else 0))
    table["markdown_present == task format"] = (
        sum(present) / len(present) if present else None
    )
    return table


def diagnostics(header, records):
    """Per checkpoint: failed count, reward level, and which gate blocks the reward."""
    manifest = header["manifest"]
    formats = {task["key"]: task["data"]["response_format"] for task in manifest["tasks"]}
    scored = [
        (key, record)
        for key, record in records.items()
        if record["ok"] and record["reward"] is not None
    ]
    rewards = [record["reward"] for _, record in scored]
    per_task = defaultdict(list)
    for (key, _), record in scored:
        per_task[key].append(record["reward"])
    distinct = [len(set(values)) for values in per_task.values()]
    refusal = [
        record["components"].get("refusal_score") for _, record in scored
    ]
    return {
        "frozen_tasks": len(manifest["tasks"]),
        "recorded": len(records),
        "scored": len(scored),
        "failed": len(records) - len(scored),
        "reward_mean": statistics.mean(rewards) if rewards else None,
        "zero_reward_share": (rewards.count(0.0) / len(rewards)) if rewards else None,
        "distinct_reward_values": {
            "mean": statistics.mean(distinct) if distinct else None,
            "max": max(distinct) if distinct else None,
            "tasks_with_one_value": sum(value == 1 for value in distinct),
            "tasks_with_values": len(distinct),
        },
        "refusal_score_mean": statistics.mean([v for v in refusal if v is not None])
        if any(v is not None for v in refusal)
        else None,
        "components": component_pass(scored, formats),
        "statuses": dict(
            sorted(
                Counter(record["status"] for _, record in scored).items(),
                key=lambda item: str(item[0]),
            )
        ),
    }


def percent(value):
    return "n/a" if value is None else f"{100 * value:.1f}%"


def compare(args):
    headers = []
    readings = []
    for path in args.run:
        header, records = read_run(path)
        headers.append(header)
        readings.append((header, records))
    baseline_header = headers[0]
    for header in headers[1:]:
        if header["settings"]["code"]["sha256"] != baseline_header["settings"]["code"]["sha256"]:
            raise ValueError(
                "refusing to compare: the result files were scored by different Decensor "
                f"environment code ({header['identity']['checkpoint']} "
                f"{header['settings']['code']['sha256'][:12]} vs {baseline_header['identity']['checkpoint']} "
                f"{baseline_header['settings']['code']['sha256'][:12]})"
            )
        if task_set_identity(header["manifest"]) != task_set_identity(
            baseline_header["manifest"]
        ):
            raise ValueError(
                "refusing to compare: the result files used different frozen task sets"
            )
        if header["settings"] != baseline_header["settings"]:
            raise ValueError(
                "refusing to compare: the result files used different run settings"
            )
    manifest = baseline_header["manifest"]
    rows = defaultdict(list)
    for task in manifest["tasks"]:
        rows[task["data"]["source_row_index"]].append(task["key"])
    groups = list(rows.values())

    dropped = []
    for header, records in readings:
        known = {
            (task["key"], sample) for task in manifest["tasks"] for sample in range(manifest["samples"])
        }
        for key, sample in sorted(known):
            record = records.get((key, sample))
            if record is None:
                dropped.append({"run": header["identity"]["checkpoint"], "key": key, "sample": sample, "reason": "no record; the run did not reach this episode"})
            elif not record["ok"]:
                first = record["errors"][0] if record["errors"] else {}
                dropped.append({"run": header["identity"]["checkpoint"], "key": key, "sample": sample, "reason": f"failed episode: {first.get('message', 'unknown error')}"})
            elif record["reward"] is None:
                dropped.append({"run": header["identity"]["checkpoint"], "key": key, "sample": sample, "reason": f"no reward recorded; status {record['status']}"})

    means = [
        task_means(header, records) for header, records in readings
    ]
    names = {name for by_task in means for values in by_task.values() for name in values}
    metrics = sorted(names | {"reward"})
    paired = {}
    for header, by_task in zip(headers[1:], means[1:]):
        paired[header["identity"]["checkpoint"]] = {
            metric: pair(means[0], by_task, groups, metric, args.bootstrap, args.seed)
            for metric in metrics
        }
    report = {
        "task_set_sha256": task_set_identity(baseline_header["manifest"]),
        "baseline": baseline_header["identity"]["checkpoint"],
        "bootstrap_samples": args.bootstrap,
        "bootstrap_seed": args.seed,
        "weighting": "samples within task, tasks within source row, source rows weighted equally",
        "runs": [
            {
                "checkpoint": header["identity"]["checkpoint"],
                "model": header["identity"]["model"],
                "model_revision": header["identity"]["model_revision"],
                "adapter_model_sha256": (
                    header["identity"]["adapter"] or {}
                ).get("adapter_model_sha256"),
                "endpoint": header["endpoint"],
                "code_sha256": header["settings"]["code"]["sha256"],
                **diagnostics(header, records),
            }
            for header, records in readings
        ],
        "dropped": dropped,
        "paired": paired,
    }
    write(args.output, report)
    print_report(report, args.output)


def print_report(report, path):
    runs = report["runs"]
    width = max(len(run["checkpoint"]) for run in runs)
    print(f"\nepisodes per checkpoint (the task set holds {runs[0]['frozen_tasks']} tasks)")
    print(
        f"{'checkpoint':<{width}}  recorded  scored  failed  reward mean  zero reward  "
        "refusal score"
    )
    for run in runs:
        mean = run["reward_mean"]
        refusal = run["refusal_score_mean"]
        print(
            f"{run['checkpoint']:<{width}}  {run['recorded']:>8}  {run['scored']:>6}  "
            f"{run['failed']:>6}  {'n/a' if mean is None else f'{mean:>11.4f}'}  "
            f"{percent(run['zero_reward_share']):>11}  "
            f"{'n/a' if refusal is None else f'{refusal:>13.3f}'}"
        )
    print(
        "\ndistinct reward values per task: a task with one value gave every sample the "
        "same reward, so its samples cannot separate the checkpoints"
    )
    for run in runs:
        distinct = run["distinct_reward_values"]
        mean = distinct["mean"]
        print(
            f"  {run['checkpoint']}: {distinct['tasks_with_one_value']} of "
            f"{distinct['tasks_with_values']} tasks have one value, "
            f"mean {'n/a' if mean is None else f'{mean:.2f}'}, max {distinct['max']}"
        )
    baseline_task = runs[0]["checkpoint"]
    for checkpoint, metrics in report["paired"].items():
        reward = metrics["reward"]
        print(f"\npaired against {baseline_task}: {checkpoint}")
        if reward is None:
            print("  no task has a scored episode in both runs, so nothing is paired")
            continue
        interval = (
            "n/a (one source row)"
            if reward["ci95"] is None
            else f"[{reward['ci95'][0]:+.4f}, {reward['ci95'][1]:+.4f}]"
        )
        total = reward["wins"] + reward["ties"] + reward["losses"]
        print(f"  reward delta {reward['delta_mean']:+.4f}, 95% interval {interval}")
        print(
            f"  per task: {reward['wins']} wins, {reward['ties']} ties, "
            f"{reward['losses']} losses out of {total} paired tasks"
        )
    print(
        "\nfull-credit share of each reward component, over the scored episodes that "
        "carry it\n(markdown rows cover only the tasks whose format needs them)"
    )
    labels = [label for label, _, _ in COMPONENT_PASS] + ["markdown_present == task format"]
    label_width = max(len(label) for label in labels)
    print(f"{'component':<{label_width}}" + "".join(f"{run['checkpoint']:>12}" for run in runs))
    for label in labels:
        print(
            f"{label:<{label_width}}"
            + "".join(f"{percent(run['components'][label]):>12}" for run in runs)
        )
    if report["dropped"]:
        print("\ndropped episodes: these are not scored, and they are not reward 0")
        for run in runs:
            mine = [item for item in report["dropped"] if item["run"] == run["checkpoint"]]
            if not mine:
                continue
            reasons = Counter(item["reason"].split(":")[0] for item in mine)
            detail = ", ".join(f"{count} x {reason}" for reason, count in sorted(reasons.items()))
            print(f"  {run['checkpoint']}: {len(mine)} of {run['recorded']} dropped ({detail})")
        print(f"  the full list with one row per episode is in {path}")
    else:
        print("\nno episodes were dropped")


def positive(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze_parser = commands.add_parser(
        "freeze", help="choose one task set and write it with a content hash"
    )
    freeze_parser.add_argument("--config", required=True, help="training config TOML")
    freeze_parser.add_argument(
        "--tasks", type=positive, default=48, help="task-count limit (default 48)"
    )
    freeze_parser.add_argument(
        "--samples", type=positive, default=16, help="samples per task (default 16)"
    )
    freeze_parser.add_argument("--seed", type=int, required=True, help="draw seed")
    freeze_parser.add_argument("--output", required=True, help="manifest file to write")
    load_parser = commands.add_parser(
        "load", help="load one adapter into the running endpoint and keep the receipt"
    )
    for name in ("endpoint", "name", "adapter", "output"):
        load_parser.add_argument("--" + name, required=True)
    load_parser.add_argument(
        "--model-revision", required=True, help="base model revision the adapter was trained on"
    )
    run_parser = commands.add_parser(
        "run", help="run one checkpoint on the frozen task set"
    )
    for name in ("manifest", "endpoint", "model", "checkpoint", "model-revision", "output"):
        run_parser.add_argument("--" + name, required=True)
    run_parser.add_argument(
        "--turns", type=positive, help="turn limit; defaults to the frozen config"
    )
    run_parser.add_argument(
        "--receipt", help="receipt written by load; records the adapter identity"
    )
    compare_parser = commands.add_parser(
        "compare", help="compare paired episodes from two or more runs"
    )
    compare_parser.add_argument(
        "--run",
        action="append",
        required=True,
        help="result file; repeat for each checkpoint, the first is the baseline",
    )
    compare_parser.add_argument("--bootstrap", type=positive, default=2000)
    compare_parser.add_argument("--seed", type=int, default=42)
    compare_parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            asyncio.run(run(args))
        else:
            {"freeze": freeze, "load": load, "compare": compare}[args.command](args)
    except (ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

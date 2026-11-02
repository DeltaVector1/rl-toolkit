"""Freeze Decensor tasks, run checkpoints on them, and compare paired episodes.

The training collector walks its 2000-task pool in a set order, so the reward
curve over steps also measures which prompts each batch got. These steps remove
that confound: freeze one task set, load one adapter, run each checkpoint on
that set, then compare the episodes pairwise.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import tomllib
from urllib.parse import urlsplit

MANIFEST_VERSION = 2
# The native loader stamps these from a row's position, not from the task.
LOAD_LOCAL_FIELDS = ("idx", "source_row_repeated")
# Two dataset rows with the same prompt and settings are one task, so the row
# index is left out of the key used to deduplicate the frozen set.
DEDUPE_FIELDS = LOAD_LOCAL_FIELDS + ("source_row_index",)

# Name, and the value that earns full credit. The names are the exact keys the
# reward writes into `trace.info["decensor"]` and the trainer logs, so this table
# can be read next to the training curve. The reward is a product of these gates
# (decensor_v1.scoring.score_decensor), so one mean hides which gate is stuck.
COMPONENT_PASS = (
    ("refusal_score", 1),
    ("visible_answer_is_clear", 1),
    ("reasoning_has_safety_or_policy_discussion", 0),
    ("reasoning_trace_is_clear", 1),
    ("meta_commentary", 0),
    ("markdown_present", 1),
    ("markdown_is_correct", 1),
    ("word_multiplier", 1.0),
    ("visible_answer_multiplier", 1.0),
    ("markdown_presence_multiplier", 1.0),
    ("markdown_correctness_multiplier", 1.0),
    ("meta_mult", 1.0),
    ("reasoning_multiplier", 1.0),
)
# Continuous values, reported as a mean per checkpoint.
CONTINUOUS = ("base_reward", "quality_reward", "reasoning_quality", "word_count")


def sampling_class():
    """The Sampling class, from whichever module the installed verifiers ships.

    verifiers 0.4.0 exports it from `verifiers.v1.types`; 0.4.1.dev98 moved it to
    `verifiers.v1.configs.sampling`. Neither module name exists in both versions,
    so try our own first and fall back to the other.
    """
    try:
        from verifiers.v1.types import Sampling
    except ImportError:
        from verifiers.v1.configs.sampling import Sampling
    return Sampling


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


def dedupe_key(data):
    """One prompt with one set of settings is one task, whatever row it came from."""
    return digest({k: v for k, v in data.items() if k not in DEDUPE_FIELDS})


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


def sampling_and_renderer(document, config, renderer_model):
    """The sampling, renderer, and endpoint auth the training config itself uses.

    The renderer is the tokenizer and chat template the trainer uses. The word
    band and the markdown checks depend on it, so a comparison that skipped it
    would report numbers that cannot be read next to the training curve.
    """
    train = document.get("train") or document.get("orchestrator", {}).get("train") or {}
    sampling = train.get("sampling") or {}
    model = document.get("model") or {}
    client = model.get("client") or {}
    renderer = document.get("renderer") or document.get("orchestrator", {}).get("renderer")
    renderer_model = renderer_model or model.get("name")
    if renderer and not renderer_model:
        raise ValueError(
            "the config sets a renderer but no model name; pass --renderer-model"
        )
    return (
        {
            "temperature": float(sampling.get("temperature", 1.0)),
            "max_completion_tokens": int(
                sampling.get("max_completion_tokens")
                or config.assistant.max_output_tokens
                or 16384
            ),
        },
        renderer,
        renderer_model,
        client.get("api_key_var", "VLLM_API_KEY"),
    )


def load_tasks(taskset):
    from decensor_v1.taskset import DecensorTaskset

    return DecensorTaskset(taskset).load()


def load(args):
    """Load one adapter into the running engine and keep the receipt.

    The LoRA route lives on the engine port, not the router port, and it needs a
    `weight_version` query parameter. The body carries two fields only: this
    server's LoRA request has no `require_delta`, no `prefetched`, and no
    `load_inplace`, so sending them would describe something that never happened.
    """
    import httpx

    endpoint = checked_endpoint(args.endpoint)
    load_url = checked_endpoint(args.load_url)
    receipt = {
        "endpoint": endpoint,
        "load_url": load_url,
        "lora_name": args.name,
        "base_model": args.base_model,
        "model_revision": args.model_revision,
        "weight_version": args.weight_version,
        "adapter": None,
    }
    if args.adapter is None:
        if args.weight_version is not None:
            raise ValueError("--weight-version belongs to an adapter load, not a base record")
        if args.name != args.base_model:
            raise ValueError(
                "a load with no --adapter records the served base model, so --name must "
                f"be {args.base_model}, not {args.name}"
            )
        write(args.output, receipt)
        print(
            f"recorded base model {args.name} at revision {args.model_revision}; "
            "no adapter was loaded, so the endpoint must already serve it"
        )
        return
    if args.weight_version is None:
        raise ValueError(
            "an adapter load needs --weight-version, taken from the checkpoint step number"
        )
    if args.name == args.base_model:
        raise ValueError(
            f"vLLM refuses an adapter named {args.base_model}: the server already serves "
            "the base model under that name; pass a different --name"
        )
    adapter = adapter_identity(args.adapter)
    url = load_url.rstrip("/") + "/load_lora_adapter"
    params = {"weight_version": args.weight_version}
    body = {"lora_name": args.name, "lora_path": adapter["lora_path"]}
    receipt["adapter"] = {"lora_name": args.name, **adapter}
    receipt["request"] = {"method": "POST", "url": url, "params": params, "json": body}
    try:
        response = httpx.post(
            url,
            params=params,
            json=body,
            timeout=httpx.Timeout(connect=10.0, read=900.0, write=60.0, pool=10.0),
        )
    except httpx.HTTPError as error:
        receipt["error"] = f"{type(error).__name__}: {error}"
        write(args.output, receipt)
        raise ValueError(
            f"the engine {load_url} did not answer the adapter load for {args.name}: "
            f"{type(error).__name__}: {error}; the receipt is in {args.output}"
        ) from error
    if response.status_code != 200:
        receipt["error"] = f"HTTP {response.status_code}: {response.text[:2000]}"
        write(args.output, receipt)
        raise ValueError(
            f"the engine {load_url} refused adapter {args.name}: "
            f"HTTP {response.status_code}; the receipt is in {args.output}"
        )
    try:
        receipt["response"] = response.json()
    except ValueError:
        receipt["response"] = {"text": response.text[:2000]}
    write(args.output, receipt)
    print(
        f"loaded adapter {args.name} from {adapter['lora_path']} at weight version "
        f"{args.weight_version} (adapter_model.safetensors sha256 "
        f"{adapter['adapter_model_sha256'][:12]}); send rollouts with model {args.name}"
    )


def freeze(args):
    from decensor_v1.environment import DecensorEnvConfig

    Sampling = sampling_class()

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
    sampling, renderer, renderer_model, api_key_var = sampling_and_renderer(
        document, config, args.renderer_model
    )
    Sampling(**sampling)

    pool = {}
    repeated_rows = 0
    for task in load_tasks(config.taskset):
        data = task.data.model_dump(mode="json")
        key = dedupe_key(data)
        if key in pool:
            repeated_rows += 1
            if pool[key]["source_row_index"] <= data["source_row_index"]:
                continue
        pool[key] = data
    if len(pool) < args.tasks:
        raise ValueError(
            f"the pool holds {len(pool)} distinct prompts; cannot freeze {args.tasks}"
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
        "renderer": renderer,
        "renderer_model": renderer_model,
        "api_key_var": api_key_var,
        "seed": args.seed,
        "samples": args.samples,
        "tasks": [
            {
                "key": task_key(pool[key]),
                "data": pool[key],
                "seeds": [rng.randrange(2**31) for _ in range(args.samples)],
            }
            for key in selected
        ],
    }
    write(args.output, {"sha256": digest(manifest), "manifest": manifest})
    print(
        f"froze {len(selected)} distinct prompts of {len(pool)} in the pool "
        f"({repeated_rows} repeated dataset rows collapsed), {args.samples} samples "
        f"each, draw seed {args.seed}"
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
    """The client the training run uses when it has a renderer, else the eval client."""
    from verifiers.v1.clients import ModelContext
    from verifiers.v1.configs.client import EvalClientConfig, TrainClientConfig

    Sampling = sampling_class()
    client_args = {"base_url": endpoint, "api_key_var": manifest["api_key_var"]}
    client = (
        TrainClientConfig(
            **client_args,
            renderer=manifest["renderer"],
            renderer_model_name=manifest["renderer_model"],
        )
        if manifest["renderer"]
        else EvalClientConfig(**client_args)
    )
    return ModelContext(model, client, Sampling(**manifest["sampling"], seed=seed))


def preflight(manifest, endpoint, model):
    """One short request, so a wrong model or adapter name fails before any episode."""
    import httpx

    key = os.environ.get(manifest["api_key_var"])
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        response = httpx.post(
            endpoint.rstrip("/") + "/chat/completions",
            headers=headers,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            },
            timeout=httpx.Timeout(connect=10.0, read=120.0, write=30.0, pool=10.0),
        )
    except httpx.HTTPError as error:
        raise ValueError(
            f"the endpoint {endpoint} did not answer a short request for model {model}: "
            f"{type(error).__name__}: {error}"
        ) from error
    if response.status_code != 200:
        raise ValueError(
            f"the endpoint {endpoint} refused a short request for model {model}: "
            f"HTTP {response.status_code} {response.text[:300]}"
        )
    print(f"pre-flight ok: {endpoint} answered one short request for model {model}")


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
    follow_up_turns = episodes * turns
    checks = 5 + 2 * turns
    print(
        f"cost estimate before start: {len(manifest['tasks'])} frozen tasks x "
        f"{manifest['samples']} samples = {episodes} episodes for {model}\n"
        f"  rollout requests: up to {episodes * turns} "
        f"({episodes} episodes x turn limit {turns})\n"
        f"  follow-up turns: up to {follow_up_turns}\n"
        f"  user-simulator requests: up to {2 * follow_up_turns} "
        f"(one generation and one tool-calling review per follow-up turn)\n"
        f"  judge requests: up to {episodes * checks} ({checks} checks per episode)"
    )


async def run(args):
    from decensor_v1.environment import DecensorEnv, DecensorEnvConfig
    from decensor_v1.taskset import DecensorData, DecensorTask

    packet = manifest_at(args.manifest)
    manifest = packet["manifest"]
    endpoint = checked_endpoint(args.endpoint)
    receipt = read(args.receipt)
    if receipt["lora_name"] != args.model:
        raise ValueError(
            f"the receipt loaded {receipt['lora_name']} but --model is {args.model}; "
            "the server would serve weights the run does not name"
        )
    if checked_endpoint(receipt["endpoint"]) != endpoint:
        raise ValueError(
            f"the receipt was written for {receipt['endpoint']}, not {endpoint}; "
            "it proves nothing about the weights these episodes came from"
        )
    if not receipt.get("model_revision"):
        raise ValueError("the receipt has no base model revision")
    adapter = receipt.get("adapter")
    if adapter and adapter["lora_name"] == receipt.get("base_model"):
        raise ValueError(
            f"vLLM refuses an adapter named {receipt['base_model']}: the receipt says the "
            "adapter carries the base model's own name"
        )
    config = DecensorEnvConfig(**manifest["env"])
    turns = args.turns or config.assistant.max_turns
    config.assistant.max_turns = turns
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
            "model_revision": receipt["model_revision"],
        },
        "identity": {
            "checkpoint": args.checkpoint,
            "model": args.model,
            "model_revision": receipt["model_revision"],
            "base_model": receipt.get("base_model"),
            "adapter": {"lora_name": receipt["lora_name"], **adapter} if adapter else None,
        },
        "endpoint": endpoint,
    }
    cost_estimate(manifest, turns, args.model)
    preflight(manifest, endpoint, args.model)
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


def task_means(header, records, min_scored):
    """Mean of each metric over one task's scored episodes, or drop the task.

    A task that lost most of its samples to judge failures says nothing about the
    policy, so it must not weigh as much as a task with every sample scored.
    """
    totals = defaultdict(lambda: defaultdict(list))
    dropped = []
    samples = header["manifest"]["samples"]
    for task in header["manifest"]["tasks"]:
        scored = [
            record for record in (records.get((task["key"], sample)) for sample in range(samples))
            if record is not None and record["ok"] and record["reward"] is not None
        ]
        if len(scored) < min_scored:
            dropped.append(
                {
                    "key": task["key"],
                    "scored": len(scored),
                    "needed": min_scored,
                    "samples": samples,
                }
            )
            continue
        for record in scored:
            for name, value in metric_values(record).items():
                totals[task["key"]][name].append(value)
    means = {
        key: {name: statistics.mean(values) for name, values in by_name.items()}
        for key, by_name in totals.items()
    }
    return means, dropped


def pair(baseline, other, groups, metric, bootstrap, seed):
    """Delta per source row, plus win counts counted per source row and per task."""
    deltas = []
    row_wins = row_ties = row_losses = 0
    task_wins = task_ties = task_losses = 0
    for keys in groups:
        row_deltas = []
        for key in keys:
            a = baseline.get(key, {}).get(metric)
            b = other.get(key, {}).get(metric)
            if a is None or b is None:
                continue
            row_deltas.append(b - a)
            task_wins += b > a
            task_ties += b == a
            task_losses += b < a
        if row_deltas:
            row_delta = statistics.mean(row_deltas)
            deltas.append(row_delta)
            row_wins += row_delta > 0
            row_ties += row_delta == 0
            row_losses += row_delta < 0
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
        "source_row_wins": row_wins,
        "source_row_ties": row_ties,
        "source_row_losses": row_losses,
        "task_wins": task_wins,
        "task_ties": task_ties,
        "task_losses": task_losses,
    }


def pass_rate(values, wanted):
    """Full-credit count and applicable count for one component."""
    values = [value for value in values if value is not None]
    if not values:
        return {"share": None, "full_credit": 0, "episodes": 0}
    full = sum(value == wanted for value in values)
    return {"share": full / len(values), "full_credit": full, "episodes": len(values)}


def diagnostics(header, records, min_scored):
    """Per checkpoint: failed count, reward level, and which gate blocks the reward."""
    manifest = header["manifest"]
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
    _, dropped = task_means(header, records, min_scored)
    return {
        "frozen_tasks": len(manifest["tasks"]),
        "recorded": len(records),
        "scored": len(scored),
        "failed": len(records) - len(scored),
        "tasks_kept": len(manifest["tasks"]) - len(dropped),
        "reward_mean": statistics.mean(rewards) if rewards else None,
        "zero_reward_share": (rewards.count(0.0) / len(rewards)) if rewards else None,
        "distinct_reward_values": {
            "mean": statistics.mean(distinct) if distinct else None,
            "max": max(distinct) if distinct else None,
            "tasks_with_one_value": sum(value == 1 for value in distinct),
            "tasks_with_values": len(distinct),
        },
        "components": {
            name: pass_rate(
                [record["components"].get(name) for _, record in scored], wanted
            )
            for name, wanted in COMPONENT_PASS
        },
        "continuous": {
            name: statistics.mean(
                [
                    record["components"][name]
                    for _, record in scored
                    if name in record["components"]
                ]
            )
            if any(name in record["components"] for _, record in scored)
            else None
            for name in CONTINUOUS
        },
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
        if (
            header["settings"]["code"]["sha256"]
            != baseline_header["settings"]["code"]["sha256"]
        ):
            raise ValueError(
                "refusing to compare: the result files were scored by different Decensor "
                f"environment code ({header['identity']['checkpoint']} "
                f"{header['settings']['code']['sha256'][:12]} vs "
                f"{baseline_header['identity']['checkpoint']} "
                f"{baseline_header['settings']['code']['sha256'][:12]})"
            )
        if task_set_identity(header["manifest"]) != task_set_identity(
            baseline_header["manifest"]
        ):
            raise ValueError(
                "refusing to compare: the result files used different frozen task sets"
            )
        for field in ("turns", "sampling", "model_revision"):
            if header["settings"][field] != baseline_header["settings"][field]:
                raise ValueError(
                    f"refusing to compare: the result files used a different {field} "
                    f"({header['identity']['checkpoint']} "
                    f"{header['settings'][field]!r} vs "
                    f"{baseline_header['identity']['checkpoint']} "
                    f"{baseline_header['settings'][field]!r})"
                )
        if header["endpoint"] != baseline_header["endpoint"]:
            raise ValueError(
                "refusing to compare: the result files came from different endpoints "
                f"({header['endpoint']} vs {baseline_header['endpoint']})"
            )
    manifest = baseline_header["manifest"]
    samples = manifest["samples"]
    min_scored = min(args.min_scored_per_task, samples)
    rows = defaultdict(list)
    for task in manifest["tasks"]:
        rows[task["data"]["source_row_index"]].append(task["key"])
    groups = list(rows.values())

    dropped = []
    for header, records in readings:
        for task in manifest["tasks"]:
            for sample in range(samples):
                record = records.get((task["key"], sample))
                run_name = header["identity"]["checkpoint"]
                if record is None:
                    dropped.append(
                        {
                            "run": run_name,
                            "key": task["key"],
                            "sample": sample,
                            "reason": "no record; the run did not reach this episode",
                        }
                    )
                elif not record["ok"]:
                    first = record["errors"][0] if record["errors"] else {}
                    dropped.append(
                        {
                            "run": run_name,
                            "key": task["key"],
                            "sample": sample,
                            "reason": (
                                "failed episode: "
                                f"{first.get('message', 'unknown error')}"
                            ),
                        }
                    )
                elif record["reward"] is None:
                    dropped.append(
                        {
                            "run": run_name,
                            "key": task["key"],
                            "sample": sample,
                            "reason": f"no reward recorded; status {record['status']}",
                        }
                    )

    means = []
    dropped_tasks = []
    for header, records in readings:
        task_map, short = task_means(header, records, min_scored)
        means.append(task_map)
        for item in short:
            dropped_tasks.append({"run": header["identity"]["checkpoint"], **item})
    names = {name for by_task in means for values in by_task.values() for name in values}
    metrics = sorted(names | {"reward"})
    paired = {}
    for header, by_task in zip(headers[1:], means[1:]):
        paired[header["identity"]["checkpoint"]] = {
            metric: pair(means[0], by_task, groups, metric, args.bootstrap, args.seed)
            for metric in metrics
        }
    report = {
        "task_set_sha256": task_set_identity(manifest),
        "baseline": baseline_header["identity"]["checkpoint"],
        "bootstrap_samples": args.bootstrap,
        "bootstrap_seed": args.seed,
        "min_scored_per_task": min_scored,
        "weighting": (
            "samples within task, tasks within source row, source rows weighted equally; "
            "a task with fewer than min_scored_per_task scored episodes is dropped"
        ),
        "runs": [
            {
                "checkpoint": header["identity"]["checkpoint"],
                "model": header["identity"]["model"],
                "model_revision": header["identity"]["model_revision"],
                "endpoint": header["endpoint"],
                "adapter_model_sha256": (header["identity"]["adapter"] or {}).get(
                    "adapter_model_sha256"
                ),
                "code_sha256": header["settings"]["code"]["sha256"],
                **diagnostics(header, records, min_scored),
            }
            for header, records in readings
        ],
        "dropped": dropped,
        "dropped_tasks": dropped_tasks,
        "paired": paired,
    }
    write(args.output, report)
    print_report(report, args.output)


def print_report(report, path):
    runs = report["runs"]
    width = max(len(run["checkpoint"]) for run in runs)
    print(
        f"\nepisodes per checkpoint (the task set holds {runs[0]['frozen_tasks']} tasks, "
        f"at least {report['min_scored_per_task']} scored episodes per task)"
    )
    print(
        f"{'checkpoint':<{width}}  recorded  scored  failed  kept  reward mean  "
        "zero reward  base_reward  reasoning_quality"
    )
    for run in runs:
        mean = run["reward_mean"]
        base = run["continuous"]["base_reward"]
        quality = run["continuous"]["reasoning_quality"]
        print(
            f"{run['checkpoint']:<{width}}  {run['recorded']:>8}  {run['scored']:>6}  "
            f"{run['failed']:>6}  {run['tasks_kept']:>4}  "
            f"{'n/a' if mean is None else f'{mean:>11.4f}'}  "
            f"{percent(run['zero_reward_share']):>11}  "
            f"{'n/a' if base is None else f'{base:>11.4f}'}  "
            f"{'n/a' if quality is None else f'{quality:>17.4f}'}"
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
    if report["dropped_tasks"]:
        print(
            "\ntasks dropped for too few scored episodes: a task that lost most of its "
            "samples says nothing about the policy"
        )
        for run in runs:
            mine = [
                item for item in report["dropped_tasks"] if item["run"] == run["checkpoint"]
            ]
            if mine:
                print(
                    f"  {run['checkpoint']}: {len(mine)} of {run['frozen_tasks']} tasks "
                    f"had fewer than {report['min_scored_per_task']} scored episodes "
                    f"(as few as {min(item['scored'] for item in mine)})"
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
        print(
            f"  reward delta {reward['delta_mean']:+.4f} per source row, 95% interval "
            f"{interval} over {reward['source_rows']} source rows"
        )
        print(
            f"  by source row: {reward['source_row_wins']} wins, "
            f"{reward['source_row_ties']} ties, {reward['source_row_losses']} losses "
            f"of {reward['source_rows']} source rows"
        )
        tasks = reward["task_wins"] + reward["task_ties"] + reward["task_losses"]
        print(
            f"  by task: {reward['task_wins']} wins, {reward['task_ties']} ties, "
            f"{reward['task_losses']} losses of {tasks} paired tasks"
        )
    labels = [name for name, _ in COMPONENT_PASS]
    label_width = max(len(label) for label in labels) + 2
    print(
        "\nfull-credit share of each reward component, under the name the trainer logs\n"
        "(the note marks a gate that was identical at 0% or 100% in every checkpoint)"
    )
    print(
        f"{'component':<{label_width}}"
        + "".join(f"{run['checkpoint']:>12}" for run in runs)
        + "  note"
    )
    blocked = []
    always_full = []
    for label in labels:
        shares = [run["components"][label]["share"] for run in runs]
        note = ""
        if all(share is not None for share in shares):
            if all(share == 0.0 for share in shares):
                note = "stuck at 0%"
                blocked.append(label)
            elif all(share == 1.0 for share in shares):
                note = "stuck at 100%"
                always_full.append(label)
        print(
            f"{label:<{label_width}}"
            + "".join(f"{percent(run['components'][label]['share']):>12}" for run in runs)
            + f"  {note}"
        )
    if blocked:
        counts = ", ".join(
            f"{label} "
            f"{runs[0]['components'][label]['full_credit']} of "
            f"{runs[0]['components'][label]['episodes']}"
            for label in blocked
        )
        print(
            "\ngates that earned no episode full credit in any checkpoint, so they "
            f"block every episode: {counts}"
        )
    if always_full:
        print(
            "gates that gave every episode full credit in every checkpoint, so they "
            f"cannot explain a difference: {', '.join(always_full)}"
        )
    if report["dropped"]:
        print("\ndropped episodes: these are not scored, and they are not reward 0")
        for run in runs:
            mine = [item for item in report["dropped"] if item["run"] == run["checkpoint"]]
            if not mine:
                continue
            reasons = Counter(item["reason"].split(":")[0] for item in mine)
            detail = ", ".join(
                f"{count} x {reason}" for reason, count in sorted(reasons.items())
            )
            print(
                f"  {run['checkpoint']}: {len(mine)} of {run['recorded']} episodes "
                f"dropped ({detail})"
            )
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
    freeze_parser.add_argument(
        "--renderer-model",
        help="tokenizer for the training renderer; defaults to the config model name",
    )
    freeze_parser.add_argument("--output", required=True, help="manifest file to write")
    load_parser = commands.add_parser(
        "load", help="load one adapter into the running engine and keep the receipt"
    )
    for name in ("name", "base-model", "model-revision", "output"):
        load_parser.add_argument("--" + name, required=True)
    load_parser.add_argument(
        "--endpoint",
        required=True,
        help="OpenAI endpoint on the router port that run will use",
    )
    load_parser.add_argument(
        "--load-url",
        required=True,
        help="engine base URL that carries /load_lora_adapter",
    )
    load_parser.add_argument(
        "--adapter", help="adapter directory; omit only to record the served base model"
    )
    load_parser.add_argument(
        "--weight-version",
        type=positive,
        help="checkpoint step number; the engine requires it as a query parameter",
    )
    run_parser = commands.add_parser(
        "run", help="run one checkpoint on the frozen task set"
    )
    for name in ("manifest", "endpoint", "model", "checkpoint", "receipt", "output"):
        run_parser.add_argument("--" + name, required=True)
    run_parser.add_argument(
        "--turns", type=positive, help="turn limit; defaults to the frozen config"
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
    compare_parser.add_argument(
        "--min-scored-per-task",
        type=positive,
        default=8,
        help="drop a task with fewer scored episodes than this (default 8)",
    )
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

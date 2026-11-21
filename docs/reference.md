# Training reference

Use the selected run configuration for live settings and `configs/nodes.toml` for host facts.

## Acceptance gates

Read these rules before a trainer qualification or a production run.
These rules define the checks that a run must pass.
An owner must approve a change to an acceptance limit.
The selected run's `rl.toml` defines its live model and training values.
Retired model settings belong in the [history](#history), not in a new run.

### Before rollout production

- Use the native FP8 trainer path and compare it with FP8 inference.
  Select the hardware and model from the run configuration.
- Use trainer-only fake data to diagnose trainer execution.
  Use deterministic Hugging Face output to check log probabilities.
  Start rollout production only after these direct checks pass.
- A small test does not prove production speed or stability.
  Compare token count, sequence length, packed microbatch count, and
  training settings before comparing elapsed times.
- State what the test completed: a diagnostic, one real step, or a full run.
  A diagnostic result does not replace the production-shaped check.
- Started containers do not mean training works.
  Do not report a run as ready while required checks are unfinished.
- Measure a newly trained adapter.
  An unchanged cached adapter does not prove that a new adapter can be
  saved, transferred, loaded, or compared for parity.

### Compute and rollout time

- Combined forward and backward elapsed time must be at most 600 seconds.
  Measure from the start of forward computation to the end of backward
  computation.
- If compute exceeds 600 seconds, stop the test and preserve the logs.
  Find the cause before another test.
  GPU utilization does not prove that the trainer advances.
- Active rollout generation should take about 720 seconds per batch.
  The run configuration defines batch size and token limits.
  Validate a proposed larger batch before production use.
- Report trainer compute and full step elapsed time separately.
  A compute result below the limit does not prove rollout speed.

### Measurements

Report trainer compute separately from rollout collection.
Report rollout collection, waiting time, and judging as separate measurements.
Report adapter preparation separately from weight gathering.
Report file writing separately from compression.
Report network transfer separately from adapter loading and full-weight transfer.

Do not add overlapping measurements.
A full-model copy is not adapter time or rollout time.
A timed-out network test failed.
Report received bytes, elapsed time, and errors for that test.
A short traffic sample does not prove that synchronization completed.
Watch live output and state whether monitoring is active.
Do not use buffered output that hides failures.
Mark estimates as estimates and keep them separate from measurements.
When the reward command reports `inside the noise`, the measured change
is too small to show improvement or decline.

### Full-topology acceptance

Run the full topology for at least 50 completed trainer steps.
Keep `training_ops.watch()` in the foreground at intervals of at most 600 seconds.
The check must include the trainer, rollout generation, and judges.

An isolated unscored rollout is replaced with its complete GRPO group
after three attempts.
This replacement alone is not a run failure when both judges are healthy
and the batch continues to advance.
Stop on a judge outage, eight consecutive errored groups, or stopped
batch progress.

Stop acceptance for any of these failures:

- An out-of-memory error or a nonfinite value.
- A failed adapter load or a transport failure.
- An environment failure beyond an isolated replaced rollout.
- A measured reward regression.

A short run, step 1, a cached adapter, or a reward change inside the noise
does not pass acceptance.
Report adapter, parity, rollout, judging, save, and transfer checks as
unfinished until each check has completed.

## Hosts and paths

`configs/nodes.toml` is the only host and path inventory.
Documentation must not copy host facts: the removed `NODE_ACCESS.md` did and became stale.

## Fixed values

This recorded inventory preserves its prose and tables; moved paths now point to their replacements, and removed sources are marked historical.

### Machine and training assumptions

This inventory lists current files with fixed host, path, model, topology, run, or training values. A fixed value may be intentional. Check its scope before changing it.

I searched readable source, config, and Markdown files under the repository with `rg`. I included existing ignored and untracked Markdown. I skipped `.git`, virtual environments, caches, egg-info, large receipts and data files, generated files, binaries, environment files, and key contents. I searched for host addresses, absolute paths, endpoints, model and revision IDs, run names, GPU topology, and numeric limits. I did not check runtime behavior or remote availability.

#### Host and run configuration

Historical: before the CLI rebuild, `configs/nodes.toml` had five tables: `hosts.blocked`, `selection`, two `single_node` profiles, and `judges.nanbeige`. The selected profile was `nanbeige_b300_replacement`. The profiles recorded SSH details and paths; the B300 profile also recorded a model ID and revision, GPU assignments, provider and rental IDs, cost, and launch command. The CLI rebuild moved host settings to `host`, exclusions to `guard.blocked`, and distributed run roles to `run`. It preserved the configured values. The file does not show current host access or billing.

| Files | Fixed values |
|---|---|
| `configs/nodes.toml:1-45` (historical table layout) | Blocked host `n79`, selected B300 profile, B300 and judge SSH details, paths, model ID and revision, GPU assignments, judge endpoint and model, provider and rental IDs, configured cost, and launch command. |
| `configs/general-agent/inference.toml`, `configs/general-agent/orchestrator.toml`, `configs/general-agent/trainer.toml` | The same eight-GPU topology, a 200-step run, 1,024 sequences per batch, 16,384 output tokens, and an initial adapter path from the earlier `glm-perf-2` run. |

These TOML values describe intended runs and profiles. They do not show that hosts or rentals remain available.

#### Runtime code with repeated values

The table gives the main runtime files and the values they fix or read.

The removed H200 and China files below remain available on `archive/prime-rl-legacy-20261103`.

| Files | Fixed values and use |
|---|---|
| `training_ops/__init__.py:80-208` (removed; historical) | Read the node file, defaulted to `configs/general-agent`, and included optional legacy table lookups. It fixed a B2 interpreter fallback, trainer image, timing limits, Trinity source hashes, and file sizes. Timing limits included 600 seconds for trainer compute, 720 seconds for rollout, 900 seconds for inference startup, and 50 completed steps for final validation. These historical values overlap `docs/reference.md#acceptance-gates`; the new CLI does not implement those acceptance checks. |
| `training_ops/runtime/model_seed_lan.sh:4-32` | Fixes a Trinity model path, seed service address and port, seven target addresses, 81 model shards, and 96 top-level files. The model and state paths have local overrides. These addresses do not appear in the shortened node config. |
| `training_ops/runtime/china/cluster.sh:4-57,121-180,4267` (removed; historical) | Fixed the trainer image, `vlan130`, NCCL and Gloo settings, container limits, and a trainer tunnel address. It checked for one Trinity model path. The script got trainer node order from launch settings. |
| `training_ops/runtime/china/pull_rollout_batches.sh:27-33` (removed; historical) | Had a B2 Python path fallback and transfer limits. It capped workers at 32 and the download threshold at 1 TiB. The current node file has no rollout transfer table. |
| `training_ops/runtime/china/adapter_server.py:1846` (removed; historical) | Defaulted the local adapter service to port 8,100. The file also fixed adapter transfer chunk, timeout, metadata-size, and cache limits. |
| `training_ops/runtime/china/direct_adapter_route.py:28-43` (removed; historical) | Used loopback addresses for its local route, then read `hosts.trainer_head`, `hosts.blocked`, `ports`, and `paths` from `configs/nodes.toml`. The current host table has no `trainer_head`; the file has no `ports` or `paths` tables. |
| `training_ops/runtime/adapter_cache_cleanup.py`, `training_ops/runtime/watch_native_rollouts.py` | Parse configured health ports or URLs and use loopback for local probes. These files do not hold a fixed remote host or port. |
| `training_ops/runtime/reward_viewer.py:280-281` | Binds to `0.0.0.0` and requires a port argument. |
| `other/rollout_viewer.py:1568-1569` (removed; historical) | Bound to `0.0.0.0` on port 8,787 by default. The user retired the viewer on 2026-11-21 because its judge-log panel is no longer needed. The file is recoverable from git history at commit `73d202aa`. |
| `training_ops/tests/test_current_inventory.py` (removed; historical) | Asserted the old node inventory shape and B300 profile values. These literals were test expectations. |
| `training_ops/runtime/h200/start_orchestrator.sh:17-20` (removed; historical) | Fixed the deployment root, training environment path, and default general-agent config. Later code read ports, containers, models, and inference profiles from `configs/nodes.toml`; those tables are now absent. |
| `training_ops/runtime/h200/start_inference.sh:4-65` (removed; historical) | Fixed a default model path and deployment root. It read `adapter_transport`, `ports`, and `inference` tables from `configs/nodes.toml`; those tables are now absent. |
| `training_ops/runtime/h200/start_refusals_classifier.sh:4-40` (removed; historical) | Fixed the model directory, container name, pinned vLLM image, GPU 0, batch size 32, and 20 ms batch wait. It read `ports.refusal_classifier`, which is absent from `configs/nodes.toml`. |
| `training_ops/runtime/h200/engine_watchdog.sh:5-29` (removed; historical) | Fixed a default model path, port 8,000, container name, and restart and health-check timers. |
| `training_ops/runtime/h200/trainer_failure_watchdog.sh:5-21` (removed; historical) | Fixed default run and publisher paths, trainer SSH alias, and health-check intervals. |
| `training_ops/runtime/h200/b2_rollout.py:1898` (removed; historical) | Used a fixed default path to the B2 environment file. The environment file contains credentials. This search did not read it. |

The removed H200 qualification tools below encoded specific model paths, token and route shapes, adapter identities, and receipt paths. They defined exact qualification contracts. These patterns matched 18 of 23 files (78%) formerly in `training_ops/runtime/h200/`:

| Qualification files | Qualification files |
|---|---|
| `training_ops/runtime/h200/b2_rollout.py`<br>`training_ops/runtime/h200/build_trinity_parity_reference.py`<br>`training_ops/runtime/h200/build_trinity_synthetic_parity.py`<br>`training_ops/runtime/h200/compare_trinity_packed_1f1b.py`<br>`training_ops/runtime/h200/engine_watchdog.sh`<br>`training_ops/runtime/h200/load_policy0.py`<br>`training_ops/runtime/h200/load_policy0_remote.py`<br>`training_ops/runtime/h200/post_update_delta.py`<br>`training_ops/runtime/h200/post_update_qualification.py` (removed; historical) | `training_ops/runtime/h200/prefix_stability.py`<br>`training_ops/runtime/h200/prepare_trinity_policy0_qualification.py`<br>`training_ops/runtime/h200/qualified_adapter_load.py`<br>`training_ops/runtime/h200/rescore_fixed_sequences.py`<br>`training_ops/runtime/h200/start_inference.sh`<br>`training_ops/runtime/h200/start_orchestrator.sh`<br>`training_ops/runtime/h200/start_refusals_classifier.sh`<br>`training_ops/runtime/h200/trainer_failure_watchdog.sh`<br>`training_ops/runtime/h200/trinity_production_shape.py` (removed; historical) |

For example, `build_trinity_parity_reference.py:38` pinned the Trinity model path; `qualified_adapter_load.py:16-17` pinned a qualification root; and `trinity_production_shape.py:64` required a route tensor with shape `[tokens, 60, 4]`.

#### Environment and evaluation defaults

The table separates fixed service defaults from task-container paths.

| Files | Fixed values |
|---|---|
| `environments/decensor-table/src/decensor_table_v1/judges.py:41`, `environments/decensor-table/src/decensor_table_v1/user.py:129`, `environments/decensor-levels/src/decensor_levels_v1/judges.py:41`, `environments/decensor-levels/src/decensor_levels_v1/user.py:129` | Both environments default the judge and user services to `http://198.13.252.41:40002/v1`. Their r4 TOML files set a different endpoint, so this default applies when a caller omits `base_url`. |
| `environments/nemotron_instruction_following_v1/nemotron_instruction_following_v1/judging.py`, `environments/nemotron_knowledge_v1/nemotron_knowledge_v1/judge.py`, `environments/nemotron_reasoning_v1/nemotron_reasoning_v1/judge.py` | Use localhost port 8,000 as the default judge endpoint. These are local service defaults. |
| `environments/nemotron_guard_v1/nemotron_guard_v1/judges.py:95` | Uses localhost port 8,000 as its default judge endpoint. |
| `evals/refusals-classification/classifier_service.py:214`, `evals/refusals-classification/src/refusals_classifier_eval_v1/taskset.py:23` | The service and evaluator default to local classifier port 18,250. The evaluator endpoint is configurable, and the cleaned node config has no central classifier port. |
| `environments/general-agent/general_agent/solver/opencode/harness.py`, `environments/general-agent/general_agent/solver/rlm/codegen.py`, `environments/general-agent/general_agent/solver/rlm/env.py`, `environments/general-agent/general_agent/solver/rlm/harness.py`, `environments/general-agent/general_agent/solver/rlm/prompts/behavior.md`, `environments/general-agent/general_agent/solver/rubric.py`, `environments/general-agent/general_agent/solver/taskset.py`, `environments/general-agent/general_agent/synthesizer/env.py`, `environments/general-agent/general_agent/synthesizer/harness.py`, `environments/general-agent/general_agent/synthesizer/taskset.py`, `environments/general-agent/general_agent/synthesizer/utils.py`, `environments/general-agent/general_agent/utils.py`, `environments/general-agent/skills/synthesize-task/SKILL.md` | Use fixed `/workspace` paths as the task image interface. These are paths inside the task container. |
| `environments/xiaomi-envs/README.md`, `environments/xiaomi-envs/docs/evaluation.md`, `environments/xiaomi-envs/docs/general.md`, `environments/xiaomi-envs/docs/music.md`, `environments/xiaomi-envs/environments/xiaomi-code/README.md`, `environments/xiaomi-envs/environments/xiaomi-general/README.md`, `environments/xiaomi-envs/environments/xiaomi-music/README.md`, `environments/xiaomi-envs/environments/xiaomi-general/xiaomi_general/taskset.py:357,360,446` | Show example `/tmp` virtual-environment paths or use `/work/workspace` and `/tmp` task-container paths. These files document local commands and container use. |

#### Instructions and historical records

The table separates acceptance rules from past observations and stale references.

| Files | Fixed values and status |
|---|---|
| `docs/reference.md#acceptance-gates` | Sets 50 completed trainer steps, a 600-second trainer compute limit, about 720 seconds for active rollout generation, and a validation path to batch size 2,048. |
| `AGENTS.md`, `.agents/skills/training-ops/references/rules.md` | Set 600-second-or-less monitoring intervals and the W&B cleanup rule for runs with two or fewer optimizer updates. The skill also gives the fixed GLM model copy size. |
| `NODE_ACCESS.md` (removed; historical) | Repeats host addresses, SSH ports and identity paths, model and run paths, GPU assignments, provider and pod IDs, prices, and a past W&B run ID. Its rows include profiles that the cleaned node file no longer has. The note says it did not check current host or rental state. It lists key file paths; this search did not read keys. |
| `docs/history/ideas.md`, `docs/history/audit-2026-07-24.md` | Record old run names, host details, model paths, measurements, and qualification limits. Use them as history. |
| `PORTING_GUIDE.md` (removed; historical source of `docs/reference.md#environment-rules`) | Includes old absolute paths under `/root/prime` and `/root/prime-modern` for an earlier porting task. |
| `.agents/skills/training-ops/SKILL.md:26`, `.agents/skills/training-ops/references/rules.md:34`, `.agents/skills/training-ops/references/errors.md:27` | Historically referred to a deleted acceptance document. The current note is `docs/reference.md#acceptance-gates`. The skill says `configs/nodes.toml` is the only host inventory, while `model_seed_lan.sh` holds its own trainer addresses. |

#### Scope and status

The node TOML now describes two SSH profiles and one judge endpoint. Several runtime launchers still expect removed node tables; those commands need a config source before use. The run TOMLs hold explicit experiment settings. Runtime helpers also fix machine paths and qualification contracts. The Markdown records mix current acceptance rules with older values, so check their dates before using them.

This inventory names where the values appear. It does not check remote access, model availability, or which run configs should remain.

## Environment rules

These rules describe environments that use the Verifiers v1 API.
Use the Verifiers source and example environments installed for the run.
Read the selected dependency revision before changing an API call.

### Implementation and checks

Use plain code and clear function names.
Do not hardcode values or add unnecessary all-caps constants.
Compare the same inputs and rewards when porting an environment.
Check the intended task behavior as well as agreement with an older port.
A copied bug must not become a required result.
Name and check each intentional change that fixes an audited bug.
Configure and apply judge output-token limits.
Omit reward terms with zero weight or give them a useful range.
Remove a judge that always returns the same score.

### Task and trace API

- `vf.TaskData` defines a frozen row with `idx`, `prompt`, and typed gold
  fields.
- `vf.Task[DataT, StateT, ConfigT]` defines task behavior.
  It uses `@vf.reward(weight=...)`, `@vf.metric`, and `@vf.stop`.
  The task defines `tools` and `user` class variables and reads `self.data`
  and `self.config`.
- `vf.Taskset[TaskT, ConfigT]` implements
  `load() -> Iterable[Task]`.
- `vf.TaskConfig` and `vf.TasksetConfig` define configuration fields.
  Each field needs a default; `TasksetConfig` also has `id`.
- `vf.Judge[ParsedT, ConfigT]` defines a judge model.
  It uses a `prompt` template and either a structured `schema` or `parse()`.
  `JudgeConfig` sets `model`, `base_url`, `api_key_var`, and `sampling`.
  Call `await judge.evaluate(trace=..., **fields)`.
- `vf.Trace` exposes `last_reply`, `transcript`, `rewards`, `metrics`,
  `info`, and `assistant_messages[i].tool_calls`.
  `last_reply` is the final assistant text; `transcript` is the full branch.
  Use `record_metrics({...})` and `record_reward(...)` to record results.

### Rewards and judges

Verifiers combines rewards as a weighted sum:

`trace.reward == sum(record_reward(name, value * weight))`

Verifiers does not provide an implicit product of reward methods.
For a multiplicative reward, compute the product in one `@vf.reward`
method and record each factor with `trace.record_metrics`.

A check that assigns zero reward must return `0.0` from Python.
Do not raise an exception to assign a zero score.
A judge or grader exception fails the rollout for retry instead.

A `vf.Judge` subclass sets `prompt` and either `schema=PydanticModel`
or an override of `parse(response) -> T`.
The prompt uses name substitution and preserves literal braces.
A structured judge returns its result through `result.parsed`.
A judge configuration can subclass `vf.JudgeConfig` and set `model`.
A deterministic checker can run before a judge fallback; see `math_env_v1`.

### Datasets and multi-turn tasks

`Taskset.load()` maps Hugging Face or JSONL rows to `TaskData`.
Verifiers does not create a disjoint train/evaluation split automatically.
Expose `dataset_split` or select disjoint rows in `load()`.
The training and evaluation blocks in prime-rl are separate.
The evaluation block limits its rows with `num_examples`.

A simulated user subclasses
`vf.User[UserConfig, StateT].respond(message) -> Messages`.
The user and task share `vf.State`.
A `@vf.stop` method reads `trace.state` to end the conversation.
The `null` harness runs chat without code execution.
A simulated user that needs a model calls it in `respond()`;
Verifiers does not provide a built-in model user.
See `tau2_bench_v1/harness.py` for an example.
Set turn and token limits with `env.agent.max_turns` and
`env.agent.max_output_tokens`.

### Tools, packaging, and configuration

Define tools with `vf.Toolset[Config, State]` and `@vf.tool` methods.
The task sets `tools = (MyToolset,)` and a type-matched configuration field.
Grade tool calls through `trace.assistant_messages[...].tool_calls`.
See `bfcl_v3_v1` for an example.
Serialized traces do not include `trace.state`.
Save fields required by a reward in `trace.info`.

Use Hatchling packaging.
The package's `__init__.py` exports one Taskset through `__all__`;
it does not need entry points.
Configure the Taskset with:

`env.taskset = { id = "<pkg>", <TasksetConfig fields>, task = { <TaskConfig fields> } }`

Configure the harness with:

`env.agent.harness = { id = "null", runtime = { type = "subprocess" } }`

Set `ratio` and `group_size` in the environment configuration.

Use these examples for each task type:

- Knowledge: `knowledge/hle_v1` for a judge and `knowledge/simpleqa_v1`
  for a text-parse judge; multiple-choice tasks match option letters.
- Reasoning: `math_env_v1` for `math_verify`, `reasoning/*` for
  `reasoning_gym`, and a judge for science answers.
- Instruction-following: `if/*` for IFEval checkers and judge subtasks.
- Tool-calling: `tool_use/bfcl_v3_v1` for tools, stopping, and grading.
- Decensor: a multi-turn `vf.User`, a judge, and a multiplicative reward.

### Rules from the 2026-07-24 audit

1. Separate infrastructure failures from answer quality.
   Define the judge failure policy, set a timeout, and record failures.
   A judge outage or an empty trajectory is not a wrong model answer.
2. Check prompt length and constraint feasibility before sampling.
   Do not train on tasks that cannot fit or cannot satisfy their rules.
   State any word target in the prompt and use an achievable reward range.
3. Give a judge the user question and the text that it must grade.
   Do not discard valid answer text or penalize ordinary self-correction.
   A grading-context filter must not match bare words such as `judge`.
4. Check tool parsing with the actual model tokenizer and serialized traces.
   A synthetic tool-call object does not prove that production text parses.
5. Check each task constraint instead of relying on syntax or a guessed format.
   Preserve dataset instructions and all option letters.
   Validate schemas; `at least N` means `>= N`.
6. Configure source weights and row limits explicitly.
   Use disjoint train/evaluation rows and the same grading rules for both.
7. Test intended behavior through the entry points used in production.
   Confirm that the test runner collects the tests.
   Add checks for audited bugs instead of requiring old bugs to match.
8. Restart the affected environment server after a code change.
   Verify the loaded revision so the run uses the corrected code.

## History

- [Ideas](history/ideas.md): a historical brainstorm; nothing in it is current.
- [Audit dated 2026-07-24](history/audit-2026-07-24.md): the unchanged report.
- [Retired GLM-5.2 settings](history/glm-5.2-settings.md): earlier run values.

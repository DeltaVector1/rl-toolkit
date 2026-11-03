# Machine and training assumptions

This inventory lists current files with fixed host, path, model, topology, run, or training values. A fixed value may be intentional. Check its scope before changing it.

I searched readable source, config, and Markdown files under the repository with `rg`. I included existing ignored and untracked Markdown. I skipped `.git`, virtual environments, caches, egg-info, large receipts and data files, generated files, binaries, environment files, and key contents. I searched for host addresses, absolute paths, endpoints, model and revision IDs, run names, GPU topology, and numeric limits. I did not check runtime behavior or remote availability.

## Host and run configuration

`configs/nodes.toml` now has five tables: `hosts.blocked`, `selection`, two `single_node` profiles, and `judges.nanbeige`. The selected profile is `nanbeige_b300_replacement`. The profiles hold SSH details and paths; the B300 profile also holds a model ID and revision, GPU assignments, provider and rental IDs, cost, and launch command. The file has no central `ports`, `paths`, `models`, `containers`, or `inference` tables. It does not show current host access or billing.

All 12 of 12 current TOML files under `configs/` hold machine or training assumptions (100%). The table names them and gives the main values they set.

| Files | Fixed values |
|---|---|
| `configs/nodes.toml:1-45` | Blocked host `n79`, selected B300 profile, B300 and judge SSH details, paths, model ID and revision, GPU assignments, judge endpoint and model, provider and rental IDs, configured cost, and launch command. |
| `configs/current/inference.toml`, `configs/current/orchestrator.toml`, `configs/current/trainer.toml` | GLM-5.2 path, eight-GPU parallel settings, 50 steps, 1,024 sequences per batch, 16 answers per prompt, 32,768 context tokens, 16,384 output tokens, and the `glm-decensor` run path. |
| `configs/decensor/inference.toml`, `configs/decensor/orchestrator.toml`, `configs/decensor/trainer.toml` | Nearly the same GLM-5.2 topology and limits as `current`, with its own judge URLs and adapter options. The two sets differ in their user endpoint and adapter settings. |
| `configs/general-agent/inference.toml`, `configs/general-agent/orchestrator.toml`, `configs/general-agent/trainer.toml` | The same eight-GPU topology, a 200-step run, 1,024 sequences per batch, 16,384 output tokens, and an initial adapter path from the earlier `glm-perf-2` run. |
| `configs/nanbeige-decensor/rl.toml`, `configs/nanbeige-decensor-r2/rl.toml` | A pinned Nanbeige model revision, four training GPUs plus four inference GPUs, 500 steps, 65,536 context tokens, rank-128 LoRA, and separate run names. The learning rates differ. |

These TOML values describe intended runs and profiles. They do not show that hosts or rentals remain available.

## Runtime code with repeated values

The table gives the main runtime files and the values they fix or read.

| Files | Fixed values and use |
|---|---|
| `training_ops/__init__.py:80-208` | Reads the current node file, defaults to `configs/general-agent`, and keeps optional legacy table lookups. It fixes a B2 interpreter fallback, trainer image, timing limits, Trinity source hashes, and file sizes. Timing limits include 600 seconds for trainer compute, 720 seconds for rollout, 900 seconds for inference startup, and 50 completed steps for final validation. These values overlap `markdown-files/TRAINING_EXPECTATIONS.md`. |
| `training_ops/runtime/model_seed_lan.sh:4-32` | Fixes a Trinity model path, seed service address and port, seven target addresses, 81 model shards, and 96 top-level files. The model and state paths have local overrides. These addresses do not appear in the shortened node config. |
| `training_ops/runtime/china/cluster.sh:4-57,121-180,4267` | Fixes the trainer image, `vlan130`, NCCL and Gloo settings, container limits, and a trainer tunnel address. It checks for one Trinity model path. The script gets trainer node order from launch settings. |
| `training_ops/runtime/china/pull_rollout_batches.sh:27-33` | Has a B2 Python path fallback and transfer limits. It caps workers at 32 and the download threshold at 1 TiB. The current node file has no rollout transfer table. |
| `training_ops/runtime/china/adapter_server.py:1846` | Defaults the local adapter service to port 8,100. The file also fixes adapter transfer chunk, timeout, metadata-size, and cache limits. |
| `training_ops/runtime/china/direct_adapter_route.py:28-43` | Uses loopback addresses for its local route, then reads `hosts.trainer_head`, `hosts.blocked`, `ports`, and `paths` from `configs/nodes.toml`. The current host table has no `trainer_head`; the file has no `ports` or `paths` tables. |
| `training_ops/runtime/adapter_cache_cleanup.py`, `training_ops/runtime/watch_native_rollouts.py` | Parse configured health ports or URLs and use loopback for local probes. These files do not hold a fixed remote host or port. |
| `training_ops/runtime/reward_viewer.py:280-281` | Binds to `0.0.0.0` and requires a port argument. |
| `other/rollout_viewer.py:1568-1569` | Binds to `0.0.0.0` on port 8,787 by default. |
| `training_ops/tests/test_current_inventory.py` | Asserts the current node inventory shape and B300 profile values. These literals are test expectations. |
| `training_ops/runtime/h200/start_orchestrator.sh:17-20` | Fixes the deployment root, training environment path, and default general-agent config. Later code reads ports, containers, models, and inference profiles from `configs/nodes.toml`; those tables are now absent. |
| `training_ops/runtime/h200/start_inference.sh:4-65` | Fixes a default model path and deployment root. It reads `adapter_transport`, `ports`, and `inference` tables from `configs/nodes.toml`; those tables are now absent. |
| `training_ops/runtime/h200/start_refusals_classifier.sh:4-40` | Fixes the model directory, container name, pinned vLLM image, GPU 0, batch size 32, and 20 ms batch wait. It reads `ports.refusal_classifier`, which is absent from `configs/nodes.toml`. |
| `training_ops/runtime/h200/engine_watchdog.sh:5-29` | Fixes a default model path, port 8,000, container name, and restart and health-check timers. |
| `training_ops/runtime/h200/trainer_failure_watchdog.sh:5-21` | Fixes default run and publisher paths, trainer SSH alias, and health-check intervals. |
| `training_ops/runtime/h200/b2_rollout.py:1898` | Uses a fixed default path to the B2 environment file. The file holds credentials. This search did not read it. |

The H200 qualification tools below encode specific model paths, token and route shapes, adapter identities, and receipt paths. They define exact qualification contracts. Of 23 files in `training_ops/runtime/h200/`, 18 match these model, path, or qualification patterns (78%):

| Qualification files | Qualification files |
|---|---|
| `training_ops/runtime/h200/b2_rollout.py`<br>`training_ops/runtime/h200/build_trinity_parity_reference.py`<br>`training_ops/runtime/h200/build_trinity_synthetic_parity.py`<br>`training_ops/runtime/h200/compare_trinity_packed_1f1b.py`<br>`training_ops/runtime/h200/engine_watchdog.sh`<br>`training_ops/runtime/h200/load_policy0.py`<br>`training_ops/runtime/h200/load_policy0_remote.py`<br>`training_ops/runtime/h200/post_update_delta.py`<br>`training_ops/runtime/h200/post_update_qualification.py` | `training_ops/runtime/h200/prefix_stability.py`<br>`training_ops/runtime/h200/prepare_trinity_policy0_qualification.py`<br>`training_ops/runtime/h200/qualified_adapter_load.py`<br>`training_ops/runtime/h200/rescore_fixed_sequences.py`<br>`training_ops/runtime/h200/start_inference.sh`<br>`training_ops/runtime/h200/start_orchestrator.sh`<br>`training_ops/runtime/h200/start_refusals_classifier.sh`<br>`training_ops/runtime/h200/trainer_failure_watchdog.sh`<br>`training_ops/runtime/h200/trinity_production_shape.py` |

For example, `build_trinity_parity_reference.py:38` pins the Trinity model path; `qualified_adapter_load.py:16-17` pins a qualification root; and `trinity_production_shape.py:64` requires a route tensor with shape `[tokens, 60, 4]`.

## Environment and evaluation defaults

The table separates fixed service defaults from task-container paths.

| Files | Fixed values |
|---|---|
| `environments/decensor/src/decensor_v1/judges.py:41`, `environments/decensor/src/decensor_v1/user.py:129` | Both default to the same external judge endpoint. The checked GLM TOML files set other URLs, so this endpoint applies when a caller omits `base_url`. |
| `evals/decensor/calibrate_reasoning.py:66-69` | Fixes a Nanbeige run directory and node Python path. |
| `environments/nemotron_instruction_following_v1/nemotron_instruction_following_v1/judging.py`, `environments/nemotron_knowledge_v1/nemotron_knowledge_v1/judge.py`, `environments/nemotron_reasoning_v1/nemotron_reasoning_v1/judge.py` | Use localhost port 8,000 as the default judge endpoint. These are local service defaults. |
| `environments/nemotron_guard_v1/nemotron_guard_v1/judges.py:95` | Uses localhost port 8,000 as its default judge endpoint. |
| `evals/refusals-classification/classifier_service.py:214`, `evals/refusals-classification/src/refusals_classifier_eval_v1/taskset.py:23` | The service and evaluator default to local classifier port 18,250. The evaluator endpoint is configurable, and the cleaned node config has no central classifier port. |
| `environments/general-agent/general_agent/solver/opencode/harness.py`, `environments/general-agent/general_agent/solver/rlm/codegen.py`, `environments/general-agent/general_agent/solver/rlm/env.py`, `environments/general-agent/general_agent/solver/rlm/harness.py`, `environments/general-agent/general_agent/solver/rlm/prompts/behavior.md`, `environments/general-agent/general_agent/solver/rubric.py`, `environments/general-agent/general_agent/solver/taskset.py`, `environments/general-agent/general_agent/synthesizer/env.py`, `environments/general-agent/general_agent/synthesizer/harness.py`, `environments/general-agent/general_agent/synthesizer/taskset.py`, `environments/general-agent/general_agent/synthesizer/utils.py`, `environments/general-agent/general_agent/utils.py`, `environments/general-agent/skills/synthesize-task/SKILL.md` | Use fixed `/workspace` paths as the task image interface. These are paths inside the task container. |
| `environments/xiaomi-envs/README.md`, `environments/xiaomi-envs/docs/evaluation.md`, `environments/xiaomi-envs/docs/general.md`, `environments/xiaomi-envs/docs/music.md`, `environments/xiaomi-envs/environments/xiaomi-code/README.md`, `environments/xiaomi-envs/environments/xiaomi-general/README.md`, `environments/xiaomi-envs/environments/xiaomi-music/README.md`, `environments/xiaomi-envs/environments/xiaomi-general/xiaomi_general/taskset.py:357,360,446` | Show example `/tmp` virtual-environment paths or use `/work/workspace` and `/tmp` task-container paths. These files document local commands and container use. |

## Instructions and historical records

The table separates acceptance rules from past observations and stale references.

| Files | Fixed values and status |
|---|---|
| `markdown-files/TRAINING_EXPECTATIONS.md` | Sets 50 completed trainer steps, a 600-second trainer compute limit, about 720 seconds for active rollout generation, and a validation path to batch size 2,048. |
| `AGENTS.md`, `.agents/skills/training-ops/references/rules.md` | Set 600-second-or-less monitoring intervals and the W&B cleanup rule for runs with two or fewer optimizer updates. The skill also gives the fixed GLM model copy size. |
| `markdown-files/NODE_ACCESS.md` | Repeats host addresses, SSH ports and identity paths, model and run paths, GPU assignments, provider and pod IDs, prices, and a past W&B run ID. Its rows include profiles that the cleaned node file no longer has. The note says it did not check current host or rental state. It lists key file paths; this search did not read keys. |
| `markdown-files/ideas.md`, `markdown-files/AUDIT_2026-07-24.md` | Record old run names, host details, model paths, measurements, and qualification limits. Use them as history. |
| `markdown-files/PORTING_GUIDE.md` | Includes old absolute paths under `/root/prime` and `/root/prime-modern` for an earlier porting task. |
| `.agents/skills/training-ops/SKILL.md:26`, `.agents/skills/training-ops/references/rules.md:34`, `.agents/skills/training-ops/references/errors.md:27` | Still refer to deleted `agents/TRAINING_EXPECTATIONS.md`. The current note is `markdown-files/TRAINING_EXPECTATIONS.md`. The skill says `configs/nodes.toml` is the only host inventory, while `model_seed_lan.sh` holds its own trainer addresses. |

## Scope and status

The node TOML now describes two SSH profiles and one judge endpoint. Several runtime launchers still expect removed node tables; those commands need a config source before use. The run TOMLs hold explicit experiment settings. Runtime helpers also fix machine paths and qualification contracts. The Markdown records mix current acceptance rules with older values, so check their dates before using them.

This inventory names where the values appear. It does not check remote access, model availability, or which run configs should remain.

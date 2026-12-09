# RL Toolkit

This repository holds RL environments, training configurations, evaluation code,
and training tools.

## Layout

- `environments/` holds `decensor-envs/decensor-table`,
  `decensor-envs/decensor-levels`, `general-agent`, `ornith`, the five Nemotron
  v1 projects, and the Xiaomi environment repository.
- `environments/pyproject.toml` defines the workspace for the five Nemotron
  v1 projects, but its member paths are direct children of `environments/` and
  do not exist. The projects are in `environments/nemotron-envs/`.
- `environments/xiaomi-envs/` has its own workspace. Run its workspace commands
  from that directory.
- `configs/` holds training configurations and the node registry.
- `evals/` holds evaluation code for the refusal classifier, `arcee-ifeval`,
  and `mmlu`.
- `training_ops/` holds the tools that monitor and control training runs.
- `.agents/skills/` holds the repository's Codex skills.

## Training runtime

Native runs use a separate PRIME-RL checkout on the configured node. The node
inventory in `configs/nodes.toml` records hosts and the trainer, policy, and judge
roles for each run. This repository does not include the PRIME-RL checkout.

Use `uv run training-ops --help` to list the local commands. Read `AGENTS.md`
and the `training-ops` skill before live operations.

These commands use the active run unless a run or host is specified:

```text
uv run training-ops nodes [list|add|use|rm] [NAME]
uv run training-ops check [HOST|RUN] [--pin]
uv run training-ops status [--run RUN] [--json]
uv run training-ops watch [--run RUN] [--every SECONDS]
uv run training-ops logs train|orch [--run RUN] [-n LINES] [--follow]
uv run training-ops debug inference [--run RUN] [--deep] [--probe]
uv run training-ops start RUN --config DIR
uv run training-ops stop [--run RUN]
uv run training-ops push FILE [--node HOST] [--to ABSOLUTE_PATH]
```

Read commands accept `--json`. `nodes add` uses repeated `--set KEY=VALUE`
arguments with TOML values. `nodes use` selects a registered host or run.
`check --pin` records machine and boot identity; live actions refuse an identity
change. `start` requires a registered run and refuses when the configured
`output_dir` parent differs from the host's `runs_dir`. The directory
`configs/inkling-decensor-r5-levels/` has no `rl.toml`, so
`start --config` on it fails until `rl.toml` is added.

`status` measures training progress and recorded rollouts, not inference
versions or optimizer consumption. `debug inference` prints service replies
with schema `UNCHECKED`; the optional generation comparison is not a verdict.
Exit codes are 0 for success, 1 for a measured fault, 2 for a configuration
error, and 3 when the command cannot measure its result.

## Tests
Run these commands from the repository root; each project uses its own environment.
- `uv run --extra test python training_ops/tests/run_local.py`
- `uv run --project environments/decensor-envs/decensor-levels --extra test pytest environments/decensor-envs/decensor-levels/tests`
- `uv run --project environments/decensor-envs/decensor-table --extra test pytest environments/decensor-envs/decensor-table/tests`
- `uv run --isolated --no-project --with-editable 'environments/general-agent[test]' pytest environments/general-agent/tests`
The general-agent command currently fails because its resolved `verifiers` dependency has no `verifiers.types`.

## Legacy source archive

The remote-tracking branch `github/archive/prime-rl-legacy-20261103` preserves the
full repository tree at commit `815a718dd12fbb3da001ed800b5b23b1b803851e`. It
contains the legacy PRIME-RL source and patch files with the Dockerfile. It also
retains the remote-node and FP8 code.

The current branch no longer contains the legacy source directory, historical
patch directory, Prime RL runtime patches, or Dockerfile. Use the archive branch
to inspect those files and their original build instructions. The archive does
not record the upstream revision used to build the old GLM-5.2 image.

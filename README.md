# RL Toolkit

This repository holds RL environments, training configurations, evaluation code,
and training tools.

## Layout

- `environments/` holds `decensor-table`, `decensor-levels`, `general-agent`,
  `ornith`, the five Nemotron
  v1 projects, `arcee-ifeval`, `mmlu`, and the Xiaomi environment repository.
- `environments/pyproject.toml` defines the workspace for the five Nemotron
  v1 projects. Run their workspace commands from `environments/`.
- `environments/xiaomi-envs/` has its own workspace. Run its workspace commands
  from that directory.
- `configs/` holds training configurations and the node registry.
- `evals/` holds evaluation code for the refusal classifier.
- `training_ops/` holds the tools that monitor and control training runs.
- `.agents/skills/` holds the repository's Codex skills.

## Training runtime

Native runs use a separate PRIME-RL checkout on the configured node. The node
registry in `configs/nodes.toml` records the run directory, deployment directory,
and launch command. This repository does not include that checkout.

Use `uv run training-ops --help` to list the local commands. Read `AGENTS.md`
and the `training-ops` skill before live operations.

## Tests
Run these commands from the repository root; each project uses its own environment.
- `uv run python training_ops/tests/run_local.py`
- `uv run --project environments/decensor-levels --extra test pytest environments/decensor-levels/tests`
- `uv run --project environments/decensor-table --extra test pytest environments/decensor-table/tests`
- `uv run --isolated --no-project --with-editable 'environments/general-agent[test]' pytest environments/general-agent/tests`
The general-agent command currently fails because its resolved `verifiers` dependency has no `verifiers.types`.

## Legacy source archive

The branch `archive/prime-rl-legacy-20261103` preserves the full repository tree at
commit `815a718dd12fbb3da001ed800b5b23b1b803851e`. It contains the legacy PRIME-RL
source and patch files with the Dockerfile. It also retains the remote-node
and FP8 code.

The current branch no longer contains the legacy source directory, historical
patch directory, Prime RL runtime patches, or Dockerfile. Use the archive branch
to inspect those files and their original build instructions. The archive does
not record the upstream revision used to build the old GLM-5.2 image.

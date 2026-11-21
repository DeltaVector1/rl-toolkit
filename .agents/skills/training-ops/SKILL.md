---
name: training-ops
description: Inspect, monitor, deploy, and repair this repository's distributed RL runs with training_ops. Use for run starts, stops, status, timing, reward, and inference health.
---

# Training operations

Use `uv run training-ops` or the package's `status()`, `check()`, and `nodes()`
functions. Do not make another SSH helper. Use `--help` for arguments.

## Select the task

- **Inspect:** Start with `uv run training-ops status`. This checks training
  progress and recorded rollouts, not inference versions or optimizer
  consumption. Use `logs train` or `logs orch` for the relevant log.
- **Monitor or report measurements:** Read the measurement section in
  [rules.md](references/rules.md). Run `watch` in the foreground.
- **Deploy, start, stop, or repair:** Read [rules.md](references/rules.md).
  Use `push`, `start`, or `stop` for the authorized action. The CLI has no
  automatic repair, general remote shell, or adapter-resume command.
- **Diagnose a reported fault:** Read its section in
  [errors.md](references/errors.md). Diagnosis alone does not permit a repair.

## Commands

The active run maps its trainer, policy, and judge to explicit hosts and roots.
An unavailable role remains unavailable in the result.

```text
uv run training-ops nodes [list|add|use|rm] [NAME] [--set KEY=VALUE]
uv run training-ops check [HOST|RUN] [--pin]
uv run training-ops status [--run RUN]
uv run training-ops watch [--run RUN] [--every SECONDS]
uv run training-ops logs train|orch [--run RUN] [-n LINES] [--follow]
uv run training-ops debug inference [--run RUN] [--deep] [--probe]
uv run training-ops start RUN --config DIR
uv run training-ops stop [--run RUN]
uv run training-ops push FILE [--node HOST] [--to ABSOLUTE_PATH]
```

Read commands accept `--json`. `nodes add` takes TOML values in repeated
`--set` arguments. `nodes use` selects a registered host or run.
`check --pin` writes machine and boot identity after a successful probe; it
does not turn an unknown health result into a pass.
`debug inference --deep` hashes published adapter files. `--probe` compares a
fixed prompt on the base model and alias; this is a signal, not a verdict.
Service-reported versions remain raw with schema `UNCHECKED`.
Exit codes are 0 for success, 1 for a measured fault, 2 for a configuration
error, and 3 when the command cannot measure its result.

## Configuration and evidence

Read `configs/nodes.toml` when selecting a host, path, port, container, or
mount. It is the only host inventory. `[host.NAME]` records host settings;
`[run.NAME]` maps the run roles; `[guard].blocked` excludes hosts.
Do not guess missing configuration or hard-code hosts or replica counts.
Read the selected run configuration and
[acceptance gates](../../../docs/reference.md#acceptance-gates) before a live
training test or start. Search the relevant entry point and its imports
when source inspection is needed; a status check does not need a source audit.

Put runtime scripts under `training_ops/runtime/`. `native_run.py` launches
native runs under a lock. The retained `china/` and `h200/` scripts are
historical paths, not evidence of the current serving start path. Inspect that
path on an approved live node before changing or removing those scripts.
A repository edit does not prove that a running process loaded it. Verify
the loaded revision and mounted source in a separate approved live check.

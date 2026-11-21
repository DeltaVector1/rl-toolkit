# Operation rules

## Authority and safety

Repository safety limits in `AGENTS.md` apply. Also exclude every host in
`guard.blocked` in `configs/nodes.toml`. Never forward `PRIME_BATCH_CACHE`.
Use one operator for a live test. Do not edit its source during the test.

Use only the approved run name, settings, and live actions. Stops, restarts,
repairs, and setting changes need the owner's task-specific approval; do not
ask again for actions already approved. Repair only the reported fault.
The CLI has no automatic repair command.

## Deploy and start

Before a deploy or start, verify the required source files and recursive
imports, mounts, patches, remote file modes, and exact container identities
together. Check cleanup targets before a restart. `push FILE --node HOST
--to ABSOLUTE_PATH` copies one file; it does not verify mounts or restart
services. A changed file must be mounted or installed on each affected host.

Use `start RUN --config DIR` with the approved registered run and configuration.
The run config's `output_dir` determines the run directory. Its parent must
equal the trainer host's `runs_dir`, and the result must equal the registered
trainer root. A mismatch intentionally refuses the launch; do not change
inventory just to bypass the check.

Before a live action, use an approved `check --pin` to record the machine and
boot identity. `start`, `stop`, and `push` recheck that identity. A changed
identity requires review before another pin. `stop` also checks the recorded
process start time and process group, then reports stopped and surviving
processes. Keep logs and checkpoints.

The CLI does not implement adapter-only resume. Do not silently substitute a
cold start. A separate approved resume procedure must agree on the next batch
and stable policy, reject active cached rollout binaries, and report optimizer
resets. Preserve useful adapter partials and stable adapters unless corrupt.

Apply the [acceptance gates](../../../../docs/reference.md#acceptance-gates).
Record the first failure and measured state.
A permitted isolated rollout replacement is not a run stop.
Do not hide terminal failures with more retries. After a source fix, review
its checks and verify the accepted commit before another live test.
A cached adapter does not qualify a new update, transfer, load, or parity path.
Treat a separate remote command as a write unless it is clearly read-only.

## Measurements and monitoring

Use `uv run training-ops watch` in the foreground for the requested duration.
Set `--every` to 600 seconds or less; do not use a background thread or process.
The command stops with a nonzero exit on a measured fault or an unknown result.
`status` does not prove optimizer consumption, serving versions, or learning
quality. `debug inference` prints unverified serving replies; a generation
comparison is a signal, not a verdict.

Report trainer compute, rollout collection, waiting, judging, adapter
preparation, transfer, loading, and full-weight transfer separately. Separate
adapter gather, write, and compression when measured. Do not add overlapping
times. Label estimates. A network timeout is a failed test: report bytes,
elapsed time, and errors before giving a cause.

Warn before copying the 755,632,050,320-byte GLM model (about 704 GiB). Keep its
copy time separate from training, adapter, and rollout time. Report reward
changes only from a separate measurement with its data, code, and uncertainty.

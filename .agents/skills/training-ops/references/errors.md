# Known errors

Use the matching section for a reported fault and follow
[operation rules](rules.md) before a repair.

## Inference does not generate

A model-list response does not prove generation. Use `debug inference` for
raw service replies. An approved `--probe` sends a fixed generation request;
its result does not prove the loaded adapter version. Inspect the serving
process and supervisor before a separately approved restart.

## A supervisor stopped

Use `status` and the relevant `logs` command. Inspect the exact supervisor in
an approved live check. The CLI does not inspect arbitrary supervisors or
automatically restart them.

## A trainer worker stopped

Use `logs train` to find the first worker error. Do not restart one worker.
The CLI has no adapter-only resume. A separate approved resume must check saved
state and report any optimizer reset; do not select a fresh run silently.

## Rollouts stop at the end of a batch

A rollout wall timeout is terminal for that attempt, not a network retry.
Incomplete groups must not mix policy versions. Use only the existing group
replacement rules and stop gates in the
[acceptance gates](../../../../docs/reference.md#acceptance-gates).
Do not raise retry counts to hide a fault.

## Adapter update does not finish

Use `debug inference --deep` to inspect publication evidence and raw service
replies. Rollout adapter versions remain unknown because no trace field is
verified. The service schema is `UNCHECKED`, so do not infer loaded identity
from an unverified field. Record the failed stage before a separately approved
repair.

## GPU memory allocation fails

Record the first failed rank, requested bytes, free bytes, and reserved unused
bytes. A single retry after releasing unused allocator cache is allowed only
where the source implements it. A second failure is terminal.

## Host memory is low

Check `ac_offloading` against the approved configuration. Do not change it
without authority or call high host-memory use an accounting error.

## A source change has no effect

Verify the loaded revision and mounted source in a separate approved live
check. `push` alone does not reload a process. Do not copy container source
into the repository.

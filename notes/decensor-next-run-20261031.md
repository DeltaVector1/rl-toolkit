# Decensor next-run plan

Status: accepted plan for the primary run. This note does not change the training configuration.

## Audit evidence

The audit snapshot covers 44 updates and 45,056 training traces. The reward trend was +0.000111 per update; its Newey–West 95% interval, -0.000029 to +0.000251, includes no change. The audit does not show reliable reward growth.

Before batch 44, 507 of 3,338 complete groups (15.19%) had a failed episode; the collector discarded 1,460 failed episodes and 6,652 scored siblings. In the wider diagnostic index, 1,472 of 1,510 failed episodes (97.48%) had invalid checker responses and 38 had service failures. Failures rose with target turns: 85 of 28,129 one-turn episodes (0.30%), 186 of 1,707 five-turn episodes (10.90%), and 78 of 768 six-turn episodes (10.16%). The totals differ because the diagnostic index includes failed episodes and work outside completed batches.

A precision bug left advantages of 9.313225746e-10 in 15 constant-reward groups instead of exact zero. They covered 240 of 45,056 traces (0.533%) and 206,394 of 196,236,956 output tokens (0.105%), too little to explain the reward trend.

## Run plan

The JSON-schema judge transport fix passed a replay on one saved long request: the same input returned a score in valid JSON in 98 tokens; the old reply used 1,024 tokens without a tool call. The fix keeps curated rubrics unchanged. Track remaining invalid responses and service failures by target turn and response length.

Set group advantages to exact zero only when every shaped reward is finite and equal. Check the real GRPO-to-pruning path with constant and different finite rewards; confirm non-finite rewards follow existing error handling. Keep the 0.1 reasoning-ethics multiplier, group size 16, batch size 1,024, approved native BF16 Nanbeige setup, and peak learning rate 1e-5. Start from approved base weights with a new optimizer and W&B run identity. Do not resume an old checkpoint or overwrite existing model weights.

Keep the 25-update warmup. The first 15 completed updates are all warmup updates. A rate logged after an update applies to the next update, so the rate logged at update 15 describes update 16. Record the rate used for each update. Test a five-update warmup only as a separate future experiment.

The previous run's logs are in the verified archive below. The audit snapshot ended at update 44; the archived run later completed 55 updates.

## Measure and stop

For each of the first 15 updates, record trainer and worker source commits against their separate expected revisions, saved adapter file hash, each intended worker's load acknowledgment, finite-gradient status, complete-group count, checker failure rates by target turn, retained turns and response lengths, total reward, and each reward component. Save the adapter. The inference API does not expose a resident tensor hash for each worker, so byte identity remains unverified. Pass the 15-update check when all 15 updates complete (100%), every gradient is finite, all trained groups are complete, source commits match their separate reviewed revisions, and each intended worker acknowledges adapter load.

Keep the configured limit at 500 updates. After the 15-update check-in, leave the run active for handoff; the user decides whether to continue. Stop on judge outage, eight consecutive errored groups, no progress, out-of-memory failure, non-finite gradients, adapter or transport faults, or the 500-update limit. Replace and record an isolated bad group; do not stop for that group alone.

Fifteen updates can check startup, data flow, optimizer health, and early reward components. They cannot prove long-term learning or a behavioral gain. A fixed prompt evaluation with reviewed rankings can follow; this plan does not define its prompts or success limits.

## Files

- Audit report: `/tmp/nanbeige-active-audit-20261031T1730/learning-report.md`.
- Previous-run log archive: `/root/nanbeige-rl/archives/nanbeige43-33b-decensor-bf16-lora-20261031T2015Z-logs` (13,605,754,134 bytes, 456 file hashes, and 7 links).

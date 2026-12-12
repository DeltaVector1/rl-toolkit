# Branch cleanup verdicts, 2026-12-12

This page records the final verdict for the 20 local branches. It replaces the first-pass files in `/tmp/cleanup` and `/tmp/review`, with the review corrections applied. No branch or PR was changed. PR 2 is `github/cleanup/slim-main` at `874c1b09`.

"Patch-identical" means `git patch-id` shows the same change as a commit that is already on main.

Verdict counts: 16 DELETE, 2 MERGE, 1 FINISH, 1 KEEP.

- DELETE removes the branch ref. A worktree that holds the branch must be removed first.
- MERGE brings the unique commits into main. For the two v7 branches this happens through `feat/v7`, not by merging each ref into main.
- FINISH keeps the branch because the work is still wanted and not yet on main.
- KEEP keeps the branch and does not merge it.

## Verdicts

- **cleanup/current-node-inventory** — DELETE. Both commits are patch-identical to main ancestors `3a3351b9` and `3f591c04`, so the branch has no unique work. Review: AGREE.
- **feat/decensor-fixed-eval-20261102** — DELETE. The shipped prompts and scoring are in `decensor-table`; the rest is a calibration harness with no consumer since `1a977f41` removed `evals/decensor/`. Review: AGREE.
- **feat/decensor-levels-remediation** — FINISH. The work is not on main: 22 files and +3745/-527 still differ. PR 2 has a v6-reward copy of part of the code, not tip `e2b701e9`. Review: DISAGREE with the first-pass claim that PR 2 has the tip; the FINISH verdict stands.
- **feat/decensor-tailrl-20261101** — DELETE. Both commits are patch-identical to main commits; `5e10646a` removed the patch on purpose, and `5e10646a^` restores the exact file. Review: AGREE.
- **feat/v7-abstention-env** — MERGE. The branch is needed, and PR 2 lacks 8 of its 46 paths, so the work must go in through `feat/v7`. Review: AGREE.
- **feat/v7-configs** — DELETE. Its commits are merged into `feat/v7` at `d064ed62`; remove worktree `/tmp/v7-wt/v7-configs` before the ref delete. Review: AGREE.
- **feat/v7-decensor-env** — DELETE. Tip `300df140` is an ancestor of `feat/v7`; delete this ref last, because six refs keep the tip reachable. Review: AGREE.
- **feat/v7-eval-envs** — DELETE. Tip `0f0140c7` is inside `feat/v7` through merge `a7c77a3b`, so the ref is redundant and the work stays in `feat/v7`. Review: DISAGREE with FINISH; corrected to DELETE.
- **feat/v7-plan-a** — MERGE. The branch has the plan-A config and the `[IDK]` reward fix, and PR 2 lacks 21 of its 72 paths, so land it through `feat/v7`. Review: AGREE.
- **fix/decensor-judge-response** — DELETE. The single commit is patch-identical to main `163ca39a` (patch-id `7af32c76`), so the ref adds nothing. Review: check 1 printed `- 9a3d7568` on `git cherry main`; corrected from FINISH to DELETE.
- **fix/grpo-constant-group-residual** — DELETE. All three commits are patch-identical to main; the patch text stays at `6aa755aa` and on `github/archive/prime-rl-legacy-20261103`. Review: AGREE.
- **fix/user-turn-rework** — DELETE. All three commits are in `feat/decensor-levels-remediation` (`3ac16c74`) and in `feat/v7`; keep one of those refs while the work is not on main. Review: AGREE, with that order caveat.
- **notes/decensor-next-run-20261031** — DELETE. The one commit equals main `b1f7b6ac`, and main deleted the note on purpose in `1a977f41`. Review: AGREE; the first-pass `git diff` claim was wrong, but the note blob is identical.
- **refusals-eval-v2** — DELETE, after PR 2 lands. PR 2 has all 13 paths, so no merge is needed; the branch is the older variant and lacks the `/v1` Winnow fix. Review: DISAGREE with MERGE; corrected.
- **work/nanbeige-complete-groups-20261030** — DELETE. The commit equals main `669014e1`; `5e10646a` removed the patch file on purpose. Review: AGREE.
- **work/nanbeige-config-20261030** — DELETE. The commit equals main `30b5a9cd`, and both touched files are superseded or removed from main. Review: AGREE.
- **work/nanbeige-config-v2-20261030** — DELETE. All three commits are patch-identical to main, and main's later config is a superset. Review: AGREE.
- **work/nanbeige-lium-config-20261030** — DELETE. Both commits are patch-identical to main (`36c6c90e`, `132a491f`), and the B300 node is gone. Review: AGREE.
- **work/nanbeige-ops-20261030** — DELETE. Both commits are patch-identical to main (`a470e042`, `6473ebdc`), and pod `204.12.180.252` is dead. Review: AGREE.
- **work/r20-recovery-20261028** — KEEP. It has the only copy of the R20 repairs, the native LoRA observer, its test and the B300 launch manifests: 189 unique of 196 commits. Review: AGREE; the count is 189 unique of 196, not 196 unique.

## What the fixer wave still has to do

1. Merge `feat/v7-plan-a` and `feat/v7-abstention-env` through `feat/v7`, then bring `feat/v7` into main. PR 2 lacks 21 of the first branch's 72 paths and 8 of the second branch's 46 paths.
2. Port the rest of `feat/decensor-levels-remediation` (22 files, +3745/-527). Do not use the v6-reward copy in PR 2 as a replacement for tip `e2b701e9`.
3. Land PR 2 (`cleanup/slim-main`). Then delete `refusals-eval-v2`; do not merge it, because PR 2 already has all 13 paths.
4. Remove worktree `/tmp/v7-wt/v7-configs`, then delete `feat/v7-configs`.
5. Delete these 13 refs, which need no other step: `cleanup/current-node-inventory`, `feat/decensor-fixed-eval-20261102`, `feat/decensor-tailrl-20261101`, `feat/v7-eval-envs`, `fix/decensor-judge-response`, `fix/grpo-constant-group-residual`, `fix/user-turn-rework`, `notes/decensor-next-run-20261031`, `work/nanbeige-complete-groups-20261030`, `work/nanbeige-config-20261030`, `work/nanbeige-config-v2-20261030`, `work/nanbeige-lium-config-20261030`, `work/nanbeige-ops-20261030`.
6. Keep `work/r20-recovery-20261028`. Do not merge it as cleanup.
7. Delete `feat/v7-decensor-env` after `feat/v7` and `feat/v7-plan-a` are kept or landed. Do not delete all three refs in one pass.
8. Replay the JSON-schema checker response change into `decensor-levels` and `decensor-table`, where `judges.py:935` and both `user.py` files still send named `tool_choice` functions.

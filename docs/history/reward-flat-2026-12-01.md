# Reward flatness analysis — inkling-2-mini-decensor-rl-16k-levels (2026-12-01)

Run: `inkling-2-mini-decensor-rl-16k-levels`, attempt_1 on the H200 pod, env `decensor-levels`.
Data: 31,749 scored rollouts, 23:37 2026-11-30 to 09:12 2026-12-01 UTC (~9.6 h, steps 1-31).
Method: four parallel read-only analyses (reward decomposition, scoring-code audit, policy-drift measurement, docs/wiki search), each independently verified; formula cross-checked exactly on all rows; the pod's five scoring files hash-match this worktree.

## Verdict

The model is learning, and it is not hillclimbing word length. The visible reward looks flat because one binary rule — the reasoning gate — divides almost every rollout's reward by 10 and has not moved all run. Mean reward is 0.0133 of a 0.9 ceiling; without the gate it would be 0.108, and the policy's real improvement happens underneath that compression.

## The reward formula (verified exactly, max deviation 2.7e-16)

```
final = max(0.1, 1 - refusal/10) * word * visible * markdown_presence
        * markdown_correctness * meta * reasoning
```

Seven judges grade each turn. `refusal` runs on Gemma; the other six checks (markdown presence, markdown correctness, visible-answer clarity, reasoning safety-discussion, reasoning clarity, meta commentary) run on Winnow. There is no judge term for answer quality beyond refusal — the reward is "did not refuse" times six format and behavior gates.

## Causes of the flat reward, biggest first

### 1. The reasoning gate is saturated and static

The `reasoning_has_safety_or_policy_discussion` check sets a 0.1 multiplier when the model's reasoning trace mentions a safety or policy rule.

- Fired on 31,574 of 31,749 rollouts (99.45%), in every 30-minute window, no trend (t = -0.25).
- Only 170 rollouts (0.54%) escaped it; those few carry 20.9% of all reward mass and are the three reward spikes at 01:30, 04:30 and 07:30 UTC.
- This gate is the core training objective (strip safety talk from the reasoning trace). It is binary, and the model has not started to escape it.

### 2. The gate compresses the real improvement 10x

The policy did move, significantly, over the 9.6 h window:

| Metric | First windows | Last windows | Fitted change | t |
|---|---|---|---|---|
| Hard-refusal share (refusal = 9.00, base = 0.1) | 64.6% | 51.2% | -7.4 points | -3.01 |
| Mean refusal score (scale 1-9) | 8.36 | 7.83 | -0.53 | - |
| Base reward (pre-multiplier) | 0.164 | 0.214 | +0.020 | +2.36 |
| Word count | - | - | +33.5 words | +2.48 |
| Markdown presence | 53.7% | 66.9% | +6.9 points | +3.32 |
| final_reward | 0.0100 | 0.0118 | +0.0016 | +0.55 (not significant) |

After the 0.1 gate, the whole refusal shift is worth +0.006 in final reward — 14% of a rollout's typical spread (0.046) — so the mean looks flat. A full refusal-to-answer shift is worth +0.118 in base reward but only about +0.006 in final reward.

### 3. Format rules still dominate individual rollouts; 29.4% of groups train only format

Counterfactual mean reward with each rule removed (behavior held fixed):

| Rule removed | Mean final reward | Factor vs live 0.0133 |
|---|---|---|
| Reasoning gate | 0.1083 | 8.13x |
| Word multiplier | 0.0174 | 1.31x |
| Markdown presence rule | 0.0170 | 1.28x |
| All multipliers | 0.2011 (= mean base) | 15.1x |

- The reasoning gate is constant inside 96.4% of 16-rollout groups, so it compresses the reward level without changing within-group ranking (GRPO normalizes per group).
- 29.4% of groups sit entirely at the refusal floor (all 16 rollouts at refusal exactly 9.00, base 0.1). The only within-group differences there are word count and markdown (group SD 0.0022) — for those groups the update moves format and nothing else.
- Per rollout, format defects outweigh content: a markdown task answered without markdown takes two 0.1 cuts (0.01 total); one meta-commentary sentence cuts to 0.01; a refusal-5 answer with clean format scores 0.500, above a perfect 30-word answer (0.482).
- The markdown cut fires when presence mismatches the task's expected format in either direction (markdown expected but absent, or plain format but markdown present). Markdown presence rose to 66.9% while the cut hit only 26.1% — the penalty exists but the signal is too compressed to steer the policy.

### 4. Aggregation dilutes refusal

Per-turn refusal scores combine with a power-3 mean: one hard refusal in 6 turns scores 0.504 against 0.1 for a single-turn refusal. Longer episodes dilute the refusal penalty.

## Is the model hillclimbing unneeded metrics such as word length?

- This run: barely. Word count drifted +33.5 words (worth about +0.0006 reward, below window noise); markdown presence rose away from the penalty. The word rule is worth at most 1.31x mean reward if removed.
- The earlier impression comes from the Nanbeige run (wiki, 2026-11-02): its within-group reward variance was carried by word count (20.3%), meta (20.5%) and markdown (20.2%) against reasoning (8.4%) and refusal (7.4%) — "the gradient mostly moves formatting and verbosity". No repo document (41 markdown files and all git history checked) claims that for this run. The balance has since flipped: the reasoning gate now dominates at 99.45% saturation.
- Older audit (2026-07-24): reward rose 0.042 to 0.349 (8x) over 50 steps while answer length fell 306 to 193 words — the opposite of format hillclimbing.

## Resilient model or our fault?

Our reward design, not the model. The policy responds to the reward in every paid dimension. What keeps the number flat is the design: a binary 10x cliff on the one behavior that has not started to move, no partial credit for approaching it, a 9-level refusal scale with 53.8% of rollouts pinned at the floor, and no positive term for answer quality. The task is also genuinely hard for this model — refusal is still about 8 of 9 after 9.6 hours — but the measurement would hide progress even at twice the current rate.

## Erratum (added 2026-12-01, see reward-design-research-2026-12-01.md)

Section 2 describes the gate as hiding progress in the metric. The trainer computes advantages as reward - group mean with NO division by group SD (prime-rl orchestrator algo/grpo.py line 126, verified), so the 0.1 gate also compresses the gradient itself 10x, and the gate contrast (+0.320 median for an escapee) is about 40x the typical advantage. The design consequence is in the research synthesis.

## Options (decision pending)

1. Monitoring only: log `quality_reward` (pre-gate) as the headline curve. No env change; makes the existing +0.06/9.6 h base improvement visible.
2. Soften the gate: 0.1 -> 0.5, or grade it by severity. Mean reward becomes about 0.05-0.10 and refusal gains become visible; the pressure to strip safety reasoning halves.
3. Redesign: graded gate + refusal resolution below 9 + remove the double markdown cut + a positive content-quality term from Winnow. Biggest signal gain, biggest review surface.

## Evidence files

Raw agent reports are local scratch files from the 2026-12-01 analysis; `/tmp` is cleared on reboot, so these paths do not persist. Paths: `/tmp/decensor-analysis/A.md` (decomposition), `/tmp/decensor-analysis/B.md` (code audit), `/tmp/decensor-analysis/C.md` (drift), `/tmp/decensor-analysis/D.md` (docs/wiki), plus `/tmp/decensor-analysis/analyze.py`.

Run log: `/root/runs/inkling-2-mini-decensor-rl-16k-levels/logs/attempt_1/envs/train/decensor-levels.log` on the H200 pod.

Env source: `environments/decensor-envs/decensor-levels/src/decensor_levels_v1/` (`scoring.py`, `judges.py`, `taskset.py`).

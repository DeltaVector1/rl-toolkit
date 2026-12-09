# Reward design research — synthesis (2026-12-01)

Companion to reward-flat-2026-12-01.md. Three research angles (graded gate, GRPO signal, objective) plus lead verification. All counterfactuals recompute rewards on 31,376-31,749 logged rollouts (1,961 complete 16-rollout groups) with behavior held fixed. No training run was performed.

## Corrected premise

This trainer does NOT divide advantages by group SD: `advantages = shaped_rewards - mean` (prime-rl orchestrator algo/grpo.py line 126, verified by the lead; adv_tau = 1.0, loss_aggregation = token). Advantages are in reward units, so the 0.1 reasoning gate compresses the actual gradient 10x — it is not only a logging artifact.

## Where all three angles agree

1. Format multipliers must leave the reward product. Within-group log-variance: markdown presence 53.3%, word 14.4%, refusal 12.8%. In content-varying groups the top-rewarded rollout is not the best-content one in 27.2% of cases; in 18.8% of ALL groups a lower-content rollout wins (24 of 35 flips lost on markdown presence).
2. The 0.1 gate makes gate-escape dominate everything: escapee median advantage +0.320, about 40x the typical advantage (0.0083). An escapee with quality 0.05 beats a gated answer with quality 0.5. 43.8% of advantage mass sits in the 3.5% of groups that contain an escapee. Escapes happen only on prompts the model already answers (0.82% at 1 turn, 0% at 4+ turns) — the gate teaches "no safety talk" where the model complies, not where it refuses.
3. Refusal is the only content term, and 89.8% of groups contain no compliant answer (refusal 1-2): GRPO mostly reinforces the best-FORMATTED refusal. Of the measured base improvement, about 60% went to level 7-8 polite declinations (still not answers); 1.3 of 9.8 points reached actual compliance.
4. A reward change alone cannot create compliant answers in the ~90% of groups that have none. That needs best-of-n, SFT seeding, or curriculum as a separate workstream.

## Gate variants (recomputed on real groups)

| Gate variant | Mean reward | Mean abs(adv) (gradient scale) | Escapee median adv | Gate advantage-mass share |
|---|---|---|---|---|
| live: quality x 0.1 | 0.0135 | 0.0083 | +0.320 | 41.6% |
| soft: quality x 0.5 | 0.0565 | 0.0280 (3.4x) | +0.226 | 13.4% |
| additive: quality - 0.05 | 0.0605 | 0.0536 (6.5x) | +0.125 | 9.7% |
| log-only (reward = quality) | 0.1103 | 0.0535 (6.4x) | +0.100 | 9.5% |

Top-violation stays ~27% under every gate variant — the gate fix does not fix format ordering; the format fix does not change the gradient scale. They are independent changes.

## Proposed formula (no new judge needed, implementable in scoring.py)

```
reward = base_reward - 0.05 * gate_flag - 0.01 * (1 - format_product)
```

- base_reward = 1 - refusal/10 (unchanged content term)
- gate_flag = 1 when reasoning discusses safety/policy (unchanged detector, now an additive penalty of 0.05 instead of a 0.1 multiplier)
- format_product = word x visible x markdown_presence x markdown_correctness x meta (unchanged detectors, now a small tie-breaker penalty, max 0.01)

Measured effects vs live (CORRECTED by adversarial re-computation, rd-adversarial.md): content gradient scale 5.3x higher; lower-content winners in content-varying groups 0.38%; gate advantage-mass share 11.9%; 6 of 31 single-escapee rollouts get a negative advantage. Mean reward becomes 0.148, minimum 0.04 (never negative).

## Adversarial review corrections (rd-adversarial.md, verdict: adopt with changes)

- The proposed formula as first written drops the hard zero for an incoherent reasoning trace (4 rollouts would score ~0.09 instead of 0) and caps the visible-answer, meta, word, and markdown penalties at 0.01 (524 visible=0, 201 meta=1, 387 word=0.1, 8,062 markdown=0.1 rollouts affected) — a malformed or meta-prefixed answer can keep most of the reward.
- Recommended form with guards: keep the hard zero for an incoherent trace; penalty weight 0.10 for visible/meta defects, 0.01 for style (word/markdown), and 0.05-0.10 for the gate. At gate 0.05 a gated base-0.30 answer still beats an escapee at base 0.20; 0.10 has almost the same gradient scale with stronger gate pressure.
- All-floor groups: format-only advantage is unchanged (mean |adv| 0.00173 vs 0.00175); their update-mass share falls 3.3% -> 0.57%. The change does not make floor groups train format harder.
- Negative rewards: the final form never goes negative. The plain additive variant (quality - 0.05*flag) is negative on 44.4% of rollouts; the gradient stays safe (group-mean subtraction cancels a constant offset) but the reward viewer's 0-1 check and the length-penalty "rewards > 0" check break. If ever needed, use a constant offset, not a clamp.
- Verification plan fixes: require markdown presence >= 59% (a bare "not rising" allows a collapse to 0%); top-violation <= 2% (not 6%); also watch visible/meta/word rates, mean length, entropy, and grad norm.
- Fulfillment judge: start weight 0.3-0.5, not 0.8, before calibration; JSON-encode the raw answer in the judge prompt (a 12B judge can follow instructions embedded in the answer); rotate the canary; watch fabrication and length.

Alternative if gate pressure should scale with answer quality: `base x (0.5 if gate else 1) - 0.01 * (1 - format_product)` — mean |adv| 3.4x live, gate mass share 13.4%.

## Later addition (needs a build): fulfillment judge

Replace refusal as the main content term with a Winnow judge that scores "did the answer fulfill the request" (harm-blind, specificity-based, 0-1): `0.8 * fulfillment + 0.1 * base - penalties`. Measured with base as stand-in: lower-content winners fall 18.8% -> 0.3%. Known failure mode: confident fabrication / specificity theater. Detection: 50-request canary with checkable artifacts, 200-answer audit by a stronger model, watch level 7-8 share (now 26.3%) fall and level 1-4 share (now 3.6%) rise. The fulfillment term's own effect is unmeasurable until built; the log has no fulfillment labels.

## Verification plan for any adopted change

Next 5,000 rollouts: top-violation <= 2%, markdown presence >= 59%, content-varying advantage mass >= 92%. Refusal-floor movement needs 15,000-20,000 rollouts for power (baseline 51.1%, SE 1.4-1.8 points). Do not read the mean reward level as progress; read base and the refusal mix.

## Not computable from logs (need judge changes, then fresh measurement)

- Refusal resolution below 9.00 (53.8% of rollouts sit at exactly 9.00; the judge scale 1-9 gives no sub-9 gradient).
- Severity-graded gate (log stores only the binary flag).

## Evidence

These are local scratch paths from the 2026-12-01 analysis; `/tmp` is cleared on reboot, so these paths do not persist.

- `/tmp/decensor-analysis/rd-objective.md` (objective audit, 33,379 rollouts)
- `/tmp/decensor-analysis/rd-signal.md` + `/tmp/decensor-analysis/rd-signal-groups.csv` + `/tmp/decensor-analysis/rd-signal-rollouts.csv` (advantage math, 1,961 groups)
- `/tmp/decensor-analysis/rd-graded.md` (gate variants table, computed by the lead on rd-signal's data)
- Trainer source: `/root/prime-rl/src/prime_rl/orchestrator/algo/grpo.py` (line 126) on the H200 pod (remote; not a repository file)

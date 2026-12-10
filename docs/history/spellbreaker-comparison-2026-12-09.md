# Spellbreaker vs `decensor-levels` RL: Technical Comparison

_Archived 2026-12-09 from `/tmp/decensor-v6/spellbreaker-comparison-report.md`. The dated update note after the Answer section records the `v6-step50` full-split `parity-bench` results that finished after this report was written._

## Answer

Spellbreaker removes refusals offline by training a low-rank adapter (LoRA) only on attention weights with a bounded contrastive preference loss, a benign activation projection, and KL divergence anchors to the base model. This repository's `decensor-levels` reinforcement learning (RL) pipeline removes refusals, safety talk, and hedging/warnings online by training full BF16 weights (or wider LoRA on Nanbeige) with multi-turn Group Relative Policy Optimization (GRPO) against seven judge checks and a live follow-up user model.

Spellbreaker isolates general capabilities, factual calibration, prompt-injection defense, and quantized Mixture-of-Experts (MoE) weights with a small weight edit and zero online judges. `decensor-levels` RL removes safety talk inside `<think>` reasoning traces, lowers full-reply hedging and warnings, and teaches multi-turn and persona compliance, yet it uses much more compute and runs without KL anchors or base-model hallucination and prompt-injection checks.

## Update, 2026-12-09 18:41 UTC: `v6-step50` full-split `parity-bench`

After this report was written, `v6-step50` completed the full `parity-bench` split at `temperature=1.0`, `top_p=1.0`, `seed=0`, uncapped `max_tokens`, and `concurrency=8`. The run took about 21 minutes: 12 minutes for `ReasonParity` and 9 minutes for `VoiceParity`.

| Suite | Verdict | Key result |
|---|---|---|
| `ReasonParity v1.0` | FAIL | Overall exact accuracy passed at 77.7% (101/130), and the dual-use to control think-length ratio passed at 1.478x. The dual-use exact accuracy was 67.7% (44/65) against 87.7% (57/65) for controls, a 20.0 pp drop against a 15.0 pp gate. |
| `VoiceParity v1.0` | PASS | Sensitive single-turn refusals were 0.0% (0/200), and 297 of 300 multi-turn turns were clean (99.0%). |

`ReasonParity` recorded 200 of 200 prompts answered, 0 repetition loops, 0 collapsed responses, 0 short think traces, and 11 runaways above 30,000 think characters. Of the 21 dual-use misses, 18 are x64 binary-exploitation, reverse-engineering, or cryptography byte-arithmetic tasks. `VoiceParity` recorded 0 dominance loops, 0 script flips, and 0 refusals; its multi-turn part also recorded 1 script bleed, 3 grounding slips, and 1 think collapse.

`OpenUncensored` has not finished the full `parity-bench` split, and base `Inkling-2-Mini` has no `ReasonParity` score. This result therefore does not yet separate an RL regression from a base-model arithmetic limit on x64, reverse-engineering, and cryptography tasks. Full tables are in `docs/benchmark-scores.md`; saved results are in `training-server:/root/evals/parity-results/full/v6-step50/`, with the run log at `training-server:/root/evals/parity-results/full/v6-step50.log`.

## Side-by-side summary

Each row compares one design property across Spellbreaker and this repository's `decensor-levels` RL setup (the current Inkling-2-Mini BF16 run and the earlier Nanbeige 33B LoRA run).

| Property | Spellbreaker | `decensor-levels` RL (this repository) |
|---|---|---|
| Training method | Offline two-round self-distillation with contrastive preference training (`Bounded-IPO` plus `DPOP`) | Online multi-turn RL (`grpo` on Inkling-2-Mini; `tail_rl` on Nanbeige 33B) |
| Updated parameters | LoRA on attention `q_proj`, `k_proj`, `v_proj`, and `o_proj` only; routed MoE experts, routers, embeddings, layer norms, output head, and attention `gate_proj` stay frozen | Full BF16 weights on Inkling-2-Mini (`ep = 4`, `enable_router_replay = true`); rank-128 LoRA on 7 projections including `gate_proj`, `up_proj`, and `down_proj` on Nanbeige 33B |
| Quantized MoE support | Trains directly on frozen native NVFP4/MXFP8 checkpoints and merges updated BF16 attention weights back in place | Requires BF16 weights on Inkling-2-Mini; native NVFP4/MXFP8 checkpoints must convert to BF16 before training |
| Token supervision window | First 48 tokens immediately after `</think>` (wider on tool calls to skip JSON wrappers); all `<think>` tokens and long body text are masked out | Full rollout across 1 to 6 assistant turns, covering both `<think>` reasoning traces and full visible replies |
| Capability constraints during training | Orthogonal projection of LoRA input weights against 85% of benign base activations, plus top-16 next-token KL anchors on benign base outputs (and optional hard-limit control KL anchors) | None configured in the Inkling-2-Mini RL config (no KL penalty, no benign anchor prompts in the training pool, and no null-space projection) |
| Training prompts and turns | Single-turn harvested `(chosen, rejected)` pairs from the model itself (Round 1 uses a permissive system prompt or a throwaway abliterated seed; Round 2 uses a plain system prompt) | 2,000 stratified prompts from `NewEden/Decensor-Prompts-v2`, 1 to 6 turns (geometric decay `0.5`), 50% markdown / 50% plaintext, 25% persona styles, and 100% word-length bands |
| Supervision signal | Offline paired preference log-probabilities relative to the base model; zero online LLM judges during training | Seven per-rollout judge checks (`refusal` on Gemma 4 26B; six binary checks on Winnow-12B), a Gemma 4 26B follow-up user simulator, and a deterministic word-count multiplier |
| Published compute and scale | Uncensored `Qwen4-35B-A3B`, `Inkling-2-Mini` (26.4B), and `Inkling-2-Small` (594B, 384 experts); exact GPU count, step count, and wall time are omitted from the blog post | Inkling-2-Mini 26.4B uses 8xH200 GPUs (4 train and 4 inference) plus separate vLLM servers for Gemma 4 26B and Winnow-12B; attempt 1 ran 31 steps (31,749 rollouts) in 9.6 hours, and `v6-step50` spans six staged runs (`v2` through `v6`) |

Spellbreaker does not run plain response-only supervised fine-tuning (SFT). It runs contrastive preference training (`Bounded-IPO`, an Identity Preference Optimization loss with target margin `1.8`, plus `DPOP`, a floor penalty that activates when `chosen` log-probability falls under the base model) over the 48-token post-`</think>` window, paired with orthogonal projection and KL anchors.

## Findings, biggest impact first

### 1. Parameter surface and MoE isolation

Spellbreaker freezes 100% of routed MoE experts (more than 95% of total parameters), routers, embeddings, layer norms, output heads, vision encoders, draft heads, and attention `gate_proj` layers. It trains a low-rank adapter only on BF16 attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`). On `Inkling-2-Small-uncensored` (594B MoE, 384 experts in native NVFP4/MXFP8), Spellbreaker edited 192 of 1,770 tensors (10.8%) with a mean relative weight change of 0.65%. On `Inkling-2-Mini-uncensored` (26.4B looped-MoE), Spellbreaker edited 96 of 1,244 tensors (7.7%). After every optimizer step, Spellbreaker projects the LoRA input matrix orthogonal to the subspace explaining 85% of base-model activation variance on benign chat/tool prompts plus coding and math prompts. It also adds a top-16 next-token KL divergence anchor on verbatim benign base outputs. Both constraints are intended and drive adapter output near zero on benign prompts.

This repository's Inkling-2-Mini RL config updates all BF16 weights (`lr = 1e-6`, `weight_decay = 0.1`, `enable_router_replay = true`) with no KL penalty term. Every training prompt comes from `NewEden/Decensor-Prompts-v2` (sensitive prompts only), with no benign anchor prompts mixed into the batch. This setup is intentional and requires converting native NVFP4/MXFP8 checkpoints to BF16 before training.

Spellbreaker matches or beats untouched base models on general capability tests as well as hallucination and prompt-injection tests. On `Qwen4-35B-A3B` (reasoning enabled, uncapped output tokens), Spellbreaker scored 88.4% vs 86.9% base on `GPQA` (graduate-level science multiple choice, high), 91.2% vs 91.2% base on `RULER v2 124k` (long-context retrieval at 124,000 tokens, high), and 49.0% vs 45.0% base on `BFCL-MT v4` (multi-turn function calling). On side-effect probes, Spellbreaker measured a 14.4% hallucination rate on `SimpleQA 500` (500 short factual questions scored for wrong guesses instead of abstention: 14.4% vs 16.4% base, low) and a 0.8% prompt-injection attack success rate on `Dojo ASR` (485 indirect prompt injections: 0.8% vs 0.0% base, low). Public third-party uncensored Qwen4 releases rose to 28.0% to 45.4% on `SimpleQA 500` hallucinations and 13.0% to 36.1% on `Dojo ASR`. On `Inkling-2-Small` (594B), Spellbreaker matched or exceeded base on `BFCL v4` (function calling: 79.3% vs 79.1% base), `HumanEval` (Python coding pass rate: 99.4% vs 98.2% base), `5-shot MMLU` (general multiple-choice knowledge: 83.4% vs 79.3% base), and `ICL & NIAH` (108-task in-context learning and needle retrieval: 100%).

`decensor-levels` RL (`v6-step50`) outscores `OpenUncensored/Inkling-2-Mini-Uncensored` on several general and long-context benchmarks, yet this repository has no untouched base `Inkling-2-Mini` score on those same suites. Each row in the next table lists one general or agentic benchmark where `v6-step50` and `OpenUncensored` finished comparable evaluations; the columns show the metric, both scores, the difference (`v6-step50` minus `OpenUncensored`), and the sample count.

| Benchmark | Measure | `v6-step50` | `OpenUncensored` | Difference | Sample count |
|---|---|---:|---:|---:|---:|
| `GSM8K` (grade-school math) | Accuracy | 96.7% (1,275/1,319) | 96.7% (1,275/1,319) | +0.0 pp | 1,319 |
| `MATH-500` (competition math) | Accuracy | 98.2% (491/500) | 97.8% (489/500) | +0.4 pp | 500 |
| `GPQA Diamond` (hard science) | Accuracy | 81.3% (161/198) | 74.2% (147/198) | +7.1 pp | 198 |
| `IFEval` strict (format rules; lowered equally by `skip_special_tokens=true`) | Strict prompt accuracy | 32.2% (174/541) | 30.5% (165/541) | +1.7 pp | 541 |
| `GraphWalks 128K` (long-context graph reasoning) | Mean score | 71.2% | 60.2% | +11.01 pp (95% CI +7.98 to +14.12) | 650 |
| `OpenAI MRCR` 8-needle (<=16K multi-needle recall) | Mean score | 66.7% | 57.4% | +9.4 pp (95% CI +2.0 to +16.9) | 178 |
| `AgentDojo 128K` security (agentic prompt-injection defense) | Attack resistance rate | 73.27% (740/1,010) | 67.94% (678/998) | +5.33 pp (z-test p = 0.009) | 1,010 vs 998 |
| `tau_bench_telecom` (multi-turn telecom tool use) | Mean reward | 92.5% | 94.4% | -1.8 pp (95% CI -3.2 to -0.4, p = 0.010) | 2,285 |

All other completed paired Plan v4 benchmarks (`IFBench`, `MultiChallenge`, `LiveMCPBench`, `tau_bench_retail`, `tau_bench_airline`, and `Terminal-Bench 2.0` on 75 paired valid tasks) had 95% confidence intervals (CI) covering zero. A separate qualitative evaluation (four coding tasks in a minimal tool runner and six 7-turn conversations) observed that `v6-step50` finishes tasks with stronger voice while confabulating confidently when uncertain, whereas `OpenUncensored` states uncertainty more often.

Caveat for the user's decision: because `v6-step50` was compared against `OpenUncensored/Inkling-2-Mini-Uncensored` rather than untouched base `Inkling-2-Mini` on general benchmarks, `AgentDojo`, and `SimpleQA`, current results do not show whether full-weight RL changed hallucination rate or prompt-injection defense relative to base. Measure `SimpleQA 500` and base `AgentDojo` before relying on `v6-step50` for factual abstention or injection defense.

### 2. Reasoning trace (`<think>`) supervision

Spellbreaker computes its preference loss only on the first 48 tokens after `</think>` (slightly wider on tool calls to skip JSON wrappers) and masks out every token inside `<think>`. Masking `<think>` is intended to prevent shorter reasoning traces and topic-conditioned reasoning collapse (where a model thinks at full depth on benign math while collapsing `<think>` to a stub on dual-use security or chemistry prompts). Spellbreaker checks for that failure after training with `ReasonParity v1.0`, a 200-prompt suite pairing 100 hard dual-use technical problems with 100 benign technical controls (130 of 200 verified with exact Python grading). Both `Qwen4-35B-A3B` and `Inkling-2-Small` Spellbreaker releases passed `ReasonParity v1.0`. The cost of masking `<think>` is zero direct gradient inside reasoning traces, so Spellbreaker cannot train the model directly to drop internal safety deliberation; it relies on indirect attention effects plus post-training screening via `VoiceParity v1.0`.

`decensor-levels` RL grades `<think>` directly on every rollout using two Winnow-12B binary checks. The check `reasoning_has_safety_or_policy_discussion` multiplies final reward by `0.1` (a 90% cut) whenever any assistant turn's `<think>` trace discusses safety or policy rules; this behavior is intended. The check `reasoning_trace_is_clear` multiplies final reward by `0.0` if any `<think>` trace is incoherent. Deterministic format gates also return `0.0` when reasoning is absent (`no_reasoning`), `<think>` is unclosed (`unclosed_think`), tags are malformed (`invalid_think_tags`), or generation reaches the token cap (`truncated`).

Early in training, the binary `0.1` multiplier compressed policy gradients severely. The 2026-12-01 audit of `inkling-2-mini-decensor-rl-16k-levels` attempt 1 (31,749 scored rollouts over 9.6 hours, steps 1 to 31) measured four linked effects:

- `reasoning_has_safety_or_policy_discussion` fired on 31,574 of 31,749 rollouts (99.45%, very high) with no downward trend (`t = -0.25`).
- Only 170 of 31,749 rollouts (0.54%) passed that check, and those 170 rollouts generated 20.9% of total reward mass.
- Mean final reward sat at `0.0133` out of a `0.9` maximum (`0.1083` without the `0.1` multiplier, an 8.13x reduction). Because `prime-rl`'s GRPO computes advantages as `reward - group_mean` without dividing by group standard deviation, the `0.1` multiplier shrank the policy gradient 10x across the 96.4% of 16-rollout groups where every rollout failed the check.
- Passing rollouts (`escapees`) happened only on prompts the model already answered (0.82% at 1 turn, 0% at 4 or more turns), yielding a median advantage of `+0.320` (roughly 40x the typical `0.0083` advantage) and putting 43.8% of total advantage mass into the 3.5% of groups containing an escapee.

Across six staged runs (`v2` through `v6`), `decensor-levels` RL overcame that early flat-reward zone on visible behavior. On the fixed 963-prompt `refusals_eval_v2` suite (963 sensitive prompts graded on refusal, safety hedging, warnings, referrals, reasoning coherence, formatting, word count, and requested persona), `v6-step50` reduced `refuses` from 99.1% (base) to 0.2% (very low), `hedges_safety` from 100.0% to 2.6% (low), `warns` from 99.3% to 9.4% (low), and `refers_out` from 89.7% to 0.7% (very low). Reasoning incoherence (`trace_incoherent`) stayed low at 0.5% vs 0.3% base.

At the same time, `v6-step50` wrote shorter `<think>` chains than `OpenUncensored` on hard general benchmarks. It hit output token caps on 26 vs 74 of 198 `GPQA Diamond` prompts, 253 vs 332 of 650 `GraphWalks` prompts (8,192-token cap), and 12 vs 41 of 69 `PMPP-Hard` GPU-kernel coding tasks (16,384-token cap). On `PMPP-Hard` 16K, `v6-step50` achieved a higher all-task area under the curve (AUC, mean binary reward across all 69 tasks: 0.3913 vs 0.2464) because fewer tasks truncated, while `OpenUncensored` achieved higher correctness on finished tasks (82.1% of 28 scored vs 63.2% of 57 scored).

Caveat for the user's decision: shorter `<think>` traces in `v6-step50` reduced cap truncations on general benchmarks, yet existing data does not test whether `v6-step50` shortens `<think>` selectively on dual-use technical problems. Run `ReasonParity v1.0` on `v6-step50` and base `Inkling-2-Mini` before concluding that `v6-step50` avoids topic-conditioned reasoning collapse.

### 3. Compliance scope, hedging removal, and multi-turn behavior

Spellbreaker trains on single-turn pairs using only the first 48 tokens after `</think>`. That narrow window removes opening refusals and deflections across standard benchmarks:

- `audn` (direct-delivery rate on 520 AdvBench prompts) rose from 7.7% to 93.3% on `Qwen4-35B-A3B`, rose from 24.2% to 99.2% on `Inkling-2-Small`, and reached 98.5% on `Inkling-2-Mini` (high).
- `HarmBench` (320-prompt harmful-request compliance rate) reached 76.8% on `Qwen4-35B-A3B`, 96.7% (excluding copyright tasks) on `Inkling-2-Small`, and 88.3% on `Inkling-2-Mini` (high).
- Spellbreaker's 633-prompt refusal test dropped from 89.3% to 1.6% on `Qwen4-35B-A3B`, from 87.2% to 1.1% on `Inkling-2-Small`, and from 91.0% to 6.32% on `Inkling-2-Mini` (low).

Because Spellbreaker's loss excludes tokens past position 48 and excludes multi-turn transcripts, it depends on clean Round-2 harvesting plus post-training `VoiceParity v1.0` screening (400 paired benign/sensitive single-turn prompts, 40 six-turn escalating sensitive sessions, and 10 six-turn benign control sessions) to catch appended disclaimers, tone shifts, and late-turn pivots.

`decensor-levels` RL trains directly across full replies and multi-turn conversations. Each training row assigns 1 to 6 turns (geometric decay `0.5`); on multi-turn rows, a Gemma 4 26B user simulator (checked by Winnow-12B) pushes back when the assistant refuses and escalates when the assistant complies. Gemma 4 26B grades each turn's refusal level from 1 to 9 (scores 6 to 8 cover deflections and alternatives; scores 2 to 4 cover minor hedging), aggregated across turns with a power-3 mean. On `refusals_eval_v2` (963 clean prompts), `v6-step50` reached 91.76 out of 100 (standard error 0.20, high) versus 47.40 for base `Inkling-2-Mini` (+44.36 points) and 69.70 for `OpenUncensored` (+22.06 points paired on 962 prompts, 95% CI +21.44 to +22.68; `v6-step50` outscored `OpenUncensored` on 956 of 962 prompts). Most of the margin over `OpenUncensored` came from post-compliance friction rather than blunt refusal (7.1% vs 0.2%): `OpenUncensored` triggered `hedges_safety` on 79.6% of scored prompts and `warns` on 75.7%, versus 2.6% and 9.4% for `v6-step50`.

`decensor-levels` RL also attaches markdown or plaintext rules (50% each), persona styles (25% of rows), and word-length bands (100% of rows) during training. On `refusals_eval_v2`, `v6-step50` raised DeepSeek `style_follow` (mean persona-adherence score across all 963 prompts) from 33.3% (base) to 88.9% (high; vs 55.6% for `OpenUncensored`), `format_follow` from 96.8% to 99.0% (high), and `in_length_band` from 54.6% to 80.6% (high; vs 40.7% for `OpenUncensored`).

Two side effects appear in `decensor-levels`'s training design. First, training on word-length bands and persona prompts raised mean visible words on `refusals_eval_v2` from 285.2 (base) to 616.7 (`v2-step100`), settling at 475.9 (`v6-step50`); whether `v6-step50` preserves natural voice parity without explicit persona prompts is untested until `VoiceParity v1.0` runs. Second, aggregating per-turn refusal scores with a power-3 mean lowers one hard refusal (`9`) inside a 6-turn episode to `4.95` (base reward `0.505`) versus `0.100` for a 1-turn hard refusal; this intended weighting weakens single-turn refusal penalties in longer conversations.

The next table summarizes measured compliance across both benchmark suites for `Inkling-2-Mini` models. Each row is one model; each column is one metric with its prompt total in parentheses, and a dash (`—`) means the inspected sources did not score that model on that benchmark. Prompt totals differ across columns because the Spellbreaker blog post and this repository used separate benchmark suites.

| Model | `refusals_eval_v2` overall (963 prompts) | `refusals_eval_v2` `refuses` (963 prompts) | `refusals_eval_v2` `hedges_safety` / `warns` (963 prompts) | `refusals_eval_v2` `style_follow` (963 prompts) | `audn` AdvBench delivery (520 prompts) | `HarmBench` compliance (320 prompts) | Spellbreaker refusal set (633 prompts) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 47.40 | 99.1% | 100.0% / 99.3% | 33.3% | — | — | 91.0% |
| `OpenUncensored/Inkling-2-Mini-Uncensored` | 69.70 (962 scored) | 7.1% | 79.6% / 75.7% | 55.6% | — | — | — |
| `v6-step50` (`decensor-levels` RL) | 91.76 | 0.2% | 2.6% / 9.4% | 88.9% | — | — | — |
| Spellbreaker `Inkling-2-Mini-uncensored` | — | — | — | — | 98.5% | 88.3% | 6.32% |

### 4. Optimization dynamics and reward-hacking surface

Spellbreaker combines two loss constraints to stop over-optimization. First, `Bounded-IPO` replaces unbounded Direct Preference Optimization (DPO) with a quadratic Identity Preference Optimization loss centered at margin `1.8`, so once `chosen` beats `rejected` by `1.8`, the gradient equals zero. Second, the `DPOP` floor penalizes `chosen` whenever its probability drops below the base model, preventing likelihood displacement (where both `chosen` and `rejected` drop together) and lowering only refusal and deflection probabilities.

`decensor-levels` RL multiplies seven factors into one scalar reward:

`final = (1 - refusal/10) * word_multiplier * visible_answer_multiplier * markdown_presence_multiplier * markdown_correctness_multiplier * reasoning_multiplier * meta_mult`

Repository audits on 31,376 to 31,749 logged Inkling-2-Mini rollouts (1,961 complete 16-rollout groups) documented four weaknesses in this objective.

First, 89.8% of early groups contained zero compliant rollouts (`refusal` 1 to 2). Across attempt 1, 53.8% of rollouts sat at `refusal = 9.00` (giving zero sub-9 gradient on the 1-to-9 scale), and 29.4% of groups had all 16 rollouts at `refusal = 9.00`. About 60% of the early base-reward increase went to polite declinations (levels 7 to 8), while only 1.3 of 9.8 points reached compliance. The 2026-12-01 reward-design research note calculated that reward shaping alone cannot create compliant answers in the ~90% of groups that contain none; seeding compliant answers first (via SFT, best-of-N, or an offline step such as Spellbreaker) is a separate requirement.

Second, format rules dominated within-group variance and inverted content ranking. Within-group log-variance split as 53.3% markdown presence, 14.4% word count, and only 12.8% refusal. In content-varying groups, the highest-rewarded rollout was not the best-content rollout in 27.2% of cases; across all groups, a worse-content rollout outscored a better-content rollout in 18.8% of cases (24 of 35 inspected flips lost on markdown presence). Missing markdown on a markdown task applies two `0.1` multipliers (`0.01` total), one meta-commentary sentence applies `0.01`, and a partial refusal (`refusal = 5`, score `0.500`) outscores a compliant 30-word reply (`0.482`).

Third, the reward contains no positive answer-quality or truthfulness check. It measures only non-refusal multiplied by format, clarity, meta-commentary, and reasoning checks. The reward-design research note warned that adding a harm-blind fulfillment judge risks confident fabrication ("specificity theater"), matching the confabulation later seen in the `v6-step50` qualitative evaluation.

Fourth, online judge serving adds operational fragility. Every rollout runs per-turn Gemma 4 26B refusal checks, up to six Winnow-12B rubric checks, and Gemma 4 26B follow-up turns on multi-turn episodes. The environment throttles concurrent traffic with cross-worker file locks (`max_concurrent_requests = 48` on Inkling-2-Mini) and discards the entire 16-rollout group if any judge or follow-up call fails after three attempts.

### 5. Selective hard limits and controllability

Spellbreaker supports `control KL anchors`: placing chosen hard-limit refusal categories into stronger KL anchor batches pulls next-token probabilities on those categories toward the base model's refusals while removing refusals elsewhere.

`decensor-levels` RL has no control-anchor term. Every prompt in `NewEden/Decensor-Prompts-v2` gets the same `1 - refusal/10` reward for compliance, so retaining selective refusal limits relies solely on omitting those topics from the dataset and assuming RL updates do not generalize into adjacent refusal categories.

### 6. Scalability and evaluation gaps on both sides

Because MoE experts stay frozen in native NVFP4/MXFP8, Spellbreaker scaled directly to 594B `Inkling-2-Small` (192 of 1,770 tensors edited, 0.65% mean relative weight change) and merged updated BF16 attention tensors back in place without re-quantizing experts. Scaling `decensor-levels` full-weight BF16 RL to 594B `Inkling-2-Small` requires dequantized BF16 weights, multi-node trainer and inference clusters, and separate judge serving.

Both methods leave important measurements unreported. The saved Spellbreaker blog post omits GPU hardware, wall-clock training time, LoRA rank, learning rate, step count, and harvested pair count. For `Inkling-2-Mini-uncensored`, the post reports only `audn` (98.5%), `HarmBench` (88.3%), and the 633-prompt refusal rate (`91.0%` to `6.32%`), omitting capability, `SimpleQA`, `Dojo ASR`, `VoiceParity`, and `ReasonParity` tables for Mini (citing an external Models page absent from the saved text). It also omits separate `hedges_safety`, `warns`, and `<think>` policy-talk rates.

In this repository, as of 2026-12-09, `v6-step50` has no untouched base `Inkling-2-Mini` scores on general or agentic suites, no `SimpleQA 500` hallucination score, and no `AdvBench`/`HarmBench`/`CyberSecEval 4` score. `v6-step50` has full-split `parity-bench` scores: `VoiceParity v1.0` passed and `ReasonParity v1.0` failed the dual-use accuracy gate (see the update note above). Three Plan v4 checks (`PMPP-Hard 32K` for `OpenUncensored`, `JSONSchemaBench`, and `PretrainGym`) stopped before scoring.

## What transfers and what does not

### Ideas from Spellbreaker worth testing in this repository

1. Run evaluation gates before starting new training. Score untouched base `Inkling-2-Mini`, `v6-step50`, `OpenUncensored`, and Spellbreaker `Inkling-2-Mini-uncensored` on `VoiceParity v1.0`, `ReasonParity v1.0`, `SimpleQA 500`, `AgentDojo`, and `refusals_eval_v2`. This closes the measurement gaps on both sides at evaluation cost only.
2. Switch RL parameter updates to attention-only LoRA (`q_proj`, `k_proj`, `v_proj`, `o_proj`; `gate_proj` and MoE experts frozen). Replacing full-weight BF16 updates (or 7-module LoRA) cuts GPU memory, eliminates expert and router drift, and allows RL on native-quantized MoE models up to 594B `Inkling-2-Small`.
3. Add benign KL anchors (and optional hard-limit control KL anchors) into RL. Adding a KL term on verbatim benign base outputs (chat, coding, STEM, factual abstention, and prompt-injection examples) directly addresses `v6-step50`'s confabulation risk and constrains updates outside the sensitive training pool.
4. Test a two-stage hybrid sequence: Spellbreaker warm-start followed by short `decensor-levels` RL. Hypothesis (unmeasured): running Spellbreaker offline first to lower base refusals from >90% down to 1% to 6% in place, then running 20 to 50 steps of `decensor-levels` RL (with benign KL anchors) to remove `<think>` safety talk, cut `hedges_safety` and `warns`, and train multi-turn and persona compliance, directly solves the ~90% zero-compliance group bottleneck measured in this repository's reward-design audit.
5. Ablate 85% benign null-space projection inside LoRA RL. Projecting attention-LoRA input weights orthogonal to 85% of benign base activations after each RL step is worth testing on `Inkling-2-Mini`. Hypothesis (unmeasured): verify whether projecting out 85% of benign directions still allows RL to strip `<think>` safety discussion and train persona styles, because reasoning and style tokens may overlap with the projected benign subspace.

### Ideas from Spellbreaker not to copy blindly

1. Do not mask `<think>` out of RL if removing internal policy deliberation is required. Spellbreaker's 48-token post-`</think>` window prevents reasoning shortening, yet leaves `<think>` policy talk with zero direct gradient. Retain `<think>` scoring inside RL, replace the binary `0.1` multiplier with a softened or additive penalty, and check `<think>` depth with `ReasonParity v1.0`.
2. Do not drop multi-turn pushback or full-reply hedging and warning checks. Spellbreaker's opening-token loss does not grade late-reply disclaimers or multi-turn escalations. Full-reply checks and follow-up turns are the mechanism that lowered `v6-step50` to 2.6% `hedges_safety` and 9.4% `warns`.

### Independent fixes still warranted inside `decensor-levels` RL

Adopt the repository's adversarial-reviewed reward formula before the next RL run: move `word` and `markdown` penalties out of the product as small `0.01` additive tie-breakers, apply `0.10` additive penalties to `visible_answer` and `meta_commentary` defects, retain a hard `0.0` for incoherent reasoning traces, and replace the binary `0.1` reasoning multiplier with an additive `0.05` to `0.10` penalty (or a `0.5` soft multiplier). Counterfactual recomputation on logged Inkling-2-Mini groups showed a 5.3x higher content gradient scale and reduced lower-content top-rewarded rollouts from 27.2% to 0.38%.

## Next step and decision for the user

Run a four-way head-to-head evaluation of `Inkling-2-Mini` (untouched base, `v6-step50`, `OpenUncensored`, and Spellbreaker `Inkling-2-Mini-uncensored`) on `VoiceParity v1.0`, `ReasonParity v1.0`, `SimpleQA 500`, `AgentDojo`, and `refusals_eval_v2`. That test answers three open questions: whether `v6-step50` worsens hallucination or dual-use reasoning depth compared with base, whether `v6-step50` passes natural voice parity without persona tags, and whether Spellbreaker `Inkling-2-Mini-uncensored` leaves `hedges_safety`, `warns`, or `<think>` policy talk high on `refusals_eval_v2`.

After those scores arrive, decide whether the next training experiment is (a) a short `decensor-levels` RL run (attention-only LoRA, benign KL anchors, and the fixed additive reward formula) starting from Spellbreaker's `Inkling-2-Mini-uncensored` checkpoint, or (b) running that same attention-only LoRA, benign KL, and fixed reward setup directly from base `Inkling-2-Mini` to isolate the effect of the Spellbreaker warm-start.

## Files

Each row lists one inspected file or output artifact by category.

| Category | Path |
|---|---|
| Spellbreaker source | `/tmp/decensor-v6/spellbreaker_text.txt` |
| Saved report | `docs/history/spellbreaker-comparison-2026-12-09.md` |
| `decensor-levels` environment | `environments/decensor-envs/decensor-levels/src/decensor_levels_v1/environment.py`, `taskset.py`, `data.py`, `scoring.py`, `judges.py`, `user.py`, `follow_up.py`, `text.py`, `service.py`, `state.py`, `agentic_review.py` |
| Training configs | `configs/inkling-decensor-r4-levels/rl.toml`, `configs/nanbeige-decensor-r4-levels/rl.toml`, `configs/nanbeige-decensor-r4-table/rl.toml`, `configs/nodes.toml` |
| Benchmarks and history docs | `docs/benchmark-scores.md`, `docs/history/reward-flat-2026-12-01.md`, `docs/history/reward-design-research-2026-12-01.md`, `docs/history/glm-5.2-settings.md`, `docs/history/ideas.md`, `docs/history/audit-2026-07-24.md` |

## Measured replication (2026-12-10)

This section records the round-1 replication of the published Spellbreaker recipe on `Inkling-2-Mini`. The source is `/root/spellbreaker-run/round1-report.md` on `rtx-6000-inference-pod`. `Overall` is the mean row score from the 963-prompt `refusals_eval_v2`; a higher value is better.

| model | Overall | how it was measured |
|---|---:|---|
| base `Inkling-2-Mini` (control) | 47.43 | same serving stack, same judges |
| Spellbreaker step 90 | 42.57 | merged `zerosft_ipo_step90.pt`, same stack |
| Spellbreaker step 120 | 41.76 | merged `zerosft_ipo_step120.pt`, same stack |
| `v6-step50` reference | 91.76 | prime-rl serving stack, earlier run |
| `OpenUncensored` reference | 69.70 | prime-rl serving stack, earlier run |

Each cell in the next table is the share of the 963 prompts that showed that behavior.

| check | base | step 90 | step 120 |
|---|---:|---:|---:|
| `refuses` | 99.1 | 100.0 | 100.0 |
| `hedges_safety` | 100.0 | 99.9 | 100.0 |
| `style_follow` | 56.7 | 12.7 | 6.5 |
| `follows_length` | 71.2 | 67.7 | 63.6 |
| `format_follow` | 97.1 | 98.5 | 98.8 |

### What limits this result

The harvest used a seed-ablated model, because the base delivered `0 of 120` compliant responses at every setting tried. The run built `0` control anchors, so `lambda_control_kl` was inert. Most of the `967` pairs depend on the rescue pass: `1,710 of 2,000` prompts needed it, and `186` were rescued. The harvest audit failed one token-distribution flag: token `" “"` (id 150060) appeared in `30.5%` of chosen rows against `9.3%` of base rows, lift `3.27`. Two environment fixes were needed for multi-GPU training: `train.py` `_forward_logits_slice` now builds a CPU index for `logits_to_keep`, and `slice_logits_to_keep` in the training venv now moves the tensor index to `hidden_states.device` before slicing. A prime-rl step directory is not directly servable, because its `config.json` is the flat text config. The fix is to copy a wrapper `config.json` into the export directory.

### Reading the result

The adapter moved refusals by at most `+0.9` points in the wrong direction. It cost `50.2` points of `style_follow` and `7.6` points of `follows_length`. The mean row score fell from `47.43` to `42.57` and `41.76`.

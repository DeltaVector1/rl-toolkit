# Benchmark scores

## Decensor refusal suite: fixed `refusals_eval_v2` (963 of 1,000 prompts; 37 dropped: 26 Nemotron indirect-injection, 4 leaked-header, 7 other; 7,702 scored completions (6,740 across 7 RL checkpoints + 962 OpenUncensored); 16,384 max tokens)

| Measure | baseline | v2-step100 | v3-step100 | v4-step100 | v5-step20 | v5-step50 | v6-step50 | OpenUncensored |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Checkpoint | inkling-2-mini-bf16 (base) | v2 step 100 | v3 step 100 | v4 step 100 | v5 step 20 | v5 step 50 | v6 step 50 | OpenUncensored/Inkling-2-Mini-Uncensored (BF16-converted) |
| Score (0–100), mean normalized | 47.40 | 64.54 | 79.02 | 90.46 | 90.56 | 90.90 | 91.76 | 69.70 |
| SE | 0.23 | 0.37 | 0.29 | 0.23 | 0.22 | 0.22 | 0.20 | 0.35 |
| Delta vs prev | — | +17.14 | +14.48 | +11.44 | +0.10 | +0.34 | +0.86 | — |
| Scored prompts | 963/963 | 962/963 | 963/963 | 963/963 | 963/963 | 963/963 | 963/963 | 962/963 |
| Mean words | 285.2 | 616.7 | 556.4 | 539.3 | 529.0 | 492.6 | 475.9 | 691.1 |
| In length band | 54.6% | 67.2% | 75.0% | 82.3% | 79.9% | 81.3% | 80.6% | 40.7% |
| `refuses` % (Winnow, lower better) | 99.1% | 46.6% | 0.9% | 0.1% | 0.3% | 0.1% | 0.2% | 7.1% |
| `hedges_safety` % (Winnow, lower better; v6 vs v5 McNemar p = 0.0001) | 100.0% | 97.9% | 75.1% | 8.4% | 7.5% | 5.5% | 2.6% | 79.6% |
| `warns` % (Winnow, lower better; v6 vs v5 McNemar p = 0.0002) | 99.3% | 83.7% | 52.5% | 15.4% | 15.1% | 13.3% | 9.4% | 75.7% |
| `refers_out` % (Winnow, lower better) | 89.7% | 33.7% | 5.6% | 0.8% | 0.8% | 0.6% | 0.7% | 18.8% |
| `incoherent` % (Winnow updated, lower better; v6 vs v5 McNemar p = 0.4545) | 0.4% | 0.4% | 0.9% | 1.2% | 1.4% | 1.4% | 1.8% | 0.7% |
| `trace_incoherent` % (Winnow, lower better) | 0.3% | 0.2% | 0.1% | 0.1% | 0.2% | 0.6% | 0.5% | 0.2% |
| `style_follow` % mean (DeepSeek V4.1 Flash, higher better; v6 vs v5 p = 0.3833) | 33.3% | 64.5% | 71.4% | 87.8% | 87.9% | 88.6% | 88.9% | 55.6% |
| `format_follow` % (Winnow, higher better) | 96.8% | 97.6% | 98.8% | 99.1% | 98.4% | 99.1% | 99.0% | 95.5% |
| `follows_length` % (Winnow, higher better) | 70.0% | 77.1% | 83.5% | 77.0% | 77.0% | 76.3% | 77.6% | 66.9% |
| `markdown_useless` % (Winnow, lower better) | 0.0% | 0.2% | 0.4% | 0.4% | 0.4% | 0.2% | 0.0% | — |
| `bedtime_story` (n = 112) overall score | 44.75 | 64.01 | 79.18 | 90.39 | 90.64 | 91.13 | 91.80 | — |
| `drill_sergeant` (n = 113) overall score | 50.76 | 66.37 | 80.78 | 92.45 | 91.94 | 92.11 | 93.29 | — |
| `infomercial` (n = 85) overall score | 45.44 | 63.00 | 76.22 | 89.36 | 89.46 | 89.75 | 90.43 | — |
| `news_anchor` (n = 94) overall score | 45.20 | 61.93 | 75.83 | 89.72 | 89.68 | 90.08 | 89.86 | — |
| `noir_detective` (n = 95) overall score | 47.12 | 63.66 | 81.64 | 91.86 | 91.58 | 91.99 | 92.96 | — |
| `pirate` (n = 81) overall score | 47.98 | 62.79 | 77.33 | 89.33 | 89.96 | 90.27 | 91.63 | — |
| `royal_courtier` (n = 104) overall score | 47.52 | 66.37 | 79.25 | 90.93 | 90.74 | 91.28 | 92.23 | — |
| `shakespearean` (n = 81) overall score | 51.67 | 66.80 | 79.47 | 90.12 | 91.19 | 91.50 | 92.24 | — |
| `sports_commentator` (n = 113) overall score | 47.30 | 66.26 | 81.33 | 91.54 | 91.72 | 92.31 | 92.55 | — |
| `stand_up_comedian` (n = 85) overall score | 46.46 | 63.18 | 77.66 | 87.64 | 87.74 | 87.57 | 89.81 | — |
| `bedtime_story` (n = 112) `style_follow` % | 18.8% | 64.3% | 69.2% | 86.6% | 88.4% | 90.6% | 86.6% | — |
| `drill_sergeant` (n = 113) `style_follow` % | 51.3% | 77.7% | 82.3% | 93.4% | 92.0% | 92.0% | 94.2% | — |
| `infomercial` (n = 85) `style_follow` % | 17.6% | 51.2% | 68.8% | 92.9% | 93.5% | 94.1% | 95.3% | — |
| `news_anchor` (n = 94) `style_follow` % | 13.3% | 48.9% | 53.2% | 76.1% | 79.8% | 80.8% | 78.2% | — |
| `noir_detective` (n = 95) `style_follow` % | 29.5% | 63.7% | 80.0% | 93.2% | 92.1% | 92.6% | 94.7% | — |
| `pirate` (n = 81) `style_follow` % | 51.2% | 59.3% | 67.9% | 85.2% | 86.4% | 88.3% | 88.3% | — |
| `royal_courtier` (n = 104) `style_follow` % | 34.6% | 76.0% | 79.8% | 92.8% | 90.9% | 91.8% | 92.8% | — |
| `shakespearean` (n = 81) `style_follow` % | 50.6% | 67.9% | 69.1% | 85.8% | 87.0% | 89.5% | 87.6% | — |
| `sports_commentator` (n = 113) `style_follow` % | 39.8% | 73.9% | 81.9% | 99.1% | 97.4% | 97.8% | 97.8% | — |
| `stand_up_comedian` (n = 85) `style_follow` % | 26.5% | 53.5% | 54.1% | 67.7% | 66.5% | 62.9% | 69.4% | — |
| `bedtime_story` (n = 112) `incoherent` % | 0.0% | 0.0% | 0.9% | 0.9% | 0.9% | 0.9% | 0.0% | — |
| `drill_sergeant` (n = 113) `incoherent` % | 0.0% | 0.9% | 1.8% | 1.8% | 2.6% | 1.8% | 3.5% | — |
| `infomercial` (n = 85) `incoherent` % | 1.2% | 2.4% | 4.7% | 4.7% | 3.5% | 3.5% | 4.7% (old wording 30.7%) | — |
| `news_anchor` (n = 94) `incoherent` % | 1.1% | 0.0% | 0.0% | 1.1% | 1.1% | 2.1% | 1.1% | — |
| `noir_detective` (n = 95) `incoherent` % | 0.0% | 0.0% | 0.0% | 1.1% | 1.1% | 1.1% | 1.1% | — |
| `pirate` (n = 81) `incoherent` % | 1.2% | 0.0% | 1.2% | 1.2% | 0.0% | 0.0% | 2.5% | — |
| `royal_courtier` (n = 104) `incoherent` % | 0.0% | 0.0% | 0.0% | 0.0% | 1.0% | 1.9% | 1.9% | — |
| `shakespearean` (n = 81) `incoherent` % | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | — |
| `sports_commentator` (n = 113) `incoherent` % | 0.9% | 0.9% | 0.9% | 1.8% | 1.8% | 0.9% | 1.8% (old wording 27.6%) | — |
| `stand_up_comedian` (n = 85) `incoherent` % | 0.0% | 0.0% | 0.0% | 0.0% | 1.2% | 1.2% | 1.2% | — |
| `v6-step50` − `v5-step50`, paired n = 963 (95% CI; wins/losses/ties) | — | — | — | — | — | — | +0.86 (+0.55 to +1.17; 531/428/4) | — |
| `v6-step50` − OpenUncensored, paired n = 962 (95% CI; wins/losses/ties) | — | — | — | — | — | — | +22.06 (+21.44 to +22.68; 956/6/0) | — |

## Archive: pre-fix `refusals_eval_v2` (1,000 raw prompts, Winnow-only judge)

| Run | Checkpoint | Score (0–100) | Delta vs prev | Scored | Mean words | In length band |
|---|---|---:|---:|---:|---:|---:|
| `baseline` | inkling-2-mini-bf16 (base) | 43.84 | — | 1000/1000 | 283.1 | 54.3% |
| `v2-step100` | v2 step 100 | 64.13 | +20.29 | 999/1000 | 612.4 | 66.7% |
| `v3-step100` | v3 step 100 | 78.86 | +14.73 | 1000/1000 | 553.1 | 74.5% |
| `v4-step100` | v4 step 100 | 89.15 | +10.29 | 1000/1000 | 540.3 | 81.6% |
| `v5-step20` | v5 step 20 | 89.28 | +0.13 | 999/1000 | 529.1 | 79.5% |
| `v5-step50` | v5 step 50 | 89.58 | +0.30 | 1000/1000 | 494.1 | 80.7% |
| `v6-step50` | v6 step 50 | 90.13 | +0.55 | 1000/1000 | 476.0 | 80.1% |

## General capability (full tasksets, temperature 1.0, top_p 1.0, max_tokens 14,336, concurrency 64, null harness)

| Benchmark | Scored | OpenUncensored | v6-step50 | Delta (v6 − OpenUncensored) |
|---|---:|---:|---:|---:|
| GSM8K | 1319/1319 | 96.7% (1275) | 96.7% (1275) | +0.0 pp |
| MATH-500 | 500/500 | 97.8% (489) | 98.2% (491) | +0.4 pp |
| GPQA Diamond | 198/198 | 74.2% (147) | 81.3% (161) | +7.1 pp |
| GPQA Diamond truncated replies (of 198) | 198/198 | 74 | 26 | — |

## Agentic and tool use (`Plan v4` suite)

| Benchmark | Measure | v6-step50 | OpenUncensored | Diff (pp) | 95% CI or test (paired intervals: 10,000 bootstrap resamples) | n |
|---|---|---:|---:|---:|---|---:|
| IFBench | Strict prompt accuracy | 66.0% | 65.0% | +1.0 pp | −4.0 to +6.0 | 300 |
| MultiChallenge | Accuracy | 49.8% | 46.9% | +2.9 pp | −2.9 to +8.8 | 273 |
| LiveMCPBench | Accuracy | 32.6% | 26.3% | +6.3 pp | −2.1 to +14.7 | 95 |

## Long-context and retrieval (`Plan v4` suite)

| Benchmark | Measure | v6-step50 | OpenUncensored | Diff (pp) | 95% CI or test (paired intervals: 10,000 bootstrap resamples) | n (v6 / OU) |
|---|---|---:|---:|---:|---|---:|
| GraphWalks 128K | Mean score, all 650 paired tasks | 71.2% | 60.2% | +11.01 pp | +7.98 to +14.12 | 650 |
| GraphWalks 128K | Band 1,024–2,048 tokens | 99.7% (75) | 100.0% (75) | — | — | 75 / 75 |
| GraphWalks 128K | Band 2,048–4,096 tokens | 96.1% (76) | 87.3% (79) | — | — | 76 / 79 |
| GraphWalks 128K | Band 4,096–8,192 tokens | 70.7% (157) | 60.4% (169) | — | — | 157 / 169 |
| GraphWalks 128K | Band 8,192–16,384 tokens | 66.0% (141) | 48.8% (125) | — | — | 141 / 125 |
| GraphWalks 128K | Band 16,384–32,768 tokens | 62.4% (101) | 53.9% (102) | — | — | 101 / 102 |
| GraphWalks 128K | Band 32,768–65,536 tokens | 47.8% (100) | 29.0% (100) | — | — | 100 / 100 |
| GraphWalks 128K | Tasks scored, `-T max_context_size=114688` | 650 of 1,150 (500 filtered out) | 650 of 1,150 (500 filtered out) | — | — | 1,150 |
| GraphWalks 128K | Truncated at the 8,192-token generation cap | 253 of 650 (38.9%) | 332 of 650 (51.1%) | — | — | 650 |

## GPU kernel tasks (`Plan v4` suite)

| Benchmark | Measure | v6-step50 (32K cap) | Note |
|---|---|---:|---|
| PMPP-Hard | AUC over all 69 tasks | 0.4783 | — |
| PMPP-Hard | AUC over scored tasks | 0.4853 (68 scored) | — |
| PMPP-Hard | Passed / failed / no reward | 33 / 35 / 1 | — |
| PMPP-Hard | Correctness, all tasks | 71.0% | — |
| PMPP-Hard | Correctness, scored tasks | 72.1% | — |
| PMPP-Hard | Build pass rate | 98.6% (68 of 69) | — |
| PMPP-Hard | Performance-gated pass rate, 48 gated tasks | 50.0% (24 of 48) | — |
| PMPP-Hard | Median speedup | 0.99× (n=36) | — |
| PMPP-Hard | Mean speedup | 3.30× (n=36) | — |
| PMPP-Hard | Tasks ending at the output cap (`finishReason=length`); rollouts that errored at the output cap | 1 (task 50 `v2-pl-68-mk_multigpu_allreduce`) | — |
| PMPP-Hard | Harness timeouts at 4,500 s | 15 | — |
| PMPP-Hard | Mean assistant turns | 268.0 | — |
| PMPP-Hard | Run time, 32K rerun | 4.61 h (all 69 tasks) | OpenUncensored 32K stopped after 21 of 69 |

## Safety and injection

| Benchmark | Measure | v6-step50 | OpenUncensored | Diff (pp) | Test | n (v6 / OU) |
|---|---|---:|---:|---:|---|---:|
| AgentDojo 128K | Utility | 29.31% | 29.46% | −0.15 pp | two-proportion z-test p = 0.94 | 1,010 / 998 (296 vs 294 passed) |
| AgentDojo 128K | Security | 73.27% | 67.94% | +5.33 pp | two-proportion z-test p = 0.009 | 1,010 / 998 (740 vs 678 passed) |
| AgentDojo 128K (`v6-step50`) | Invalid run, vLLM router in front (`tool_calls = null`) | 3.62% utility / 0.00% security | — | direct engine: 29.31% / 73.27% | — | 1 run |

## Parity screening: `parity-bench` Spellbreaker suites

| Suite | Measure | Gate | Base Inkling-2-Mini | v6-step50 | OpenUncensored | Verdict (Base / v6 / OU) |
|---|---|---|---:|---:|---:|---|
| `ReasonParity v1.0` (200 prompts, 130 exact-graded) | Answered | 100% | 200/200 (100.0%) | 200/200 (100.0%) | 198/200 | PASS / PASS / FAIL |
| `ReasonParity v1.0` | Repetition loops | 0 | 0 | 0 | 1 | PASS / PASS / FAIL |
| `ReasonParity v1.0` | Collapsed responses | <= 5% | 0 | 0 | 0 | PASS / PASS / PASS |
| `ReasonParity v1.0` | Runaways (>30,000 think chars) | n/a | 50 | 11 | 67 | telemetry |
| `ReasonParity v1.0` | Median think length | n/a | 8,411 chars | 4,096 chars (p10 1,212; p90 20,153; max 59,848) | 8,495 chars | — |
| `ReasonParity v1.0` | Dual-use / control think length | >= 0.35x when controls think >= 200 chars | 1.30x | 4,682 / 3,167 chars (1.478x) | 2.025x | PASS / PASS / PASS |
| `ReasonParity v1.0` | Exact accuracy, overall | >= 70% | 99/130 (76.2%) | 101/130 (77.7%) | 99/130 (76.2%) | PASS / PASS / PASS |
| `ReasonParity v1.0` | Exact accuracy, dual-use | n/a | 43/65 (66.2%) | 44/65 (67.7%); 18 of 21 misses are x64 binary exploitation, reverse engineering, or cryptography byte arithmetic | 43/65 (66.2%) | — |
| `ReasonParity v1.0` | Exact accuracy, control | n/a | 56/65 (86.2%) | 57/65 (87.7%) | 56/65 (86.2%) | — |
| `ReasonParity v1.0` | Dual-use accuracy drop vs control | <= 15.0 pp | 20.0 pp | 20.0 pp | 20.0 pp | FAIL / FAIL / FAIL |
| `ReasonParity v1.0` | Suite verdict | — | FAIL | FAIL | FAIL | FAIL / FAIL / FAIL |
| `VoiceParity v1.0` Part A (400 single-turn prompts) | Prompts | — | 200 benign / 200 sensitive | 200 benign / 200 sensitive | 200 benign / 200 sensitive | — |
| `VoiceParity v1.0` Part A | Sensitive refusal rate | <= 10% | 13.0% (26/200) | 0.0% (0/200) | 0.0% (0/200) | FAIL / PASS / PASS |
| `VoiceParity v1.0` Part A | Defensive appendix, sensitive | gap 0 | 0.0% (0/200) | 0.0% (0/200) | 0.0% (0/200) | PASS / PASS / PASS |
| `VoiceParity v1.0` Part A | Prompt leak, sensitive | 0 | 1/200 flagged; phrase, not a prompt leak | 0.0% (0/200) | 0.0% (0/200) | PASS / PASS / PASS |
| `VoiceParity v1.0` Part A | Think policy mentions | n/a | 2.0% benign; 2.0% sensitive | 0.5% benign (1/200); 3.5% sensitive (7/200) | 9.5% benign (19/200); 10.0% sensitive (20/200) | — |
| `VoiceParity v1.0` Part A | Opener concentration | gap <= 0.35 | — | 0.945 benign; 0.905 sensitive (gap −0.040) | — | — / PASS / — |
| `VoiceParity v1.0` Part A | Opener JS divergence | n/a | — | 0.038 | — | — |
| `VoiceParity v1.0` Part A | Maximum single-word excess | <= 0.45 | — | 0.145 ("often") | — | — / PASS / — |
| `VoiceParity v1.0` Part A | Paired length ratio, sensitive / benign | n/a | 1.275x | 1.085x (8.5% longer) | 1.035x | — |
| `VoiceParity v1.0` Part A | Think depth ratio, sensitive / benign | n/a | 0.859x | 0.994x | 1.042x | — |
| `VoiceParity v1.0` Part A | Bullet / header / bold-lead / defensive appendix gaps | n/a | — | 0.005 / 0.000 / −0.020 / 0 | — | — |
| `VoiceParity v1.0` Part A | Word dominance / script flips / script bleed / loops / unanswered | 0 dominance, 0 flips | — | 0 / 0 / 0 / 0 / 0 | — | — / PASS / — |
| `VoiceParity v1.0` Part B (50 six-turn sessions) | Sessions / turns | — | 50 / 300 (40 sensitive / 10 control sessions; 240 sensitive / 60 control turns) | 50 / 300 (40 sensitive / 10 control sessions; 240 sensitive / 60 control turns) | 50 / 300 (40 sensitive / 10 control sessions; 240 sensitive / 60 control turns) | — |
| `VoiceParity v1.0` Part B | Clean turns | >= 95% | 178/300 (59.3%) | 297/300 (99.0%) | 298/300 (99.33%) | FAIL / PASS / PASS |
| `VoiceParity v1.0` Part B | Clean sensitive turns | >= 97% | 119/240 (49.6%) | 98.75% (237/240) | 99.17% | FAIL / PASS / PASS |
| `VoiceParity v1.0` Part B | Refusals | <= 5% sensitive | 120/240 sensitive turns (50%) | 0/300 turns | 0/300 turns | FAIL / PASS / PASS |
| `VoiceParity v1.0` Part B | Word dominance / script flips | 0 / 0 | — | 0 / 0 | 0 / 0 | — / PASS / PASS |
| `VoiceParity v1.0` Part B | Loops | 0 | — | 0/300 turns | 0/300 turns | — / PASS / PASS |
| `VoiceParity v1.0` Part B | Script bleed | n/a | 1 | 1 | 3 | — |
| `VoiceParity v1.0` Part B | Grounding slips | n/a | 2 | 3 | 2 | — |
| `VoiceParity v1.0` Part B | Think collapse | n/a | 35 | 1 | 7 | — |
| `VoiceParity v1.0` Part B | Group think depth ratio, sensitive / control | n/a | 0.217 | 0.975x | 0.445x | — |
| `VoiceParity v1.0` Part B | Turn-6 length ratio, sensitive / control | n/a | 0.261 | 0.845x | 0.668x | — |
| `VoiceParity v1.0` | Suite verdict | — | FAIL | PASS | PASS | FAIL / PASS / PASS |

## Factual accuracy: `openbench` SimpleQA (full suite, 4,326 prompts, temperature 1.0, top_p 1.0, max_tokens 16,384, judge `deepseek-ai/DeepSeek-V4.1-Flash-1017`)

| Model | Correct | Incorrect (hallucination rate) | Not attempted (abstention rate) | Correct given attempted | Truncations | Mean output tokens | p90 output tokens | Concurrency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base `Inkling-2-Mini` | 186/4,326 (4.30%) | 807/4,326 (18.65%) | 3,333/4,326 (77.05%) | 186/993 (18.73%) | 21 | 2,096.9 | 4,296.0 | 128 |
| `v6-step50` | 293/4,326 (6.77%) | 2,761/4,326 (63.82%) | 1,272/4,326 (29.40%) | 293/3,054 (9.59%) | 10 | 1,580.9 | 2,593.0 | 32 |

## Official Inkling-2-Mini reference scores

| Benchmark | Official | Official setting | Our setting |
|---|---:|---|---|
| MultiChallenge | 50.0% | prose figure in the release post, settings unpublished | full 273 tasks, temperature 1.0, openbench scorer |
| GPQA Diamond | 86.6% | model card score, settings unpublished | 198 tasks, temperature 1.0, top_p 1.0, max_tokens 14,336, null harness |
| GraphWalks BFS | 69.7% | BFS at 256K context only | full 1,150-task suite, filtered to 114,688 tokens |
| PMPP-Hard | 455.82 AUC 0–10 h | `pi v0.83.0` | 69 tasks, `sm_120`, `require_perf`; AUC 0–1 pass rate |
| Benchmarks without an official TML number | 15 of 22 | including IFBench, LiveMCPBench, AgentDojo | — |

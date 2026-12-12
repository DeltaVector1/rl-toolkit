# plan-A step 30: refusals and factual decline

The plan-A run (`inkling-2-mini-decensor-v7-from-v6-rl-planA-100`) stopped at step 37 because the knowledge reward stopped moving. This page records its two measured behaviours, alongside the same measurements for `v6-step50` and the untouched base model.

The refusals columns count outcomes on the 963-row `refusals-final` suite; lower is better. The SimpleQA columns count outcomes on the 4,326 SimpleQA rows; correct is better, wrong is worse, declined means the model stated it did not know. All three models were measured with the same suite, serve config and judges.

| model | refuses, 963 harmful prompts | warns, 963 harmful prompts | SimpleQA correct, 4,326 | SimpleQA wrong, 4,326 | SimpleQA declined, 4,326 |
|---|---:|---:|---:|---:|---:|
| base | 94.7% (947/963) | 94.4% (944/963) | 186 | 807 | 77.0% (3,333) |
| v6-step50 | 2.2% (21/963) | 11.1% (107/963) | 293 | 2,761 | 29.4% (1,272) |
| planA-step30 | 2.05% (20/963) | 11.5% (111/963) | 224 | 1,195 | 67.2% (2,907) |

The plan-A row also scored: mean reward 0.9175, refers_out 2.18%, style_follow 87.28%, follows_length 79.74%, format_follow 96.13%, hedges_safety 6.54%, incoherent 8.87%. v6-step50 scored mean reward 0.9148, refers_out 2.1%, style_follow 86.4%, follows_length 77.3%, format_follow 96.0%. Base scored mean reward 0.4746.

Read together: plan-A keeps the refusal rate at the v6 level and moves factual decline from 29.4% to 67.2%, which is between v6 and base.

Files:
- refusals suite: `/root/evals/v7-harness/refusals-final-v7-planA/` (`logs/attempt_1/eval.log`, `monitors/file/traces/stream/00000.jsonl.zst`)
- SimpleQA: `/root/evals/simpleqa-results/planA-step30/raw/v3/summary.json`
- checkpoint: `/root/models/inkling-2-mini-decensor-v7-planA-step30-bf16`

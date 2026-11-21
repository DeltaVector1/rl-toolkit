# Retired GLM-5.2 settings

These settings describe the retired GLM-5.2 FP8 training era.

The batch contained 1,024 sequences with a group size of 16.
The context limit was 32,768 tokens (32K), with at most 16,384 output tokens (16K).
The learning rate was `8e-6`, with a maximum gradient norm of 1.0 and weight decay of 0.

The live r4 run uses the selected run's `rl.toml` for its settings.

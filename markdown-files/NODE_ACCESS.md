# Node access

This note records configured access paths for the B300 run and the other node profiles. No remote host was contacted while writing it, so check access and process state before you rely on these values.

## Use the local CLI

Run these commands from `/home/mango/Misc/data-gen/glm52-decensor`:

```sh
uv run training-ops --help
uv run training-ops nodes list
uv run training-ops status nanbeige43-33b-decensor-tailrl-bf16-lora --host nanbeige_b300_replacement
uv run training-ops logs trainer 40 --host nanbeige_b300_replacement --run nanbeige43-33b-decensor-tailrl-bf16-lora
```

The first two commands read local CLI help and the local profile list. I ran both; they passed. I also checked the `status` and `logs` help and source. The last two commands use the repository's SSH transport, so I did not run them. Set `--run` to the remote run directory basename. The W&B run ID does not work as this value. `status` on `nanbeige_judge` does not prove that a judge process is healthy; that profile only sets a runs directory.

For a read-only remote command, use the existing `training_ops._ssh` transport. This example prints the remote host name and exits with the remote command's status code:

```sh
uv run python - <<'PY'
from training_ops import _ssh

code, output = _ssh("nanbeige_b300_replacement", "hostname", timeout=15)
print(output, end="" if output.endswith("\n") else "\n")
raise SystemExit(code)
PY
```

Replace `hostname` only with a read-only remote command. This command uses the configured profile and SSH identity path.

The local selection in `configs/nodes.toml` is `h200_replacement`. Use `--host nanbeige_b300_replacement` to inspect the B300 profile. Do not change the selected profile just to inspect another host. `nodes list` reports configured profiles; it does not check rentals, SSH access, or reachability.

## B300 trainer and judge

The B300 profile is `nanbeige_b300_replacement`. These values come from the local node config. No live check confirmed them:

| Item | Configured value |
|---|---|
| SSH | User `root`, host `18.60.229.89`, port `20299`; identity path `/home/mango/.ssh/id_ed25519`. Use the path. Do not read or copy the key contents. |
| Repository | `/root/nanbeige-rl/prime-rl` |
| Run output root | `/root/nanbeige-rl/prime-rl/outputs/nanbeige-decensor` |
| Model cache | `/workspace/hf/hub` |
| Model snapshot | `/workspace/hf/hub/models--Nanbeige--Nanbeige4.3-33B/snapshots/df919e1e2cf077a22204c78b6c826bf3db18bc08` |
| GPU assignment | Trainer GPUs 4 to 7; policy GPUs 0 to 3; no judge GPUs. |
| Configured price | $60 per hour. Current billing was not checked. |
| Provider and pod | Provider `lium`; configured pod ID `46359b08-99af-48c8-bd22-bcb135e935f4`. Rental state was not checked. |

The configured judge endpoint is `http://103.175.197.21:30005/v1`, with model `RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`. Its SSH profile is `nanbeige_judge`; see the profile list below. Neither endpoint health nor SSH access was checked live.

## Other configured single-node profiles

The table gives each profile's configured SSH target, identity path, and remote paths. Every row is unverified live.

| Profile | SSH target and identity path | Configured paths |
|---|---|---|
| `h100` | `root@192.222.55.85:40301`; `/home/mango/.ssh/h200_rollout_ed25519` | Repo `/root/glm52-rl/deployment`; runs `/root/glm52-rl/runs`; model cache `/root/.cache/huggingface/hub` |
| `h200_replacement` | `root@151.185.43.36:20299`; `/home/mango/.ssh/h200_rollout_ed25519` | Repo `/root/glm52-rl/deployment`; runs `/root/glm52-rl/runs`; model cache `/root/.cache/huggingface/hub`; $28 per hour in config; current billing was not checked |
| `nanbeige` | `root@204.12.180.252:20301`; `/home/mango/.ssh/id_ed25519` | Repo `/root/nanbeige-rl/prime-rl`; runs `/root/nanbeige-rl/prime-rl/outputs/nanbeige-decensor`; model cache `/workspace/hf/hub` |
| `nanbeige_judge` | `root@103.175.197.21:30300`; `/home/mango/.ssh/h200_rollout_ed25519` | Runs `/root/glm52-rl/runs` |

The configured `h200b` inference and orchestrator host is `root@38.255.28.19:20099`, with identity path `/home/mango/.ssh/h200_rollout_ed25519`. It is not a `single_node` profile and was not checked live.

The trainer SSH alias is `china-trainer`. The configured trainer LAN names and addresses are `n76` (`10.92.20.76`), `n77` (`10.92.20.77`), `n78` (`10.92.20.78`), `n80` (`10.92.20.80`), `n82` (`10.92.20.82`), `n83` (`10.92.20.83`), `n84` (`10.92.20.84`), and `n85` (`10.92.20.85`). The config marks `n79` as blocked. These aliases and addresses are not checked live; the config gives no per-node SSH identity paths for them.

## Saved B300 run and archive

The saved receipt records W&B run `858c836bbc7041d794b2fbc63d20112b` as stopped at `2026-11-02 03:41:04 UTC`, after 85 completed optimizer updates. It records the archive as verified at `2026-11-02 03:59:42 UTC`. These dates record a past run. Check process and rental state again before action.

- Run directory: `/root/nanbeige-rl/prime-rl/outputs/nanbeige-decensor/nanbeige43-33b-decensor-tailrl-bf16-lora`.
- Same-node archive: `/root/nanbeige-rl/archives/858c836bbc7041d794b2fbc63d20112b-logs-rollouts-20261102`.
- W&B record: [run 858c836bbc7041d794b2fbc63d20112b](https://wandb.ai/new-eden/nanbeige-decensor/runs/858c836bbc7041d794b2fbc63d20112b).

The receipt says the archive copy passed file hash checks, the source files and remote checkpoints/adapters stayed in place, and no weight or checkpoint files were copied. Keep the archive, source run, and checkpoints on the node. Verify current process state before you act on the historical stop record.

## Files

- `configs/nodes.toml` — configured host names, SSH paths, node paths, model settings, GPU assignments, and prices.
- `training_ops/__init__.py` and `training_ops/runtime/node_registry.py` — CLI options, SSH dispatch, and local profile listing.
- `backups/858c836bbc7041d794b2fbc63d20112b-logs-rollouts-20261102/handoff-receipt.json` — saved run stop and archive record.

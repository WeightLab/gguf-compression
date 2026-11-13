# autotune: Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T22:00:50Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "208bd60"}

## plain: Qwen2.5-Coder-14B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 48, "n_expert": 0, "n_ctx_train": 32768, "gqa": 5, "idx8": false, "types": {"Q4_K": 6526.4, "Q6_K": 2036.4, "F32": 3.2}, "size": 8988111072, "kv_heads": 8, "key_len": 128, "value_len": 128}

- placement tried (layers, pinned): 16/0: 3.64, 16/1: 3.81, 17/0: 4.82, 17/1: 4.77, 18/0: 4.91, 18/1: 3.68, 19/0: 4.66, 19/1: 5.01, 20/0: 3.17, 20/1: 2.86, 21/0: 3.19
- placement: -ngl 19 {}

- LLAMA_MMVQ_PLAIN (tg): -: 3.61/3.72/3.72, 1x4: 4.50/4.44/4.62, 1x2: 3.73/4.62/4.62, 2x2: 4.52/4.49/3.70, 4x1: 4.59/4.54/4.60 (per process; noise 0.1%, gain needed 2.0%) -> 1x4; again -: 4.51/4.62/3.68, 1x4: 3.80/4.63/4.62 (gain needed 4.8%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 4.65/4.95/4.93, 1x2: 3.77/4.61/4.96, 1x1: 4.91/4.81/4.80, 2x1: 4.60/3.90/4.94, 4x1: 3.86/4.83/4.89 (per process; noise 0.5%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 65.35/65.15/65.22, 256: 65.32/65.16/65.17, 1024: 64.32/63.33/63.38 (per process; noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 65.13/65.15/65.11, 128: 64.98/64.96/64.98, 256: 64.83/64.34/64.30 (per process; noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 65.06/65.03/65.03, -1: 64.87/64.77/64.75, 2: 64.43/64.57/64.82 (per process; noise 0.0%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 65.46 | 67.28 | 0.973 |
| pp at depth 4096 | 33.60 | 33.76 | 0.995 |
| tg at depth 0 | 4.07 | 4.07 | 1.000 |
| tg at depth 4096 | 1.30 | 1.30 | 1.000 |

The defaults were kept: no switch gained enough.

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 4096; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 4096 | rate at 4096 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 384.0 | 0.0 | None | 4.53 | 1.33 | 1.000 | compiled |
| q8_0 q8_0 | 204.0 | 0.001382 | 98.192 | 3.69 | 1.61 | 1.209 | compiled |
| q8_0 q4_0 | 156.0 | 0.002478 | 97.996 | 4.38 | 1.75 | 1.320 | compiled |
| q4_0 q4_0 | 108.0 | 0.008252 | 95.797 | 4.32 | 2.23 | 1.678 | compiled |

Suggested: `-ctk q4_0 -ctv q4_0`: cache 108.0 MiB against 384.0, KLD 0.008252, rate at depth 4096 1.678 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.002462 | 0.002462 |


## Alerts

- speed falls at 20 GPU layers (pinned 1): 2.86 after 5.01 tokens/s, memory spilled
- default pp at depth 0: samples spread 32% (44.73-65.46 tokens/s)
- default tg at depth 0: samples spread 13% (4.00-4.55 tokens/s)
- default pp at depth 4096: samples spread 26% (26.77-33.86 tokens/s)
- tuned pp at depth 0: samples spread 35% (44.90-67.44 tokens/s)
- tuned tg at depth 0: samples spread 16% (3.94-4.60 tokens/s)
- tuned pp at depth 4096: samples spread 20% (27.08-33.85 tokens/s)

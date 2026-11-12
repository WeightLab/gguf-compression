# autotune: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T12:18:51Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d22a2b2"}

## plain: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048768, "kv_heads": 2, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 61.70/67.89/65.58, 1x4: 63.68/69.53/69.35, 1x2: 63.45/68.66/68.83, 2x2: 68.56/68.44/68.41, 4x1: 64.28/64.30/64.35 (per process; noise 3.4%, gain needed 6.8%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 67.38/67.65/65.88, 1x2: 72.73/72.25/66.49, 1x1: 63.89/67.79/67.76, 2x1: 55.91/59.18/58.96, 4x1: 52.50/52.67/52.52 (per process; noise 0.4%, gain needed 2.0%) -> 1x2
- GQZ_FA_G6 (tg_deep): -: 64.86/64.73/64.89, 0: 58.54/60.92/60.98, 1: 64.87/61.43/59.30 (per process; noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 1022.03/1113.13/1109.09, 256: 1108.53/1108.77/1113.82, 1024: 1070.48/1078.77/1069.09 (per process; noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 1035.33/1112.82/1109.23, 128: 1013.86/1103.89/1104.33, 256: 998.20/1093.92/1094.24 (per process; noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 1109.65/1019.96/1113.02, -1: 1102.31/1011.13/1096.11, 2: 1080.22/1103.40/1099.94 (per process; noise 0.3%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1113.12 | 1108.53 | 1.004 |
| pp at depth 4096 | 645.01 | 654.37 | 0.986 |
| tg at depth 0 | 67.53 | 70.55 | 0.957 |
| tg at depth 4096 | 59.29 | 62.48 | 0.949 |


## Alerts

- default pp at depth 0: samples spread 80% (240.55-1114.99 tokens/s)
- default pp at depth 4096: samples spread 76% (169.30-652.31 tokens/s)
- default tg at depth 4096: samples spread 46% (32.40-59.32 tokens/s)

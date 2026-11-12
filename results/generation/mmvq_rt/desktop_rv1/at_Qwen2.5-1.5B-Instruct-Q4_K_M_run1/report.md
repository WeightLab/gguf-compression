# autotune: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T18:59:56Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d9c7824"}

## plain: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048768, "kv_heads": 2, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 62.39/67.54/66.53, 1x4: 68.74/68.69/67.65, 1x2: 68.53/68.58/62.96, 2x2: 67.80/67.75/68.02, 4x1: 63.88/62.96/63.84 (per process; noise 1.5%, gain needed 3.0%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 67.43/67.19/67.48, 1x2: 72.02/72.00/72.40, 1x1: 67.22/67.65/67.34, 2x1: 59.00/58.69/54.13, 4x1: 52.44/52.34/52.34 (per process; noise 0.1%, gain needed 2.0%) -> 1x2; again -: 67.44/67.31/67.12, 1x2: 72.06/72.46/71.85 (gain needed 2.0%) -> 1x2
- GQZ_FA_G6 (tg_deep): -: 64.64/64.52/58.18, 0: 60.94/60.90/55.83, 1: 64.69/64.69/59.35 (per process; noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 1018.11/1026.09/1103.82, 256: 1016.81/1023.13/1109.75, 1024: 985.72/985.33/1074.77 (per process; noise 7.0%, gain needed 14.1%) -> -
- GQZ_FA_STRIDE (pp): -: 1116.90/1105.10/1116.48, 128: 1111.50/1112.23/1109.35, 256: 1100.61/1100.85/1016.82 (per process; noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 1039.11/1104.18/1121.25, -1: 1028.41/1107.59/1107.69, 2: 1100.30/1107.79/1095.37 (per process; noise 1.5%, gain needed 3.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1120.99 | 1119.05 | 1.002 |
| pp at depth 4096 | 665.79 | 666.16 | 0.999 |
| tg at depth 0 | 67.37 | 72.41 | 0.930 |
| tg at depth 4096 | 60.53 | 64.70 | 0.936 |


## Alerts

- default tg at depth 0: samples spread 54% (30.98-67.41 tokens/s)

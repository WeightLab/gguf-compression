# autotune: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T19:18:23Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d9c7824"}

## plain: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048768, "kv_heads": 2, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 67.12/67.27/67.12, 1x4: 68.89/68.86/63.27, 1x2: 62.77/68.13/62.77, 2x2: 67.34/67.58/61.88, 4x1: 63.80/63.98/58.70 (per process; noise 0.2%, gain needed 2.0%) -> 1x4; again -: 65.61/67.27/67.49, 1x4: 68.63/68.74/68.84 (gain needed 2.0%) -> 1x4
- LLAMA_MMVQ_FUSED (tg): -: 68.89/68.86/63.31, 1x2: 73.73/73.40/67.65, 1x1: 62.95/68.70/62.87, 2x1: 59.84/59.87/54.82, 4x1: 52.96/53.12/51.31 (per process; noise 0.0%, gain needed 2.0%) -> 1x2; again -: 68.64/69.01/68.85, 1x2: 73.90/73.71/73.97 (gain needed 2.0%) -> 1x2
- GQZ_FA_G6 (tg_deep): -: 60.37/65.80/65.99, 0: 61.87/61.86/56.73, 1: 65.85/65.84/65.79 (per process; noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 1107.87/1120.35/1025.67, 256: 1120.73/1119.04/1026.83, 1024: 1074.02/1074.34/1075.60 (per process; noise 1.1%, gain needed 2.2%) -> -
- GQZ_FA_STRIDE (pp): -: 1121.38/1114.00/1120.03, 128: 1112.34/1105.61/1112.74, 256: 1102.45/1101.85/1059.61 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 1027.51/1121.38/1119.46, -1: 1103.81/1105.04/1107.75, 2: 1106.91/1108.23/1107.06 (per process; noise 0.2%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1119.97 | 1121.41 | 0.999 |
| pp at depth 4096 | 666.41 | 666.63 | 1.000 |
| tg at depth 0 | 67.28 | 74.01 | 0.909 |
| tg at depth 4096 | 60.48 | 65.90 | 0.918 |


## Alerts

- default tg at depth 0: samples spread 56% (29.46-67.35 tokens/s)
- default tg at depth 4096: samples spread 58% (25.43-60.56 tokens/s)
- tuned tg at depth 4096: samples spread 65% (26.38-65.92 tokens/s)

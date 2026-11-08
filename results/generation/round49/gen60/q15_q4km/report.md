# autotune: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-08T20:38:48Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "195f01b"}

## plain: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048768}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_G6 (tg_deep): -: 60.84, 0: 57.35, 1: 59.82 -> -
- GQZ_FA_SCAN_MIN (pp): -: 1116.34, 256: 1122.81, 1024: 1079.29 -> -
- GQZ_FA_STRIDE (pp): -: 1124.15, 128: 1118.02, 256: 1106.85 -> -
- GQZ_FA_PB_MAX (pp): -: 1108.49, -1: 1111.20, 2: 1105.18 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1104.36 | 1110.72 | 0.994 |
| pp at depth 4096 | 667.26 | 660.30 | 1.011 |
| tg at depth 0 | 67.20 | 67.50 | 0.996 |
| tg at depth 4096 | 60.31 | 60.32 | 1.000 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 1060.55, tg128 48.03 tokens/s

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.013687 | 0.013687 |


## Alerts

- default pp at depth 4096: samples spread 79% (143.62-668.61 tokens/s)
- tuned tg at depth 0: samples spread 60% (27.29-67.58 tokens/s)

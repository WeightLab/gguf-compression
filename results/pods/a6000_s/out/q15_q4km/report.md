# autotune: q15-Q4_K_M.gguf

Conditions: {"date": "2026-11-08T21:23:56Z", "gpu": "NVIDIA RTX A6000, 595.91.07, 49140, 8.6", "host": "x86_64", "env_commit": "?"}

## plain: q15-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_G6 (tg_deep): -: 329.07, 0: 346.24, 1: 347.02 -> 0
- GQZ_FA_SCAN_MIN (pp): -: 16985.60, 256: 16835.40, 1024: 17097.50 -> -
- GQZ_FA_STRIDE (pp): -: 16125.50, 128: 17126.30, 256: 17003.70 -> 128
- GQZ_FA_PB_MAX (pp): -: 16016.00, -1: 17442.90, 2: 17085.10 -> -1

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 16203.65 | 17189.35 | 0.943 |
| pp at depth 4096 | 14554.55 | 14316.65 | 1.017 |
| tg at depth 0 | 354.22 | 347.97 | 1.018 |
| tg at depth 4096 | 336.98 | 327.75 | 1.028 |

Reference llama.cpp: pp512 17129.60, tg128 365.23 tokens/s

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.011856 | 0.011856 |


## Alerts

- default pp at depth 0: samples spread 24% (13587.80-17491.50 tokens/s)
- default pp at depth 4096: samples spread 13% (12674.60-14627.00 tokens/s)
- tuned pp at depth 0: samples spread 22% (14007.80-17737.00 tokens/s)
- tuned pp at depth 4096: samples spread 13% (12896.40-14808.10 tokens/s)

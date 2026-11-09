# autotune: q15-Q4_K_M.gguf

Conditions: {"date": "2026-11-08T23:57:51Z", "gpu": "NVIDIA RTX A5000, 595.91.07, 24564, 8.6", "host": "x86_64", "env_commit": "?"}

## plain: q15-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_G6 (tg_deep): -: 330.36, 0: 331.33, 1: 330.08, default again 331.04 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 14367.40, 256: 14978.10, 1024: 15065.20, default again 14631.10 (noise 1.8%, gain needed 3.7%) -> -
- GQZ_FA_STRIDE (pp): -: 14746.00, 128: 15140.90, 256: 14669.10, default again 14841.50 (noise 0.6%, gain needed 2.0%) -> 128
- GQZ_FA_PB_MAX (pp): -: 15034.00, -1: 15002.10, 2: 15204.80, default again 15001.50 (noise 0.2%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 14827.80 | 14846.55 | 0.999 |
| pp at depth 4096 | 12839.45 | 12819.95 | 1.002 |
| tg at depth 0 | 355.79 | 356.40 | 0.998 |
| tg at depth 4096 | 328.25 | 328.91 | 0.998 |

Reference llama.cpp: pp512 14793.10, tg128 351.10 tokens/s

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.013041 | 0.013041 |


## Alerts

- default pp at depth 0: samples spread 16% (12911.50-15292.30 tokens/s)
- default pp at depth 4096: samples spread 11% (11393.60-12860.00 tokens/s)
- tuned pp at depth 0: samples spread 14% (12943.70-15030.60 tokens/s)
- tuned pp at depth 4096: samples spread 14% (11155.20-12904.40 tokens/s)
- plain: the chosen switches gained under 2% when confirmed; keep the defaults

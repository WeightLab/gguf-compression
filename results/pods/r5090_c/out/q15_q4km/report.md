# autotune: q15-Q4_K_M.gguf

Conditions: {"date": "2026-11-08T23:15:03Z", "gpu": "NVIDIA GeForce RTX 5090, 595.99.02, 32607, 12.0", "host": "x86_64", "env_commit": "?"}

## plain: q15-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_G6 (tg_deep): -: 593.01, 0: 590.12, 1: 592.99, default again 592.44 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 40419.40, 256: 39900.70, 1024: 40653.30, default again 40394.80 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 40504.50, 128: 40827.60, 256: 40870.70, default again 40704.00 (noise 0.5%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 40578.70, -1: 40432.50, 2: 40095.00, default again 40317.90 (noise 0.6%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 40329.40 | 40328.20 | 1.000 |
| pp at depth 4096 | 32415.90 | 32715.05 | 0.991 |
| tg at depth 0 | 647.05 | 646.35 | 1.001 |
| tg at depth 4096 | 592.54 | 591.67 | 1.001 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 40442.90, tg128 638.96 tokens/s

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.011794 | 0.011794 |


## Alerts

- default pp at depth 0: samples spread 37% (25899.50-40991.20 tokens/s)
- default pp at depth 4096: samples spread 25% (25956.30-34023.60 tokens/s)
- tuned pp at depth 0: samples spread 39% (25207.20-40752.10 tokens/s)
- tuned pp at depth 4096: samples spread 23% (26852.80-34242.20 tokens/s)

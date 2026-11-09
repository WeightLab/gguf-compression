# autotune: q15-Q4_K_M.gguf

Conditions: {"date": "2026-11-09T00:34:17Z", "gpu": "NVIDIA H100 NVL, 595.91.07, 95830, 9.0", "host": "x86_64", "env_commit": "?"}

## plain: q15-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_G6 (tg_deep): -: 514.16, 0: 512.67, 1: 518.37, default again 518.90 (noise 0.9%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 25763.10, 256: 25445.00, 1024: 25646.90, default again 25606.40 (noise 0.6%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 25734.20, 128: 25613.50, 256: 27118.80, default again 26777.30 (noise 4.1%, gain needed 8.1%) -> -
- GQZ_FA_PB_MAX (pp): -: 26984.20, -1: 26965.70, 2: 25670.00, default again 25644.00 (noise 5.0%, gain needed 9.9%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 25766.55 | 25754.90 | 1.000 |
| pp at depth 4096 | 21107.95 | 20847.35 | 1.013 |
| tg at depth 0 | 560.83 | 559.94 | 1.002 |
| tg at depth 4096 | 513.24 | 514.72 | 0.997 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 26446.80, tg128 552.65 tokens/s

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.012596 | 0.012596 |


## Alerts

- default pp at depth 0: samples spread 39% (16907.50-26836.90 tokens/s)
- default pp at depth 4096: samples spread 26% (17650.70-23053.30 tokens/s)
- tuned pp at depth 0: samples spread 39% (16790.60-26922.00 tokens/s)
- tuned pp at depth 4096: samples spread 38% (14920.70-22777.70 tokens/s)

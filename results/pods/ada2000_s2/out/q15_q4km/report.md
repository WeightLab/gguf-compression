# autotune: q15-Q4_K_M.gguf

Conditions: {"date": "2026-11-08T22:49:28Z", "gpu": "NVIDIA RTX 2000 Ada Generation, 595.91.07, 16380, 8.9", "host": "x86_64", "env_commit": "?"}

## plain: q15-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_G6 (tg_deep): -: 150.33, 0: 150.25, 1: 150.12, default again 150.24 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 8689.34, 256: 8577.86, 1024: 8576.32, default again 8586.16 (noise 1.2%, gain needed 2.4%) -> -
- GQZ_FA_STRIDE (pp): -: 8606.76, 128: 8625.91, 256: 8577.03, default again 8589.78 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 8572.07, -1: 8670.14, 2: 8582.68, default again 8676.08 (noise 1.2%, gain needed 2.4%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 8545.52 | 8580.63 | 0.996 |
| pp at depth 4096 | 7077.66 | 6794.52 | 1.042 |
| tg at depth 0 | 168.65 | 168.61 | 1.000 |
| tg at depth 4096 | 149.42 | 149.30 | 1.001 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 8566.41, tg128 167.90 tokens/s

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.011499 | 0.011499 |


## Alerts

- default pp at depth 4096: samples spread 10% (6626.00-7362.24 tokens/s)
- tuned pp at depth 0: samples spread 11% (7707.64-8650.77 tokens/s)
- tuned pp at depth 4096: samples spread 10% (6673.92-7362.10 tokens/s)

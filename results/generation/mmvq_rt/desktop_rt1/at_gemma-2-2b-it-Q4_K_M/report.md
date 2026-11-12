# autotune: gemma-2-2b-it-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T12:06:39Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "4288ca5"}

## plain: gemma-2-2b-it-Q4_K_M.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q4_K": 921.4, "Q6_K": 701.4, "F32": 0.9}, "size": 1708582752, "kv_heads": 4, "key_len": 256, "value_len": 256}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 40.12, 1x4: 44.07, 1x2: 42.72, 2x2: 39.30, 4x1: 33.65, default again 37.26 (noise 7.1%, gain needed 14.3%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 39.03, 1x2: 41.16, 1x1: 40.12, 2x1: 37.20, 4x1: 34.65, default again 40.09 (noise 2.7%, gain needed 5.5%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 726.34, 256: 724.75, 1024: 669.40, default again 673.71 (noise 7.2%, gain needed 14.5%) -> -
- GQZ_FA_STRIDE (pp): -: 672.18, 128: 709.00, 256: 699.72, default again 707.54 (noise 5.3%, gain needed 10.5%) -> -
- GQZ_FA_PB_MAX (pp): -: 704.77, -1: 699.66, 2: 700.29, default again 687.15 (noise 2.5%, gain needed 5.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 716.13 | 717.62 | 0.998 |
| pp at depth 4096 | 404.54 | 402.72 | 1.005 |
| tg at depth 0 | 39.52 | 39.98 | 0.989 |
| tg at depth 4096 | 33.69 | 34.28 | 0.983 |

The defaults were kept: no switch gained enough.


## Alerts

- default tg at depth 4096: samples spread 35% (22.37-34.32 tokens/s)
- tuned tg at depth 0: samples spread 44% (22.45-40.11 tokens/s)
- tuned pp at depth 4096: samples spread 64% (154.68-412.20 tokens/s)

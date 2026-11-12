# autotune: aq_pure_Q6_K.gguf

Conditions: {"date": "2026-11-12T12:11:34Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "4288ca5"}

## plain: aq_pure_Q6_K.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": false, "types": {"Q6_K": 1589.4, "F32": 0.5}, "size": 1673007520, "kv_heads": 8, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 50.20, 1x4: 47.66, 1x2: 51.48, 2x2: 51.64, 4x1: 48.04, default again 50.06 (noise 0.3%, gain needed 2.0%) -> 2x2
- LLAMA_MMVQ_FUSED (tg): -: 48.25, 1x2: 51.33, 1x1: 51.64, 2x1: 51.83, 4x1: 50.06, default again 51.61 (noise 7.0%, gain needed 13.9%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 925.09, 256: 888.15, 1024: 877.21, default again 832.68 (noise 10.0%, gain needed 20.0%) -> -
- GQZ_FA_STRIDE (pp): -: 926.40, 128: 923.03, 256: 910.99, default again 926.04 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 925.85, -1: 916.84, 2: 917.67, default again 860.48 (noise 7.1%, gain needed 14.1%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 887.32 | 914.81 | 0.970 |
| pp at depth 4096 | 506.16 | 506.57 | 0.999 |
| tg at depth 0 | 48.27 | 49.70 | 0.971 |
| tg at depth 4096 | 40.41 | 41.08 | 0.984 |


## Alerts

- default tg at depth 0: samples spread 51% (25.87-50.32 tokens/s)
- tuned tg at depth 0: samples spread 51% (26.01-51.16 tokens/s)

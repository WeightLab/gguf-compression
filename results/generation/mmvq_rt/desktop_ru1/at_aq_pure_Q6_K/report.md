# autotune: aq_pure_Q6_K.gguf

Conditions: {"date": "2026-11-12T12:35:57Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d22a2b2"}

## plain: aq_pure_Q6_K.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": false, "types": {"Q6_K": 1589.4, "F32": 0.5}, "size": 1673007520, "kv_heads": 8, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 51.23/50.26/48.60, 1x4: 50.32/51.23/52.95, 1x2: 50.27/50.65/52.67, 2x2: 50.26/49.99/52.54, 4x1: 48.60/46.59/46.58 (per process; noise 1.9%, gain needed 3.8%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 48.33/50.43/51.23, 1x2: 49.83/50.61/52.86, 1x1: 51.01/48.05/49.08, 2x1: 51.35/48.28/48.67, 4x1: 49.62/49.66/46.63 (per process; noise 1.6%, gain needed 3.1%) -> 1x2
- GQZ_FA_SCAN_MIN (pp): -: 940.99/941.73/905.88, 256: 942.97/942.28/890.33, 1024: 892.19/857.78/835.75 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 883.50/942.21/911.58, 128: 938.03/938.06/908.96, 256: 926.92/925.36/868.85 (per process; noise 3.3%, gain needed 6.5%) -> -
- GQZ_FA_PB_MAX (pp): -: 882.34/942.04/934.14, -1: 880.42/933.23/911.75, 2: 932.98/931.91/911.99 (per process; noise 0.8%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 914.76 | 932.36 | 0.981 |
| pp at depth 4096 | 516.70 | 515.75 | 1.002 |
| tg at depth 0 | 49.35 | 50.26 | 0.982 |
| tg at depth 4096 | 41.87 | 42.89 | 0.976 |


## Alerts

- default tg at depth 0: samples spread 57% (23.81-51.15 tokens/s)
- tuned pp at depth 0: samples spread 87% (147.21-935.00 tokens/s)
- tuned tg at depth 0: samples spread 59% (23.31-51.90 tokens/s)

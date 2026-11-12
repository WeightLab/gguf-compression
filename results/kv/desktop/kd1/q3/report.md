# autotune: aq_pure_Q6_K.gguf

Conditions: {"date": "2026-11-12T10:08:39Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "30e9fc2"}

## plain: aq_pure_Q6_K.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": false, "types": {"Q6_K": 1589.4, "F32": 0.5}, "size": 1673007520}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_SCAN_MIN (pp): -: 912.07, 256: 913.04, 1024: 867.12, default again 913.96 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 913.55, 128: 910.55, 256: 899.26, default again 913.59 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 911.53, -1: 901.69, 2: 901.33, default again 911.70 (noise 0.0%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 912.52 | 906.70 | 1.006 |
| pp at depth 4096 | 499.04 | 498.40 | 1.001 |
| tg at depth 0 | 49.51 | 49.50 | 1.000 |
| tg at depth 4096 | 40.44 | 40.39 | 1.001 |

The defaults were kept: no switch gained enough.

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size from llama.cpp's log at context 2048. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | None | 0.0 | None | 49.43 | 34.26 | 1.000 | compiled |
| q8_0 q8_0 | None | 0.002461 | 98.045 | 48.08 | 33.44 | 0.976 | compiled |
| q8_0 q4_0 | None | 0.007569 | 96.725 | 47.71 | 33.23 | 0.970 | compiled |
| q4_0 q4_0 | None | 0.428874 | 76.344 | 47.87 | 33.38 | 0.974 | compiled |

No KV type under KLD 0.01: keep f16.


## Alerts

- default tg at depth 4096: samples spread 42% (23.62-40.49 tokens/s)
- tuned tg at depth 4096: samples spread 42% (23.70-40.51 tokens/s)

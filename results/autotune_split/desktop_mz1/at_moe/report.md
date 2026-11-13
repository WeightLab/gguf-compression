# autotune: DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T20:59:36Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "208bd60"}

## plain: DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf

Header: {"arch": "deepseek2", "n_layer": 27, "n_expert": 64, "n_ctx_train": 163840, "gqa": 1, "idx8": false, "types": {"Q4_K": 5688.1, "Q8_0": 2266.7, "Q5_0": 1694.0, "Q6_K": 218.2, "F32": 13.5}, "size": 10364416768, "kv_heads": 16, "key_len": 192, "value_len": 128}

- placement tried (layers, pinned): 6/0: 14.62, 6/1: 16.15, 7/0: 11.37, 7/1: 16.92, 8/0: 16.61, 8/1: 17.08, 9/0: 16.86, 9/1: 15.52, 10/0: 12.62, 10/1: 12.03, 11/0: 10.92, 11/1: 10.70
- placement: -ngl 8 {}

- LLAMA_MMVQ_PLAIN (tg): -: 16.43/16.65/16.87, 1x4: 16.49/17.04/16.92, 1x2: 17.02/16.53/14.50, 2x2: 16.54/17.01/16.84, 4x1: 14.48/16.14/14.92 (per process; noise 1.3%, gain needed 2.7%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 16.56/15.99/15.69, 1x2: 16.73/15.79/16.26, 1x1: 15.79/16.66/16.79, 2x1: 16.72/16.78/16.57, 4x1: 16.42/15.96/15.02 (per process; noise 3.4%, gain needed 6.9%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 205.23/204.75/204.08, 256: 205.16/204.09/205.02, 1024: 204.39/206.41/203.77 (per process; noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 204.56/205.44/205.57, 128: 206.27/203.79/203.77, 256: 204.47/204.82/204.94 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 198.64/200.53/201.41, -1: 205.07/204.54/204.82, 2: 205.86/204.92/200.00 (per process; noise 0.4%, gain needed 2.0%) -> 2; again -: 204.16/198.82/203.26, 2: 203.61/204.27/203.53 (gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 205.26 | 191.92 | 1.070 |
| pp at depth 4096 | 63.91 | 64.16 | 0.996 |
| tg at depth 0 | 15.17 | 15.65 | 0.969 |
| tg at depth 4096 | 3.64 | 3.60 | 1.012 |

The defaults were kept: no switch gained enough.

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 4096; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 4096 | rate at 4096 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 540.0 | 0.0 | None | 12.30 | 3.29 | 1.000 | compiled |
| q8_0 q8_0 | 286.9 | 0.007012 | 96.579 | 11.62 | 4.73 | 1.435 | compiled |
| q8_0 q4_0 | 232.9 | 0.012153 | 94.77 | 15.86 | 5.05 | 1.532 | compiled |
| q4_0 q4_0 | 151.9 | 0.054918 | 90.469 | 17.07 | 5.30 | 1.609 | compiled |

Suggested: `-ctk q8_0 -ctv q8_0`: cache 286.9 MiB against 540.0, KLD 0.007012, rate at depth 4096 1.435 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.015228 | 0.015228 |


## Alerts

- default pp at depth 0: samples spread 11% (183.78-205.29 tokens/s)
- default tg at depth 0: samples spread 48% (10.66-16.49 tokens/s)
- default pp at depth 4096: samples spread 31% (44.12-64.05 tokens/s)
- tuned pp at depth 0: samples spread 64% (81.53-204.45 tokens/s)
- tuned tg at depth 0: samples spread 54% (8.95-16.41 tokens/s)
- tuned pp at depth 4096: samples spread 32% (43.92-64.47 tokens/s)

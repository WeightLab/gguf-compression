# autotune: aq_eqtime.gguf

Conditions: {"date": "2026-11-14T09:23:38Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d218a923"}

## plain: aq_eqtime.gguf

Header: {"arch": "qwen2", "n_layer": 48, "n_expert": 0, "n_ctx_train": 32768, "gqa": 5, "idx8": false, "types": {"Q4_K": 5438.0, "Q5_K": 2426.9, "Q6_K": 728.0, "F32": 3.2}, "size": 9019609408, "kv_heads": 8, "key_len": 128, "value_len": 128}

- placement tried (layers, pinned): 16/0: 4.00, 16/1: 4.52, 17/0: 4.79, 17/1: 4.68, 18/0: 4.44, 18/1: 4.82, 19/0: 4.80, 19/1: 3.53, 20/0: 4.10, 20/1: 3.10, 21/0: 3.69, 21/1: 2.55
- placement: -ngl 18 {}

- LLAMA_MMVQ_PLAIN (tg): -: 4.27/4.52/4.65, 1x4: 4.38/4.69/4.51, 1x2: 4.43/4.47/4.79, 2x2: 4.48/4.56/4.80, 4x1: 4.38/4.66/4.26 (per process; noise 2.8%, gain needed 5.6%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 4.42/4.45/4.74, 1x2: 4.47/4.64/4.32, 1x1: 4.31/4.62/4.89, 2x1: 4.58/4.42/4.76, 4x1: 4.57/4.75/4.24 (per process; noise 6.1%, gain needed 12.3%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 97.54/95.91/94.39, 256: 97.55/97.28/96.75, 1024: 94.48/94.01/93.65 (per process; noise 1.7%, gain needed 3.3%) -> -
- GQZ_FA_STRIDE (pp): -: 96.95/96.73/96.81, 128: 95.32/95.72/96.02, 256: 95.98/95.60/94.72 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 96.34/96.37/96.39, -1: 96.98/96.32/96.29, 2: 95.97/95.45/96.08 (per process; noise 0.0%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 96.62 | 67.04 | 1.441 |
| pp at depth 4096 | 32.99 | 33.00 | 1.000 |
| tg at depth 0 | 4.38 | 4.36 | 1.005 |
| tg at depth 4096 | 1.38 | 1.35 | 1.023 |

The defaults were kept: no switch gained enough.

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 4096; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 4096 | rate at 4096 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 384.0 | 0.0 | None | 4.26 | 1.36 | 1.000 | compiled |
| q8_0 q8_0 | 204.0 | 0.001653 | 98.094 | 4.12 | 1.57 | 1.152 | compiled |
| q8_0 q4_0 | 156.0 | 0.002936 | 97.703 | 4.22 | 1.83 | 1.343 | compiled |
| q4_0 q4_0 | 108.0 | 0.008578 | 96.041 | 4.54 | 2.09 | 1.534 | compiled |

Suggested: `-ctk q4_0 -ctv q4_0`: cache 108.0 MiB against 384.0, KLD 0.008578, rate at depth 4096 1.534 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.002589 | 0.002589 |


## Alerts

- default pp at depth 0: samples spread 60% (56.67-96.88 tokens/s)
- default pp at depth 4096: samples spread 11% (30.03-33.40 tokens/s)
- tuned pp at depth 0: samples spread 18% (55.68-67.95 tokens/s)
- tuned pp at depth 4096: samples spread 11% (29.87-33.33 tokens/s)

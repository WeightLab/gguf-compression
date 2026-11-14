# autotune: aq_Q4_K_M-C3-tuned.gguf

Conditions: {"date": "2026-11-13T19:51:22Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d218a923"}

## plain: aq_Q4_K_M-C3-tuned.gguf

Header: {"arch": "qwen2", "n_layer": 48, "n_expert": 0, "n_ctx_train": 32768, "gqa": 5, "idx8": false, "types": {"Q4_K": 6526.4, "Q6_K": 2036.4, "F32": 3.2}, "size": 8988111136, "kv_heads": 8, "key_len": 128, "value_len": 128}

- placement tried (layers, pinned): 16/0: 3.85, 16/1: 4.34, 17/0: 4.76, 17/1: 4.06, 18/0: 4.96, 18/1: 4.99, 19/0: 4.69, 19/1: 4.07, 20/0: 3.22, 20/1: 3.67, 21/0: 3.08, 21/1: 2.75
- placement: -ngl 18 {}

- LLAMA_MMVQ_PLAIN (tg): -: 3.82/4.52/4.53, 1x4: 4.36/4.55/3.84, 1x2: 4.54/4.49/4.54, 2x2: 4.03/3.83/4.31, 4x1: 4.49/4.49/4.54 (per process; noise 0.2%, gain needed 2.0%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 4.57/4.90/4.85, 1x2: 3.80/4.91/4.09, 1x1: 4.62/4.88/4.88, 2x1: 4.85/3.99/4.89, 4x1: 4.02/4.81/4.78 (per process; noise 0.9%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 103.34/102.84/102.99, 256: 102.95/102.91/102.93, 1024: 100.36/100.72/100.54 (per process; noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 103.02/102.87/104.82, 128: 102.16/102.39/104.49, 256: 101.89/102.15/103.63 (per process; noise 1.7%, gain needed 3.4%) -> -
- GQZ_FA_PB_MAX (pp): -: 104.90/104.83/105.01, -1: 104.24/104.34/104.08, 2: 103.88/104.22/104.28 (per process; noise 0.1%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 105.56 | 105.66 | 0.999 |
| pp at depth 4096 | 28.13 | 27.69 | 1.016 |
| tg at depth 0 | 4.03 | 4.02 | 1.003 |
| tg at depth 4096 | 1.42 | 1.42 | 0.999 |

The defaults were kept: no switch gained enough.

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 4096; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 4096 | rate at 4096 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 384.0 | 0.0 | None | 4.61 | 1.43 | 1.000 | compiled |
| q8_0 q8_0 | 204.0 | 0.001402 | 98.143 | 4.62 | 1.72 | 1.201 | compiled |
| q8_0 q4_0 | 156.0 | 0.002612 | 97.41 | 4.61 | 1.88 | 1.313 | compiled |
| q4_0 q4_0 | 108.0 | 0.008011 | 95.992 | 3.70 | 2.23 | 1.558 | compiled |

Suggested: `-ctk q4_0 -ctv q4_0`: cache 108.0 MiB against 384.0, KLD 0.008011, rate at depth 4096 1.558 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.002084 | 0.002084 |


## Alerts

- default pp at depth 4096: samples spread 24% (27.58-34.20 tokens/s)
- tuned pp at depth 4096: samples spread 24% (27.62-34.33 tokens/s)

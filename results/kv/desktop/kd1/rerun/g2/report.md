# autotune: gemma-2-2b-it-Q6_K.gguf

Conditions: {"date": "2026-11-12T10:28:28Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "?"}

## plain: gemma-2-2b-it-Q6_K.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q6_K": 2045.0, "F32": 0.9}, "size": 2151393120, "kv_heads": 4, "key_len": 256, "value_len": 256}

- fits: every layer on the GPU
- placement: -ngl 99 {}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8064; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8064 | rate at 8064 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 208.0 | 0.0 | None | 31.85 | 27.27 | 1.000 | compiled |
| q8_0 q8_0 | 110.5 | 0.000748 | 98.338 | 30.06 | 18.68 | 0.685 | compiled |
| q8_0 q4_0 | 84.5 | 0.002871 | 96.823 | 29.75 | 19.38 | 0.711 | compiled |
| q4_0 q4_0 | 58.5 | 0.006321 | 95.112 | 31.31 | 19.07 | 0.699 | compiled |

Smallest, slower at depth: `-ctk q4_0 -ctv q4_0`: cache 58.5 MiB, KLD 0.006321, rate at depth 8064 0.699 of f16's.


## Alerts

- none

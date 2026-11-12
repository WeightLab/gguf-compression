# autotune: aq_pure_Q6_K.gguf

Conditions: {"date": "2026-11-12T10:23:15Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "?"}

## plain: aq_pure_Q6_K.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": false, "types": {"Q6_K": 1589.4, "F32": 0.5}, "size": 1673007520, "kv_heads": 8, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 224.0 | 0.0 | None | 50.42 | 35.08 | 1.000 | compiled |
| q8_0 q8_0 | 119.0 | 0.002461 | 98.045 | 45.40 | 32.03 | 0.913 | compiled |
| q8_0 q4_0 | 91.0 | 0.007569 | 96.725 | 44.27 | 32.63 | 0.930 | compiled |
| q4_0 q4_0 | 63.0 | 0.428874 | 76.344 | 47.74 | 32.84 | 0.936 | compiled |

Smallest, slower at depth: `-ctk q8_0 -ctv q4_0`: cache 91.0 MiB, KLD 0.007569, rate at depth 8192 0.930 of f16's.


## Alerts

- none

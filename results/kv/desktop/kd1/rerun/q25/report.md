# autotune: Qwen2.5-1.5B-Instruct-Q8_0.gguf

Conditions: {"date": "2026-11-12T10:26:03Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "?"}

## plain: Qwen2.5-1.5B-Instruct-Q8_0.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q8_0": 1564.1, "F32": 0.6}, "size": 1646573312, "kv_heads": 2, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 56.0 | 0.0 | None | 52.49 | 45.21 | 1.000 | compiled |
| q8_0 q8_0 | 29.8 | 0.004898 | 96.579 | 45.84 | 38.00 | 0.841 | compiled |
| q8_0 q4_0 | 22.8 | 0.009114 | 95.455 | 49.38 | 39.00 | 0.863 | compiled |
| q4_0 q4_0 | 15.8 | 5.890163 | 4.448 | 47.73 | 36.91 | 0.816 | compiled |

Smallest, slower at depth: `-ctk q8_0 -ctv q4_0`: cache 22.8 MiB, KLD 0.009114, rate at depth 8192 0.863 of f16's.


## Alerts

- none

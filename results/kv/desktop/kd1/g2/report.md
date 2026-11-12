# autotune: gemma-2-2b-it-Q6_K.gguf

Conditions: {"date": "2026-11-12T10:16:30Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "30e9fc2"}

## plain: gemma-2-2b-it-Q6_K.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q6_K": 2045.0, "F32": 0.9}, "size": 2151393120}

- fits: every layer on the GPU
- placement: -ngl 99 {}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8064; cache size from llama.cpp's log at context 2048. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8064 | rate at 8064 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | None | 0.0 | None | 32.90 | 25.55 | 1.000 | compiled |
| q8_0 q8_0 | None | 0.000748 | 98.338 | 30.87 | 20.53 | 0.803 | compiled |
| q8_0 q4_0 | None | 0.002871 | 96.823 | 31.99 | 19.39 | 0.759 | compiled |
| q4_0 q4_0 | None | 0.006321 | 95.112 | 30.69 | 18.87 | 0.739 | compiled |

No KV type under KLD 0.01: keep f16.


## Alerts

- none

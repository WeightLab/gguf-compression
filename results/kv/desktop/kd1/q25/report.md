# autotune: Qwen2.5-1.5B-Instruct-Q8_0.gguf

Conditions: {"date": "2026-11-12T10:14:25Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "30e9fc2"}

## plain: Qwen2.5-1.5B-Instruct-Q8_0.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q8_0": 1564.1, "F32": 0.6}, "size": 1646573312}

- fits: every layer on the GPU
- placement: -ngl 99 {}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size from llama.cpp's log at context 2048. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | None | 0.0 | None | 51.10 | 44.16 | 1.000 | compiled |
| q8_0 q8_0 | None | 0.004898 | 96.579 | 49.20 | 39.27 | 0.889 | compiled |
| q8_0 q4_0 | None | 0.009114 | 95.455 | 47.59 | 38.20 | 0.865 | compiled |
| q4_0 q4_0 | None | 5.890163 | 4.448 | 48.64 | 39.91 | 0.904 | compiled |

No KV type under KLD 0.01: keep f16.


## Alerts

- none

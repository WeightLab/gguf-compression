# autotune: aq_Q4_K_M-C3-tuned.gguf

Conditions: {"date": "2026-11-14T17:00:47Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "e2fa18ad", "argv": ["~/compression/gqz_live/nx_src/autotune/autotune.py", "--bin", "~/compression/mixed-precision-quantization/work/llama.cpp-nx/build-cuda/bin", "--model", "~/compression/qc14/w/aq_Q4_K_M-C3-tuned.gguf", "--text", "~/compression/gqz_live/C1p.txt", "--out", "~/compression/gqz_live/nx1/at_depth", "--kv-only", "--place-depth", "4096"], "build": {"libggml-cuda.so": "30d19b6d3f3435ee", "libggml-base.so": "87a45568c2655eb2", "libllama.so": "31e68d0cde36be07"}}

## plain: aq_Q4_K_M-C3-tuned.gguf

Header: {"arch": "qwen2", "n_layer": 48, "n_expert": 0, "n_ctx_train": 32768, "gqa": 5, "idx8": false, "types": {"Q4_K": 6526.4, "Q6_K": 2036.4, "F32": 3.2}, "size": 8988111136, "kv_heads": 8, "key_len": 128, "kv_lora_rank": 0, "rope_dim": 0, "value_len": 128}

- placement tried (layers, pinned): 16/0: 1.48, 16/1: 1.47, 17/0: 1.56, 17/1: 1.52, 18/0: 1.43, 18/1: 1.42, 19/0: 1.29, 19/1: 1.30, 20/0: 1.35, 20/1: 1.24, 21/0: 1.23, 21/1: 1.23
- placement: -ngl 17 {'GGML_CUDA_NO_PINNED': '1'}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size at context 2048 as llama.cpp logs it, else estimated from the header. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (logged by llama.cpp, else estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 384.0 (logged) | 0.0 | None | 4.19 | 0.73 | 1.000 | compiled |
| q8_0 q8_0 | 204.0 (logged) | 0.001373 | 98.143 | 4.15 | 0.90 | 1.241 | compiled |
| q8_0 q4_0 | 156.0 (logged) | 0.002578 | 97.361 | 3.70 | 0.98 | 1.340 | compiled |
| q4_0 q4_0 | 108.0 (logged) | 0.007971 | 96.041 | 3.62 | 1.17 | 1.602 | compiled |

Suggested: `-ctk q4_0 -ctv q4_0`: cache 108.0 MiB against 384.0, KLD 0.007971, rate at depth 8192 1.602 of f16's.


## Alerts

- none

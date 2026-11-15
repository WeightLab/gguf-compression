# autotune: aq_eqtime.gguf

Conditions: {"date": "2026-11-14T23:42:28Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "e134c48f", "argv": ["~/compression/gqz_live/fv_src/autotune/autotune.py", "--bin", "~/compression/mixed-precision-quantization/work/llama.cpp-nx/build-cuda/bin", "--model", "~/compression/qc14/w/aq_eqtime.gguf", "--text", "~/compression/gqz_live/C1p.txt", "--out", "~/compression/gqz_live/fv1/at_eqtime", "--kv-only", "--kv-depth", "4096"], "build": {"libggml-cuda.so": "30d19b6d3f3435ee", "libggml-base.so": "87a45568c2655eb2", "libllama.so": "31e68d0cde36be07"}}

## plain: aq_eqtime.gguf

Header: {"arch": "qwen2", "n_layer": 48, "n_expert": 0, "n_ctx_train": 32768, "gqa": 5, "idx8": false, "types": {"Q4_K": 5438.0, "Q5_K": 2426.9, "Q6_K": 728.0, "F32": 3.2}, "size": 9019609408, "kv_heads": 8, "key_len": 128, "kv_lora_rank": 0, "rope_dim": 0, "value_len": 128}

- placement tried (layers, pinned): 16/0: 3.73, 16/1: 3.92, 17/0: 4.88, 17/1: 4.28, 18/0: 3.49, 18/1: 3.94, 19/0: 3.27, 19/1: 2.87, 20/0: 2.59, 20/1: 2.54, 21/0: 2.36, 21/1: 2.63
- server check (context 4096): 17: ok
- placement: -ngl 17 {'GGML_CUDA_NO_PINNED': '1'}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 4096; cache size at context 2048 as llama.cpp logs it, else estimated from the header. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (logged by llama.cpp, else estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 4096 | rate at 4096 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 384.0 (logged) | 0.0 | None | 4.08 | 1.34 | 1.000 | compiled |
| q8_0 q8_0 | 204.0 (logged) | 0.001688 | 97.752 | 3.89 | 1.55 | 1.150 | compiled |
| q8_0 q4_0 | 156.0 (logged) | 0.002816 | 97.556 | 3.83 | 1.82 | 1.354 | compiled |
| q4_0 q4_0 | 108.0 (logged) | 0.008578 | 96.041 | 3.72 | 2.24 | 1.664 | compiled |

Suggested: `-ctk q4_0 -ctv q4_0`: cache 108.0 MiB against 384.0, KLD 0.008578, rate at depth 4096 1.664 of f16's.

## Flash attention (suggestion, not applied)

`-fa 0` against `-fa 1`, 3 processes each, alternated; tokens/s, best process's median. KLD of off against on: 2 chunks of 2048 tokens, f16 cache.

| test | -fa 1 | -fa 0 | off / on |
|---|---|---|---|
| pp at depth 0 | 101.70 | 98.14 | 0.965 |
| pp at depth 4096 | 34.64 | 27.22 | 0.786 |
| tg at depth 0 | 4.18 | 4.08 | 0.976 |
| tg at depth 4096 | 1.35 | 1.63 | 1.206 |

Generation at depth 4096: noise 0.7%, gain needed 2.0% -> -fa 0; KLD 0.001588, same top 97.898 %.
Suggested: `-fa 0` (check the prompt rows above; a quantized V cache needs flash attention on).


## Alerts

- none

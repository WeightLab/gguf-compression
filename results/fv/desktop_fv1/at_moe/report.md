# autotune: DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-14T23:05:49Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "e134c48f", "argv": ["~/compression/gqz_live/fv_src/autotune/autotune.py", "--bin", "~/compression/mixed-precision-quantization/work/llama.cpp-nx/build-cuda/bin", "--model", "~/compression/gguf-models/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf", "--text", "~/compression/gqz_live/C1p.txt", "--out", "~/compression/gqz_live/fv1/at_moe", "--kv-only", "--kv-depth", "4096"], "build": {"libggml-cuda.so": "30d19b6d3f3435ee", "libggml-base.so": "87a45568c2655eb2", "libllama.so": "31e68d0cde36be07"}}

## plain: DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf

Header: {"arch": "deepseek2", "n_layer": 27, "n_expert": 64, "n_ctx_train": 163840, "gqa": 1, "idx8": false, "types": {"Q4_K": 5688.1, "Q8_0": 2266.7, "Q5_0": 1694.0, "Q6_K": 218.2, "F32": 13.5}, "size": 10364416768, "kv_heads": 16, "key_len": 192, "kv_lora_rank": 512, "rope_dim": 64, "value_len": 128}

- placement tried (layers, pinned): 6/0: 14.80, 6/1: 15.96, 7/0: 16.41, 7/1: 16.81, 8/0: 16.51, 8/1: 17.08, 9/0: 16.53, 9/1: 11.74, 10/0: 17.24, 10/1: 17.32, 11/0: 7.87, 11/1: 11.23
- server check (context 4096): 10: ok
- placement: -ngl 10 {}

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 4096; cache size at context 2048 as llama.cpp logs it, else estimated from the header. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (logged by llama.cpp, else estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 4096 | rate at 4096 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 540.0 (logged) | 0.0 | None | 11.71 | 3.16 | 1.000 | compiled |
| q8_0 q8_0 | 286.88 (logged) | 0.006948 | 96.774 | 13.84 | 4.37 | 1.382 | compiled |
| q8_0 q4_0 | 232.88 (logged) | 0.01236 | 94.575 | 13.51 | 4.48 | 1.416 | compiled |
| q4_0 q4_0 | 151.88 (logged) | 0.054643 | 90.078 | 14.54 | 4.84 | 1.530 | compiled |

Suggested: `-ctk q8_0 -ctv q8_0`: cache 286.88 MiB against 540.0, KLD 0.006948, rate at depth 4096 1.382 of f16's.

## Flash attention (suggestion, not applied)

`-fa 0` against `-fa 1`, 3 processes each, alternated; tokens/s, best process's median. KLD of off against on: 2 chunks of 2048 tokens, f16 cache.

| test | -fa 1 | -fa 0 | off / on |
|---|---|---|---|
| pp at depth 0 | 157.01 | 178.84 | 1.139 |
| pp at depth 4096 | 52.13 | 87.66 | 1.682 |
| tg at depth 0 | 17.65 | 16.56 | 0.938 |
| tg at depth 4096 | 3.47 | 6.31 | 1.817 |

Generation at depth 4096: noise 1.1%, gain needed 2.3% -> -fa 0; KLD 0.006111, same top 96.53 %.
Suggested: `-fa 0` (check the prompt rows above; a quantized V cache needs flash attention on).


## Alerts

- speed falls at 11 GPU layers (pinned 0): 7.87 after 17.24 tokens/s, memory spilled

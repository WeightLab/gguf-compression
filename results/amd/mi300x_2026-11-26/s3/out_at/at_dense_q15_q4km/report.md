# autotune: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-26T07:22:31Z", "gpu": "AMD Instinct MI300X VF, 7.1.3.31500000, 196288, gfx942", "host": "x86_64", "env_commit": "baef0591", "argv": ["/root/g/repo/autotune/autotune.py", "--bin", "/root/g/w/v1-gqz/build-hip/bin", "--ref-bin", "/root/g/w/v1-stock/build-hip/bin", "--model", "/root/g/w/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf", "--text", "/root/g/in/C1p.txt", "--out", "/root/g/out_at/at_dense_q15_q4km"], "build": {"libggml-hip.so": "07b625e0f0e1d4b5", "libggml-base.so": "bab73283c06c9308", "libllama.so": "bc041f1ce6f9bcda"}}

## plain: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048768, "kv_heads": 2, "key_len": 128, "kv_lora_rank": 0, "rope_dim": 0, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_G6 (tg_deep): -: 445.82/448.65/451.87, 0: 451.78/453.77/447.58, 1: 452.16/452.80/452.60 (per process; noise 0.7%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 29860.70/29820.00/29718.50, 256: 29404.10/29463.30/28907.90, 1024: 29241.00/29572.10/29902.20 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 29286.70/29776.80/29772.00, 128: 29588.20/29525.90/29916.60, 256: 27302.10/29440.30/29914.20 (per process; noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 29704.10/29976.50/29658.50, -1: 29504.50/29879.30/29907.90, 2: 29684.40/29405.00/28849.20 (per process; noise 0.9%, gain needed 2.0%) -> -
- GGML_CUDA_GRAPH_OPT (tg): -: 468.01/473.69/396.02, 1: 432.09/431.92/432.75 (per process; noise 1.2%, gain needed 2.4%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 29895.40 | 29534.30 | 1.012 |
| pp at depth 4096 | 25023.70 | 24812.80 | 1.008 |
| tg at depth 0 | 476.98 | 477.88 | 0.998 |
| tg at depth 4096 | 455.36 | 454.53 | 1.002 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 29634.40, tg128 466.61 tokens/s

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size at context 2048 as llama.cpp logs it, else estimated from the header. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (logged by llama.cpp, else estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 56.0 (logged) | 0.0 | None | 473.44 | 426.83 | 1.000 | compiled |
| q8_0 q8_0 | 29.75 (logged) | 0.004416 | 96.383 | 400.81 | 367.36 | 0.861 | compiled |
| q8_0 q4_0 | 22.75 (logged) | 0.008652 | 95.21 | 394.18 | 362.86 | 0.850 | compiled |
| q4_0 q4_0 | 15.75 (logged) | 5.743071 | 4.252 | 399.58 | 348.79 | 0.817 | compiled |

Smallest, slower at depth: `-ctk q8_0 -ctv q4_0`: cache 22.75 MiB, KLD 0.008652, rate at depth 8192 0.850 of f16's.

## Flash attention (suggestion, not applied)

`-fa 0` against `-fa 1`, 3 processes each, alternated; tokens/s, best process's median. KLD of off against on: 2 chunks of 2048 tokens, f16 cache.

| test | -fa 1 | -fa 0 | off / on |
|---|---|---|---|
| pp at depth 0 | 23706.10 | 26515.05 | 1.118 |
| pp at depth 8192 | 21471.20 | 14519.30 | 0.676 |
| tg at depth 0 | 474.02 | 464.53 | 0.980 |
| tg at depth 8192 | 424.74 | 246.93 | 0.581 |

Generation at depth 8192: noise 0.5%, gain needed 2.0% -> -fa 1; KLD 0.051393, same top 92.669 %.
Flash attention on kept.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.013536 | 0.013536 |


## Alerts

- default pp at depth 0: samples spread 55% (13716.80-30020.00 tokens/s)
- tuned pp at depth 0: samples spread 54% (14072.70-29932.30 tokens/s)

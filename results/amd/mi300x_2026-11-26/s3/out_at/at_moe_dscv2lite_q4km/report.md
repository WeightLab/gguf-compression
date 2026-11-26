# autotune: DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-26T07:24:10Z", "gpu": "AMD Instinct MI300X VF, 7.1.3.31500000, 196288, gfx942", "host": "x86_64", "env_commit": "baef0591", "argv": ["/root/g/repo/autotune/autotune.py", "--bin", "/root/g/w/v1-gqz/build-hip/bin", "--ref-bin", "/root/g/w/v1-stock/build-hip/bin", "--model", "/root/g/w/models/DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf", "--text", "/root/g/in/C1p.txt", "--out", "/root/g/out_at/at_moe_dscv2lite_q4km"], "build": {"libggml-hip.so": "07b625e0f0e1d4b5", "libggml-base.so": "bab73283c06c9308", "libllama.so": "bc041f1ce6f9bcda"}}

## plain: DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf

Header: {"arch": "deepseek2", "n_layer": 27, "n_expert": 64, "n_ctx_train": 163840, "gqa": 1, "idx8": false, "types": {"Q4_K": 5688.1, "Q8_0": 2266.7, "Q5_0": 1694.0, "Q6_K": 218.2, "F32": 13.5}, "size": 10364416768, "kv_heads": 16, "key_len": 192, "kv_lora_rank": 512, "rope_dim": 64, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- GQZ_FA_SCAN_MIN (pp): -: 4137.90/3797.89/4495.84, 256: 3532.24/4119.58/4328.74, 1024: 3793.12/4271.16/4479.30 (per process; noise 8.0%, gain needed 15.9%) -> -
- GQZ_FA_STRIDE (pp): -: 4243.13/4364.16/4262.74, 128: 4411.07/4410.38/4130.03, 256: 4521.29/4280.63/4236.42 (per process; noise 2.3%, gain needed 4.6%) -> -
- GQZ_FA_PB_MAX (pp): -: 4255.51/4060.49/4490.21, -1: 4236.95/3758.21/4182.71, 2: 4025.51/3337.41/4401.22 (per process; noise 5.2%, gain needed 10.5%) -> -
- GGML_CUDA_GRAPH_OPT (tg): -: 114.14/105.39/96.71, 1: 119.84/118.02/118.28 (per process; noise 7.7%, gain needed 15.3%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 4400.10 | 4273.86 | 1.030 |
| pp at depth 4096 | 499.40 | 502.40 | 0.994 |
| tg at depth 0 | 114.08 | 109.46 | 1.042 |
| tg at depth 4096 | 22.05 | 21.26 | 1.037 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 4228.55, tg128 113.73 tokens/s

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size at context 2048 as llama.cpp logs it, else estimated from the header. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (logged by llama.cpp, else estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 540.0 (logged) | 0.0 | None | 118.20 | 13.09 | 1.000 | compiled |
| q8_0 q8_0 | 286.88 (logged) | 0.003388 | 97.263 | 101.72 | 15.09 | 1.153 | compiled |
| q8_0 q4_0 | 232.88 (logged) | 0.008778 | 95.308 | 121.16 | 14.83 | 1.133 | compiled |
| q4_0 q4_0 | 151.88 (logged) | 0.049604 | 90.714 | 125.38 | 16.12 | 1.231 | compiled |

Suggested: `-ctk q8_0 -ctv q4_0`: cache 232.88 MiB against 540.0, KLD 0.008778, rate at depth 8192 1.133 of f16's.

## Flash attention (suggestion, not applied)

`-fa 0` against `-fa 1`, 3 processes each, alternated; tokens/s, best process's median. KLD of off against on: 2 chunks of 2048 tokens, f16 cache.

| test | -fa 1 | -fa 0 | off / on |
|---|---|---|---|
| pp at depth 0 | 4296.70 | 12801.00 | 2.979 |
| pp at depth 8192 | 271.88 | 8190.91 | 30.127 |
| tg at depth 0 | 125.58 | 298.73 | 2.379 |
| tg at depth 8192 | 15.30 | 169.60 | 11.085 |

Generation at depth 8192: noise 0.6%, gain needed 2.0% -> -fa 0; KLD 0.002828, same top 97.654 %.
Suggested: `-fa 0` (check the prompt rows above; a quantized V cache needs flash attention on).

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.017819 | 0.017819 |


## Alerts

- default tg at depth 0: samples spread 18% (103.27-122.95 tokens/s)
- default tg at depth 4096: samples spread 24% (17.59-22.64 tokens/s)
- tuned pp at depth 0: samples spread 35% (3009.19-4399.08 tokens/s)
- tuned tg at depth 0: samples spread 34% (82.44-119.28 tokens/s)
- tuned pp at depth 4096: samples spread 17% (429.14-513.77 tokens/s)
- tuned tg at depth 4096: samples spread 19% (17.46-21.35 tokens/s)

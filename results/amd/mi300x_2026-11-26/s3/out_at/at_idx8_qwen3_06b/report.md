# autotune: model-bf16.gguf

Conditions: {"date": "2026-11-26T07:36:15Z", "gpu": "AMD Instinct MI300X VF, 7.1.3.31500000, 196288, gfx942", "host": "x86_64", "env_commit": "baef0591", "argv": ["/root/g/repo/autotune/autotune.py", "--bin", "/root/g/w/v1-gqz/build-hip/bin", "--ref-bin", "/root/g/w/v1-stock/build-hip/bin", "--model", "/root/g/in/model-bf16.gguf", "--coded", "/root/g/in/model-idx8.gguf", "--text", "/root/g/in/C1p.txt", "--out", "/root/g/out_at/at_idx8_qwen3_06b"], "build": {"libggml-hip.so": "07b625e0f0e1d4b5", "libggml-base.so": "bab73283c06c9308", "libllama.so": "bc041f1ce6f9bcda"}}

## plain: model-bf16.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 2, "idx8": false, "types": {"BF16": 1136.8, "F32": 0.2}, "size": 1198182176, "kv_heads": 8, "key_len": 128, "kv_lora_rank": 0, "rope_dim": 0, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 500.70/501.54/506.70, 1: 425.20/425.26/423.68, 0: 502.60/505.63/500.77 (per process; noise 1.0%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 504.13/499.06/505.00, 64: 504.43/499.17/504.08, 128: 500.06/501.82/499.15 (per process; noise 0.2%, gain needed 2.0%) -> 32
- GQZ_FA_SCAN_MIN (pp): -: 56390.60/55660.30/55677.50, 256: 52982.10/52546.30/53212.30, 1024: 55996.00/56036.40/56574.60 (per process; noise 1.3%, gain needed 2.5%) -> -
- GQZ_FA_STRIDE (pp): -: 56209.90/56819.80/55752.40, 128: 55701.60/55160.30/56241.60, 256: 56245.80/56133.50/56314.80 (per process; noise 1.1%, gain needed 2.1%) -> -
- GQZ_FA_PB_MAX (pp): -: 56670.80/56061.60/56182.10, -1: 56159.20/56197.40/56704.10, 2: 56898.10/56279.00/56572.00 (per process; noise 0.9%, gain needed 2.0%) -> -
- GGML_CUDA_GRAPH_OPT (tg): -: 496.65/499.94/503.58, 1: 428.58/426.53/430.08 (per process; noise 0.7%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 55646.10 | 56538.20 | 0.984 |
| pp at depth 4096 | 40281.70 | 39938.50 | 1.009 |
| tg at depth 0 | 504.55 | 504.22 | 1.001 |
| tg at depth 4096 | 473.30 | 472.84 | 1.001 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 55549.70, tg128 494.85 tokens/s

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size at context 2048 as llama.cpp logs it, else estimated from the header. Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (logged by llama.cpp, else estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 224.0 (logged) | 0.0 | None | 494.68 | 408.41 | 1.000 | compiled |
| q8_0 q8_0 | 119.0 (logged) | 0.0014 | 98.485 | 416.41 | 340.46 | 0.834 | compiled |
| q8_0 q4_0 | 91.0 (logged) | 0.006091 | 96.432 | 414.78 | 331.71 | 0.812 | compiled |
| q4_0 q4_0 | 63.0 (logged) | 1.209297 | 52.737 | 413.37 | 349.39 | 0.855 | compiled |

Smallest, slower at depth: `-ctk q8_0 -ctv q4_0`: cache 91.0 MiB, KLD 0.006091, rate at depth 8192 0.812 of f16's.

## Flash attention (suggestion, not applied)

`-fa 0` against `-fa 1`, 3 processes each, alternated; tokens/s, best process's median. KLD of off against on: 2 chunks of 2048 tokens, f16 cache.

| test | -fa 1 | -fa 0 | off / on |
|---|---|---|---|
| pp at depth 0 | 49104.90 | 42568.20 | 0.867 |
| pp at depth 8192 | 30620.05 | 14815.20 | 0.484 |
| tg at depth 0 | 499.60 | 487.53 | 0.976 |
| tg at depth 8192 | 407.21 | 226.15 | 0.555 |

Generation at depth 8192: noise 0.2%, gain needed 2.0% -> -fa 1; KLD 0.001108, same top 98.827 %.
Flash attention on kept.

## coded: model-idx8.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 2, "idx8": true, "types": {"I8": 768.0, "F32": 0.2}, "size": 811483200, "kv_heads": 8, "key_len": 128, "kv_lora_rank": 0, "rope_dim": 0, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 229.91/230.65/231.18, 3: 167.86/167.99/168.03, 4: 169.59/169.55/169.58, 32: 174.94/174.71/175.03 (per process; noise 0.2%, gain needed 2.0%) -> 16
- LLAMA_IDX8_T (tg): 256: 230.52/229.94/231.45, 128: 241.97/242.86/241.91, 512: 190.77/191.76/191.72 (per process; noise 0.4%, gain needed 2.0%) -> 128; again 256: 231.07/230.59/231.22, 128: 243.07/242.06/241.19 (gain needed 2.0%) -> 128
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 242.82/241.89/243.23, 4: 241.94/243.84/242.56, 8: 243.13/242.03/242.21 (per process; noise 0.2%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 39570.10/39947.60/39799.30, 128: 39769.90/40455.20/40394.30, 512: 39967.70/39854.10/40541.70 (per process; noise 0.4%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 40335.40/40112.50/39362.30, 2: 40500.20/38858.30/39895.70, 4: 40499.30/39928.50/40439.60 (per process; noise 0.6%, gain needed 2.0%) -> 1
- LLAMA_IDX8_X3 (tg): -: 242.07/243.66/243.92, 0: 136.24/136.06/135.79 (per process; noise 0.1%, gain needed 2.0%) -> -
- LLAMA_IDX8_SM_IL (tg): -: 242.61/242.10/242.88, 0: 241.88/243.55/243.76, 1: 242.19/242.28/243.03 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 39772.40/40378.60/40131.20, 256: 38200.20/38389.20/38496.90, 1024: 40055.80/39679.80/39813.50 (per process; noise 0.6%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 40046.50/40283.00/40393.50, 128: 40090.50/40437.00/39935.90, 256: 39885.50/40392.30/39937.50 (per process; noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 39923.60/39977.10/40387.80, -1: 40464.10/40084.90/40508.60, 2: 39718.50/40017.50/39249.00 (per process; noise 1.0%, gain needed 2.0%) -> -
- GGML_CUDA_GRAPH_OPT (tg): -: 243.29/241.84/243.12, 1: 231.69/231.42/231.62 (per process; noise 0.1%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 40680.20 | 40353.40 | 1.008 |
| pp at depth 4096 | 32668.30 | 32450.10 | 1.007 |
| tg at depth 0 | 230.97 | 243.22 | 0.950 |
| tg at depth 4096 | 222.97 | 234.72 | 0.950 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 788 checks (IDX8, X3_DECODE, X3_COLS lines), 0 wrong, 0 not run (no device memory)

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 5.8e-05 | 5.8e-05 |
| coded | 5.9e-05 | 5.9e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 31% (38903.60-56158.60 tokens/s)
- default pp at depth 4096: samples spread 19% (34616.10-42339.80 tokens/s)
- tuned pp at depth 0: samples spread 28% (41388.70-57357.50 tokens/s)
- tuned pp at depth 4096: samples spread 20% (34464.70-42273.30 tokens/s)

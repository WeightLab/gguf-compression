# autotune: granite-bf16.gguf

Conditions: {"date": "2026-11-08T23:52:59Z", "gpu": "NVIDIA RTX A5000, 595.91.07, 24564, 8.6", "host": "x86_64", "env_commit": "?"}

## plain: granite-bf16.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": false, "types": {"BF16": 2544.0, "F32": 3.2}, "size": 2672669056}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 417.47, 1: 393.80, 0: 417.54, default again 418.52 (noise 0.3%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 416.13, 64: 413.99, 128: 417.10, default again 414.61 (noise 0.4%, gain needed 2.0%) -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 416.62, 1: 343.73, default again 415.94 (noise 0.2%, gain needed 2.0%) -> 0
- GQZ_FA_SCAN_MIN (pp): -: 12313.00, 256: 12191.10, 1024: 12310.40, default again 12089.90 (noise 1.8%, gain needed 3.6%) -> -
- GQZ_FA_STRIDE (pp): -: 12327.60, 128: 12127.80, 256: 12275.40, default again 12342.00 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 12356.30, -1: 12313.70, 2: 12139.20, default again 12090.70 (noise 2.1%, gain needed 4.3%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 12265.20 | 12333.70 | 0.994 |
| pp at depth 4096 | 11373.95 | 11182.25 | 1.017 |
| tg at depth 0 | 410.87 | 410.77 | 1.000 |
| tg at depth 4096 | 358.77 | 359.73 | 0.997 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 12142.80, tg128 406.66 tokens/s

## coded: granite-idx8.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": true, "types": {"I8": 1713.1, "F32": 3.2}, "size": 1801451552}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 212.47, 128: 187.42, 512: 200.63, default again 212.93 (noise 0.2%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 212.04, 4: 212.11, 8: 210.79, default again 212.67 (noise 0.3%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 6227.81, 128: 6104.85, 512: 0.00, default again 6355.43 (noise 2.0%, gain needed 4.1%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 6367.30, 2: 5046.99, 4: 3421.19, default again 6669.55 (noise 4.7%, gain needed 9.5%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 213.43, 0: 213.12, 1: 223.17, default again 212.50 (noise 0.4%, gain needed 2.0%) -> 1
- GQZ_FA_SCAN_MIN (pp): -: 6509.33, 256: 6168.21, 1024: 6078.01, default again 6129.52 (noise 5.8%, gain needed 11.7%) -> -
- GQZ_FA_STRIDE (pp): -: 6326.71, 128: 6379.97, 256: 6385.21, default again 6139.05 (noise 3.0%, gain needed 5.9%) -> -
- GQZ_FA_PB_MAX (pp): -: 6474.25, -1: 6166.67, 2: 6289.42, default again 6550.99 (noise 1.2%, gain needed 2.4%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 6435.85 | 6529.84 | 0.986 |
| pp at depth 4096 | 6450.51 | 6315.60 | 1.021 |
| tg at depth 0 | 212.98 | 224.47 | 0.949 |
| tg at depth 4096 | 197.80 | 207.57 | 0.953 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 169 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.000355 | 0.000355 |
| coded | 0.000382 | 0.000382 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 17% (10323.70-12365.30 tokens/s)
- default pp at depth 4096: samples spread 14% (10015.90-11586.80 tokens/s)
- tuned pp at depth 0: samples spread 16% (10361.40-12361.50 tokens/s)
- run 39 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/039_knob_LLAMA_IDX8_DECODE_T_512.err
- coded: the chosen switches lose over 2% on some test when confirmed; keep the defaults

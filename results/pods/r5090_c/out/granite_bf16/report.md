# autotune: granite-bf16.gguf

Conditions: {"date": "2026-11-08T23:12:01Z", "gpu": "NVIDIA GeForce RTX 5090, 595.99.02, 32607, 12.0", "host": "x86_64", "env_commit": "?"}

## plain: granite-bf16.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": false, "types": {"BF16": 2544.0, "F32": 3.2}, "size": 2672669056}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 878.27, 1: 782.83, 0: 880.01, default again 880.11 (noise 0.2%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 879.39, 64: 879.51, 128: 878.87, default again 878.98 (noise 0.0%, gain needed 2.0%) -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 879.67, 1: 805.19, default again 879.58 (noise 0.0%, gain needed 2.0%) -> 0
- GQZ_FA_SCAN_MIN (pp): -: 36172.20, 256: 34748.30, 1024: 36073.00, default again 35944.40 (noise 0.6%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 36185.80, 128: 36007.00, 256: 36020.10, default again 36014.90 (noise 0.5%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 36140.20, -1: 35951.50, 2: 36158.40, default again 36052.10 (noise 0.2%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 36023.65 | 36041.80 | 0.999 |
| pp at depth 4096 | 31625.50 | 31267.60 | 1.011 |
| tg at depth 0 | 878.31 | 878.68 | 1.000 |
| tg at depth 4096 | 781.80 | 781.54 | 1.000 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 35845.40, tg128 864.51 tokens/s

## coded: granite-idx8.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": true, "types": {"I8": 1713.1, "F32": 3.2}, "size": 1801451552}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 353.88, 128: 339.13, 512: 341.00, default again 353.86 (noise 0.0%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 353.65, 4: 353.69, 8: 353.58, default again 353.78 (noise 0.0%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 10104.60, 128: 9816.38, 512: 0.00, default again 10125.00 (noise 0.2%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 10126.10, 2: 7037.29, 4: 4384.33, default again 10136.10 (noise 0.1%, gain needed 2.0%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 353.92, 0: 353.96, 1: 370.83, default again 353.21 (noise 0.2%, gain needed 2.0%) -> 1
- GQZ_FA_SCAN_MIN (pp): -: 9990.69, 256: 9888.71, 1024: 10047.90, default again 10013.50 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 9978.40, 128: 9919.01, 256: 10017.10, default again 9957.37 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 9970.94, -1: 9910.68, 2: 9870.81, default again 9911.45 (noise 0.6%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 10176.15 | 9986.60 | 1.019 |
| pp at depth 4096 | 9894.05 | 9812.49 | 1.008 |
| tg at depth 0 | 352.63 | 369.29 | 0.955 |
| tg at depth 4096 | 334.30 | 349.44 | 0.957 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 169 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.000418 | 0.000418 |
| coded | 0.00023 | 0.00023 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 30% (25437.30-36099.10 tokens/s)
- default pp at depth 4096: samples spread 19% (27135.60-33024.70 tokens/s)
- tuned pp at depth 0: samples spread 30% (25413.60-36302.00 tokens/s)
- tuned pp at depth 4096: samples spread 19% (27054.80-32925.10 tokens/s)
- run 39 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/039_knob_LLAMA_IDX8_DECODE_T_512.err

# autotune: q15-bf16.gguf

Conditions: {"date": "2026-11-08T23:43:33Z", "gpu": "NVIDIA RTX A5000, 595.91.07, 24564, 8.6", "host": "x86_64", "env_commit": "?"}

## plain: q15-bf16.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"BF16": 2944.1, "F32": 0.6}, "size": 3093668992}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 177.45, 1: 132.63, 0: 179.33, default again 177.81 (noise 0.2%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 178.71, 64: 178.56, 128: 178.86, default again 178.19 (noise 0.3%, gain needed 2.0%) -> 32
- GQZ_FA_G6 (tg_deep): -: 171.65, 0: 171.87, 1: 170.68, default again 171.56 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 17243.80, 256: 16994.70, 1024: 17323.40, default again 17498.60 (noise 1.5%, gain needed 3.0%) -> -
- GQZ_FA_STRIDE (pp): -: 17189.40, 128: 17204.80, 256: 17220.60, default again 17384.60 (noise 1.1%, gain needed 2.3%) -> -
- GQZ_FA_PB_MAX (pp): -: 17521.50, -1: 17170.80, 2: 17422.20, default again 16848.50 (noise 3.8%, gain needed 7.7%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 16985.95 | 17122.80 | 0.992 |
| pp at depth 4096 | 14429.40 | 14259.65 | 1.012 |
| tg at depth 0 | 178.48 | 178.57 | 0.999 |
| tg at depth 4096 | 171.29 | 171.27 | 1.000 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 16890.40, tg128 177.33 tokens/s

## coded: q15-idx8.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": true, "types": {"I8": 1982.5, "F32": 0.6}, "size": 2085294688}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 88.69, 3: 84.17, 4: 72.73, 32: 76.85, default again 88.67 (noise 0.0%, gain needed 2.0%) -> 16
- LLAMA_IDX8_T (tg): 256: 88.91, 128: 55.62, 512: 86.91, default again 88.63 (noise 0.3%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 88.71, 4: 88.80, 8: 88.96, default again 89.15 (noise 0.5%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 11768.20, 128: 11327.40, 512: 0.00, default again 11768.10 (noise 0.0%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 11789.60, 2: 11563.70, 4: 10987.50, default again 11761.60 (noise 0.2%, gain needed 2.0%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 89.35, 0: 89.37, 1: 97.07, default again 89.43 (noise 0.1%, gain needed 2.0%) -> 1
- GQZ_FA_G6 (tg_deep): -: 95.26, 0: 95.15, 1: 95.32, default again 95.24 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 11701.70, 256: 11655.80, 1024: 11693.00, default again 11699.10 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 11690.70, 128: 11749.60, 256: 11722.70, default again 11777.30 (noise 0.7%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 11771.10, -1: 11715.90, 2: 11792.10, default again 11682.20 (noise 0.8%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 11784.60 | 11643.50 | 1.012 |
| pp at depth 4096 | 10327.95 | 10249.35 | 1.008 |
| tg at depth 0 | 88.93 | 96.68 | 0.920 |
| tg at depth 4096 | 87.23 | 94.44 | 0.924 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 5.3e-05 | 5.3e-05 |
| coded | 5.2e-05 | 5.2e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 20% (14652.00-18087.00 tokens/s)
- default pp at depth 4096: samples spread 11% (13053.70-14712.00 tokens/s)
- tuned pp at depth 0: samples spread 16% (15076.10-17795.20 tokens/s)
- tuned pp at depth 4096: samples spread 11% (13028.60-14655.20 tokens/s)
- run 45 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/045_knob_LLAMA_IDX8_DECODE_T_512.err

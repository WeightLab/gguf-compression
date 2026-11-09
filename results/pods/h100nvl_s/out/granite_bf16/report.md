# autotune: granite-bf16.gguf

Conditions: {"date": "2026-11-09T00:29:23Z", "gpu": "NVIDIA H100 NVL, 595.91.07, 95830, 9.0", "host": "x86_64", "env_commit": "?"}

## plain: granite-bf16.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": false, "types": {"BF16": 2544.0, "F32": 3.2}, "size": 2672669056}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 666.57, 1: 575.81, 0: 658.91, default again 665.95 (noise 0.1%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 666.79, 64: 667.08, 128: 650.90, default again 665.44 (noise 0.2%, gain needed 2.0%) -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 666.25, 1: 498.49, default again 663.17 (noise 0.5%, gain needed 2.0%) -> 0
- GQZ_FA_SCAN_MIN (pp): -: 32233.20, 256: 30875.60, 1024: 33219.40, default again 32112.90 (noise 0.4%, gain needed 2.0%) -> 1024
- GQZ_FA_STRIDE (pp): -: 32196.60, 128: 32316.70, 256: 32255.70, default again 32360.50 (noise 0.5%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 33438.30, -1: 33559.40, 2: 32353.10, default again 33562.90 (noise 0.4%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 32553.15 | 32478.10 | 1.002 |
| pp at depth 4096 | 26388.15 | 26113.00 | 1.011 |
| tg at depth 0 | 660.25 | 656.38 | 1.006 |
| tg at depth 4096 | 578.17 | 577.47 | 1.001 |

Reference llama.cpp: pp512 32139.60, tg128 637.83 tokens/s

## coded: granite-idx8.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": true, "types": {"I8": 1713.1, "F32": 3.2}, "size": 1801451552}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 257.75, 128: 224.41, 512: 249.18, default again 258.49 (noise 0.3%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 258.51, 4: 256.08, 8: 257.56, default again 257.06 (noise 0.6%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 2799.65, 128: 2814.30, 512: 0.00, default again 2792.94 (noise 0.2%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 2847.01, 2: 2554.47, 4: 2106.23, default again 2735.20 (noise 3.9%, gain needed 7.9%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 257.85, 0: 256.75, 1: 258.03, default again 257.36 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 2812.01, 256: 2747.94, 1024: 1849.49, default again 2588.22 (noise 8.0%, gain needed 15.9%) -> -
- GQZ_FA_STRIDE (pp): -: 2628.35, 128: 2602.99, 256: 2805.59, default again 1908.97 (noise 27.4%, gain needed 54.7%) -> -
- GQZ_FA_PB_MAX (pp): -: 2620.27, -1: 2292.02, 2: 2571.31, default again 2553.01 (noise 2.6%, gain needed 5.1%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 2228.68 | 2525.76 | 0.882 |
| pp at depth 4096 | 6823.09 | 6830.67 | 0.999 |
| tg at depth 0 | 258.13 | 257.88 | 1.001 |
| tg at depth 4096 | 246.80 | 246.49 | 1.001 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 169 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.000393 | 0.000393 |
| coded | 0.000271 | 0.000271 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 40% (20951.60-33861.50 tokens/s)
- default pp at depth 4096: samples spread 29% (22829.30-30572.60 tokens/s)
- tuned pp at depth 0: samples spread 40% (20792.80-33767.40 tokens/s)
- tuned pp at depth 4096: samples spread 37% (20325.20-30008.60 tokens/s)
- plain: the chosen switches gained under 2% when confirmed; keep the defaults
- run 39 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/039_knob_LLAMA_IDX8_DECODE_T_512.err
- default pp at depth 0: samples spread 112% (1100.00-3602.47 tokens/s)
- tuned pp at depth 0: samples spread 97% (1143.35-3586.57 tokens/s)

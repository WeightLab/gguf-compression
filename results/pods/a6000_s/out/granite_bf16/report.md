# autotune: granite-bf16.gguf

Conditions: {"date": "2026-11-08T21:20:15Z", "gpu": "NVIDIA RTX A6000, 595.91.07, 49140, 8.6", "host": "x86_64", "env_commit": "?"}

## plain: granite-bf16.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": false, "types": {"BF16": 2544.0, "F32": 3.2}, "size": 2672669056}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): 1: 404.62, 0: 421.50 -> 0
- LLAMA_BF16_T (tg): 32: 432.02, 64: 436.46, 128: 419.68 -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 427.65, 1: 377.85 -> 0
- GQZ_FA_SCAN_MIN (pp): -: 13871.20, 256: 13627.20, 1024: 13798.50 -> -
- GQZ_FA_STRIDE (pp): -: 13879.00, 128: 13847.40, 256: 13339.30 -> -
- GQZ_FA_PB_MAX (pp): -: 13926.50, -1: 13344.60, 2: 13952.30 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 13296.20 | 13370.50 | 0.994 |
| pp at depth 4096 | 12637.15 | 12670.70 | 0.997 |
| tg at depth 0 | 398.96 | 424.16 | 0.941 |
| tg at depth 4096 | 353.32 | 370.18 | 0.954 |

Reference llama.cpp: pp512 13834.40, tg128 417.68 tokens/s

## coded: granite-idx8.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": true, "types": {"I8": 1713.1, "F32": 3.2}, "size": 1801451552}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 216.51, 128: 192.72, 512: 201.46 -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 215.66, 4: 219.46, 8: 215.98 -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 6864.63, 128: 6682.08, 512: 0.00 -> 256
- LLAMA_IDX8_TILES (pp): 1: 6598.08, 2: 5200.97, 4: 3495.59 -> 1
- GQZ_FA_SCAN_MIN (pp): -: 6980.50, 256: 6761.90, 1024: 7031.57 -> -
- GQZ_FA_STRIDE (pp): -: 6959.35, 128: 6942.77, 256: 6914.04 -> -
- GQZ_FA_PB_MAX (pp): -: 6943.85, -1: 6764.94, 2: 7067.17 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 6758.95 | 6841.91 | 0.988 |
| pp at depth 4096 | 6758.14 | 6795.86 | 0.994 |
| tg at depth 0 | 216.39 | 216.91 | 0.998 |
| tg at depth 4096 | 198.67 | 200.68 | 0.990 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 169 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.00026 | 0.000231 |
| coded | 0.000386 | 0.000386 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 18% (11529.00-13952.10 tokens/s)
- tuned pp at depth 0: samples spread 14% (12020.70-13934.90 tokens/s)
- run 30 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/030_knob_LLAMA_IDX8_DECODE_T_512.err

# autotune: granite-bf16.gguf

Conditions: {"date": "2026-11-08T21:28:58Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "7b80e3e"}

## plain: granite-bf16.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": false, "types": {"BF16": 2544.0, "F32": 3.2}, "size": 2672669056}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): 1: 46.19, 0: 43.97 -> 1
- LLAMA_BF16_T (tg): 32: 46.35, 64: 46.16, 128: 45.52 -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 46.32, 1: 67.72 -> 1
- GQZ_FA_SCAN_MIN (pp): -: 955.49, 256: 960.36, 1024: 951.07 -> -
- GQZ_FA_STRIDE (pp): -: 971.20, 128: 970.13, 256: 941.29 -> -
- GQZ_FA_PB_MAX (pp): -: 973.12, -1: 962.84, 2: 961.73 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 965.82 | 965.77 | 1.000 |
| pp at depth 4096 | 683.09 | 683.87 | 0.999 |
| tg at depth 0 | 46.05 | 67.43 | 0.683 |
| tg at depth 4096 | 42.29 | 59.45 | 0.711 |

## coded: granite-idx8.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": true, "types": {"I8": 1713.1, "F32": 3.2}, "size": 1801451552}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 60.84, 128: 51.38, 512: 0.00 -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 60.84, 4: 58.29, 8: 60.99 -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 812.73, 128: 775.99, 512: 0.00 -> 256
- LLAMA_IDX8_TILES (pp): 1: 805.48, 2: 789.62, 4: 787.63 -> 1
- GQZ_FA_SCAN_MIN (pp): -: 811.50, 256: 809.46, 1024: 797.93 -> -
- GQZ_FA_STRIDE (pp): -: 812.57, 128: 807.57, 256: 807.33 -> -
- GQZ_FA_PB_MAX (pp): -: 810.39, -1: 807.20, 2: 805.57 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 810.56 | 811.41 | 0.999 |
| pp at depth 4096 | 600.22 | 600.85 | 0.999 |
| tg at depth 0 | 60.65 | 60.79 | 0.998 |
| tg at depth 4096 | 54.31 | 54.31 | 1.000 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 169 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.000281 | 0.000283 |
| coded | 0.000438 | 0.000438 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default tg at depth 0: samples spread 53% (22.52-47.04 tokens/s)
- default tg at depth 4096: samples spread 50% (21.56-42.90 tokens/s)
- tuned tg at depth 0: samples spread 61% (26.49-67.55 tokens/s)
- run 23 (knob_LLAMA_IDX8_T_512) exited -6: logs/023_knob_LLAMA_IDX8_T_512.err
- run 29 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/029_knob_LLAMA_IDX8_DECODE_T_512.err
- default tg at depth 4096: samples spread 56% (24.19-54.37 tokens/s)
- tuned tg at depth 4096: samples spread 56% (24.20-54.41 tokens/s)

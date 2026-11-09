# autotune: granite-bf16.gguf

Conditions: {"date": "2026-11-08T22:43:00Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "f8c8f1c"}

## plain: granite-bf16.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": false, "types": {"BF16": 2544.0, "F32": 3.2}, "size": 2672669056}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 46.11, 1: 45.66, 0: 44.07, default again 46.72 (noise 1.3%, gain needed 2.6%) -> -
- LLAMA_BF16_T (tg): 32: 46.98, 64: 46.86, 128: 46.85, default again 46.77 (noise 0.5%, gain needed 2.0%) -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 46.98, 1: 68.47, default again 46.71 (noise 0.6%, gain needed 2.0%) -> 1
- GQZ_FA_SCAN_MIN (pp): -: 988.47, 256: 981.96, 1024: 963.65, default again 980.38 (noise 0.8%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 980.86, 128: 982.12, 256: 979.43, default again 983.12 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 980.53, -1: 979.30, 2: 980.04, default again 986.54 (noise 0.6%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 983.51 | 980.68 | 1.003 |
| pp at depth 4096 | 694.38 | 693.44 | 1.001 |
| tg at depth 0 | 46.74 | 68.67 | 0.681 |
| tg at depth 4096 | 42.50 | 60.64 | 0.701 |

## coded: granite-idx8.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": true, "types": {"I8": 1713.1, "F32": 3.2}, "size": 1801451552}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 63.90, 128: 53.09, 512: 0.00, default again 64.04 (noise 0.2%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 64.12, 4: 60.76, 8: 64.10, default again 63.58 (noise 0.8%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 820.37, 128: 779.83, 512: 0.00, default again 820.11 (noise 0.0%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 821.61, 2: 797.04, 4: 797.38, default again 820.06 (noise 0.2%, gain needed 2.0%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 63.99, 0: 61.53, 1: 64.15, default again 63.97 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 821.29, 256: 820.03, 1024: 807.04, default again 822.41 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 821.02, 128: 819.62, 256: 814.75, default again 821.51 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 815.44, -1: 813.42, 2: 814.44, default again 817.21 (noise 0.2%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 817.23 | 813.94 | 1.004 |
| pp at depth 4096 | 607.81 | 606.97 | 1.001 |
| tg at depth 0 | 63.88 | 63.80 | 1.001 |
| tg at depth 4096 | 56.82 | 56.99 | 0.997 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 169 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.000281 | 0.000283 |
| coded | 0.000438 | 0.000438 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 88% (124.60-990.47 tokens/s)
- default tg at depth 4096: samples spread 55% (19.37-42.57 tokens/s)
- tuned tg at depth 0: samples spread 66% (23.49-68.89 tokens/s)
- run 30 (knob_LLAMA_IDX8_T_512) exited -6: logs/030_knob_LLAMA_IDX8_T_512.err
- run 38 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/038_knob_LLAMA_IDX8_DECODE_T_512.err
- default tg at depth 4096: samples spread 62% (21.95-56.99 tokens/s)
- tuned pp at depth 4096: samples spread 81% (115.64-608.27 tokens/s)

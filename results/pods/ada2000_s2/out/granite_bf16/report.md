# autotune: granite-bf16.gguf

Conditions: {"date": "2026-11-08T22:44:26Z", "gpu": "NVIDIA RTX 2000 Ada Generation, 595.91.07, 16380, 8.9", "host": "x86_64", "env_commit": "?"}

## plain: granite-bf16.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": false, "types": {"BF16": 2544.0, "F32": 3.2}, "size": 2672669056}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 199.98, 1: 198.79, 0: 199.99, default again 199.99 (noise 0.0%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 200.00, 64: 200.29, 128: 200.17, default again 199.93 (noise 0.0%, gain needed 2.0%) -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 200.14, 1: 190.50, default again 200.08 (noise 0.0%, gain needed 2.0%) -> 0
- GQZ_FA_SCAN_MIN (pp): -: 7042.11, 256: 7009.38, 1024: 7033.49, default again 7047.46 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 7054.28, 128: 7037.32, 256: 7052.27, default again 7029.49 (noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 7032.35, -1: 7038.91, 2: 7037.71, default again 7032.73 (noise 0.0%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 7018.86 | 7023.31 | 0.999 |
| pp at depth 4096 | 6446.23 | 6416.07 | 1.005 |
| tg at depth 0 | 200.00 | 199.96 | 1.000 |
| tg at depth 4096 | 166.73 | 166.75 | 1.000 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 6999.88, tg128 199.22 tokens/s

## coded: granite-idx8.gguf

Header: {"arch": "granitemoe", "n_layer": 24, "n_expert": 32, "n_ctx_train": 131072, "gqa": 2, "idx8": true, "types": {"I8": 1713.1, "F32": 3.2}, "size": 1801451552}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 150.12, 128: 123.64, 512: 152.09, default again 149.77 (noise 0.2%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 150.43, 4: 150.54, 8: 150.46, default again 150.56 (noise 0.1%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 5968.51, 128: 5943.11, 512: 0.00, default again 5969.56 (noise 0.0%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 5956.66, 2: 4921.36, 4: 3539.34, default again 5592.58 (noise 6.1%, gain needed 12.2%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 151.17, 0: 150.86, 1: 164.06, default again 150.94 (noise 0.1%, gain needed 2.0%) -> 1
- GQZ_FA_SCAN_MIN (pp): -: 5870.88, 256: 5603.02, 1024: 5651.34, default again 5613.96 (noise 4.4%, gain needed 8.8%) -> -
- GQZ_FA_STRIDE (pp): -: 5867.62, 128: 5632.06, 256: 5870.20, default again 5654.93 (noise 3.6%, gain needed 7.2%) -> -
- GQZ_FA_PB_MAX (pp): -: 5871.35, -1: 5697.05, 2: 5700.93, default again 5686.93 (noise 3.1%, gain needed 6.3%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 5855.02 | 5798.91 | 1.010 |
| pp at depth 4096 | 5551.15 | 5441.52 | 1.020 |
| tg at depth 0 | 151.09 | 163.51 | 0.924 |
| tg at depth 4096 | 130.87 | 140.24 | 0.933 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 169 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.000446 | 0.000446 |
| coded | 0.00023 | 0.00023 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- tuned pp at depth 0: samples spread 11% (6348.87-7114.74 tokens/s)
- run 39 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/039_knob_LLAMA_IDX8_DECODE_T_512.err
- coded: the chosen switches lose over 2% on some test when confirmed; keep the defaults

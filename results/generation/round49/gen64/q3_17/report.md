# autotune: q3_17-bf16.gguf

Conditions: {"date": "2026-11-08T22:54:37Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "f8c8f1c"}

## plain: q3_17-bf16.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": false, "types": {"BF16": 3875.0, "F32": 0.5}, "size": 4069678976}

- placement tried (layers, pinned): 21/0: 19.70, 21/1: 12.92, 22/0: 20.47, 22/1: 19.84, 23/0: 21.33, 23/1: 21.20, 24/0: 22.33, 24/1: 22.42, 25/0: 23.59, 25/1: 23.38, 26/0: 24.46, 26/1: 24.68
- placement: -ngl 26 {}

- LLAMA_BF16_MMV (tg): -: 24.59, 1: 18.20, 0: 22.40, default again 24.62 (noise 0.1%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 24.61, 64: 23.37, 128: 24.58, default again 22.76 (noise 7.5%, gain needed 15.0%) -> 32
- GQZ_FA_SCAN_MIN (pp): -: 586.15, 256: 587.49, 1024: 565.83, default again 585.29 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 586.10, 128: 584.60, 256: 578.70, default again 583.57 (noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 586.96, -1: 580.86, 2: 580.19, default again 583.94 (noise 0.5%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 584.96 | 583.04 | 1.003 |
| pp at depth 4096 | 382.58 | 381.95 | 1.002 |
| tg at depth 0 | 24.44 | 24.61 | 0.993 |
| tg at depth 4096 | 16.60 | 17.31 | 0.959 |

The defaults were kept: no switch gained enough.

## coded: q3_17-idx8.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": true, "types": {"I8": 2612.8, "F32": 0.5}, "size": 2746146112}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 19.84, 3: 14.63, 4: 10.71, 32: 9.98, default again 19.82 (noise 0.1%, gain needed 2.0%) -> 16
- LLAMA_IDX8_T (tg): 256: 19.84, 128: 16.19, 512: 0.00, default again 19.79 (noise 0.2%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 19.83, 4: 16.22, 8: 19.83, default again 19.81 (noise 0.1%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 545.59, 128: 531.15, 512: 0.00, default again 545.12 (noise 0.1%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 549.34, 2: 550.83, 4: 554.18, default again 549.02 (noise 0.1%, gain needed 2.0%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 19.82, 0: 18.54, 1: 19.83, default again 19.81 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 548.91, 256: 549.65, 1024: 532.72, default again 548.00 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 547.54, 128: 546.94, 256: 542.53, default again 550.40 (noise 0.5%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 549.59, -1: 546.92, 2: 547.44, default again 550.69 (noise 0.2%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 547.26 | 546.59 | 1.001 |
| pp at depth 4096 | 367.15 | 366.80 | 1.001 |
| tg at depth 0 | 19.77 | 19.75 | 1.001 |
| tg at depth 4096 | 18.25 | 18.18 | 1.004 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 4.2e-05 | 4.2e-05 |
| coded | 6e-05 | 6e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default tg at depth 0: samples spread 41% (14.59-24.72 tokens/s)
- default tg at depth 4096: samples spread 35% (11.58-17.38 tokens/s)
- tuned tg at depth 0: samples spread 41% (14.61-24.68 tokens/s)
- tuned tg at depth 4096: samples spread 33% (11.70-17.43 tokens/s)
- run 44 (knob_LLAMA_IDX8_T_512) exited -6: logs/044_knob_LLAMA_IDX8_T_512.err
- run 52 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/052_knob_LLAMA_IDX8_DECODE_T_512.err

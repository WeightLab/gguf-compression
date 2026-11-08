# autotune: model-bf16.gguf

Conditions: {"date": "2026-11-08T21:38:35Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "7b80e3e"}

## plain: model-bf16.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 2, "idx8": false, "types": {"BF16": 1136.8, "F32": 0.2}, "size": 1198182176}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): 1: 54.17, 0: 47.68 -> 1
- LLAMA_BF16_T (tg): 32: 54.36, 64: 54.26, 128: 54.74 -> 32
- GQZ_FA_SCAN_MIN (pp): -: 1611.82, 256: 1476.55, 1024: 1471.46 -> -
- GQZ_FA_STRIDE (pp): -: 1610.10, 128: 1599.60, 256: 1567.77 -> -
- GQZ_FA_PB_MAX (pp): -: 1612.51, -1: 1578.67, 2: 1583.32 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1543.49 | 1609.32 | 0.959 |
| pp at depth 4096 | 663.55 | 663.16 | 1.001 |
| tg at depth 0 | 54.26 | 54.35 | 0.998 |
| tg at depth 4096 | 43.89 | 43.76 | 1.003 |

The defaults were kept: no switch gained enough.

## coded: model-idx8.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 2, "idx8": true, "types": {"I8": 768.0, "F32": 0.2}, "size": 811483200}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 45.56, 3: 37.97, 4: 28.55, 32: 27.65 -> 16
- LLAMA_IDX8_T (tg): 256: 47.25, 128: 39.52, 512: 0.00 -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 46.60, 4: 40.27, 8: 47.23 -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 1460.72, 128: 1412.26, 512: 0.00 -> 256
- LLAMA_IDX8_TILES (pp): 1: 1444.80, 2: 1441.91, 4: 1409.05 -> 1
- GQZ_FA_SCAN_MIN (pp): -: 1436.33, 256: 1454.14, 1024: 1342.84 -> -
- GQZ_FA_STRIDE (pp): -: 1459.35, 128: 1439.14, 256: 1407.35 -> -
- GQZ_FA_PB_MAX (pp): -: 1436.39, -1: 1405.60, 2: 1397.63 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1444.26 | 1434.06 | 1.007 |
| pp at depth 4096 | 631.35 | 630.76 | 1.001 |
| tg at depth 0 | 47.19 | 47.11 | 1.002 |
| tg at depth 4096 | 38.41 | 39.12 | 0.982 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 5.4e-05 | 5.4e-05 |
| coded | 5.4e-05 | 5.4e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default tg at depth 0: samples spread 54% (25.36-54.47 tokens/s)
- default tg at depth 4096: samples spread 45% (24.36-43.97 tokens/s)
- tuned pp at depth 4096: samples spread 79% (138.18-664.27 tokens/s)
- run 25 (knob_LLAMA_IDX8_T_512) exited -6: logs/025_knob_LLAMA_IDX8_T_512.err
- run 31 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/031_knob_LLAMA_IDX8_DECODE_T_512.err
- default tg at depth 4096: samples spread 48% (20.64-39.24 tokens/s)
- tuned tg at depth 4096: samples spread 48% (20.62-39.23 tokens/s)

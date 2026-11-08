# autotune: q3_17-bf16.gguf

Conditions: {"date": "2026-11-08T20:14:03Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "195f01b"}

## plain: q3_17-bf16.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": false, "types": {"BF16": 3875.0, "F32": 0.5}, "size": 4069678976}

- placement tried (layers, pinned): 21/0: 15.05, 21/1: 15.67, 22/0: 11.32, 22/1: 16.05, 23/0: 16.04, 23/1: 16.54, 24/0: 16.72, 24/1: 16.86, 25/0: 17.50, 25/1: 17.34, 26/0: 18.01, 26/1: 17.98
- placement: -ngl 26 {'GGML_CUDA_NO_PINNED': '1'}

- LLAMA_BF16_MMV (tg): 1: 17.97, 0: 23.58 -> 0
- LLAMA_BF16_T (tg): 32: 24.12, 64: 23.98, 128: 21.69 -> 32
- GQZ_FA_SCAN_MIN (pp): -: 572.58, 256: 574.88, 1024: 555.24 -> -
- GQZ_FA_STRIDE (pp): -: 575.04, 128: 564.76, 256: 558.82 -> -
- GQZ_FA_PB_MAX (pp): -: 564.31, -1: 570.24, 2: 571.52 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 571.95 | 537.86 | 1.063 |
| pp at depth 4096 | 376.20 | 376.33 | 1.000 |
| tg at depth 0 | 17.70 | 23.57 | 0.751 |
| tg at depth 4096 | 13.25 | 16.88 | 0.785 |

## coded: q3_17-idx8.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": true, "types": {"I8": 2612.8, "F32": 0.5}, "size": 2746146112}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 18.22, 3: 14.37, 4: 10.46, 32: 9.81 -> 16
- LLAMA_IDX8_T (tg): 256: 18.20, 128: 15.35, 512: 0.00 -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 18.22, 4: 15.45, 8: 18.20 -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 536.86, 128: 519.72, 512: 0.00 -> 256
- LLAMA_IDX8_TILES (pp): 1: 539.27, 2: 542.35, 4: 544.67 -> 1
- GQZ_FA_SCAN_MIN (pp): -: 539.21, 256: 539.77, 1024: 523.96 -> -
- GQZ_FA_STRIDE (pp): -: 539.37, 128: 537.94, 256: 534.87 -> -
- GQZ_FA_PB_MAX (pp): -: 539.34, -1: 538.07, 2: 536.86 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 538.71 | 537.21 | 1.003 |
| pp at depth 4096 | 359.55 | 360.47 | 0.997 |
| tg at depth 0 | 18.09 | 18.15 | 0.997 |
| tg at depth 4096 | 16.92 | 16.87 | 1.003 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 4.1e-05 | 4.2e-05 |
| coded | 6e-05 | 6e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default tg at depth 0: samples spread 29% (12.80-17.89 tokens/s)
- default tg at depth 4096: samples spread 25% (10.42-13.71 tokens/s)
- tuned pp at depth 0: samples spread 81% (137.97-575.46 tokens/s)
- tuned tg at depth 4096: samples spread 29% (12.33-17.17 tokens/s)
- run 37 (knob_LLAMA_IDX8_T_512) exited -6: logs/037_knob_LLAMA_IDX8_T_512.err
- run 43 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/043_knob_LLAMA_IDX8_DECODE_T_512.err
- default tg at depth 0: samples spread 30% (12.84-18.21 tokens/s)
- default pp at depth 4096: samples spread 68% (117.57-361.68 tokens/s)
- default tg at depth 4096: samples spread 28% (12.26-16.98 tokens/s)
- tuned pp at depth 0: samples spread 76% (131.67-538.72 tokens/s)
- tuned tg at depth 4096: samples spread 28% (12.17-16.88 tokens/s)

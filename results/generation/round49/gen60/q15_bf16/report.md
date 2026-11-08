# autotune: q15-bf16.gguf

Conditions: {"date": "2026-11-08T19:49:52Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "195f01b"}

## plain: q15-bf16.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"BF16": 2944.1, "F32": 0.6}, "size": 3093668992}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): 1: 25.47, 0: 23.69 -> 1
- LLAMA_BF16_T (tg): 32: 25.39, 64: 25.35, 128: 25.33 -> 32
- GQZ_FA_G6 (tg_deep): -: 24.32, 0: 23.81, 1: 24.33 -> -
- GQZ_FA_SCAN_MIN (pp): -: 664.59, 256: 664.27, 1024: 648.04 -> -
- GQZ_FA_STRIDE (pp): -: 665.17, 128: 663.74, 256: 656.84 -> -
- GQZ_FA_PB_MAX (pp): -: 665.90, -1: 658.39, 2: 657.63 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 659.41 | 647.70 | 1.018 |
| pp at depth 4096 | 473.51 | 462.61 | 1.024 |
| tg at depth 0 | 24.62 | 25.27 | 0.974 |
| tg at depth 4096 | 23.71 | 24.21 | 0.979 |

The defaults were kept: no switch gained enough.

## coded: q15-idx8.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": true, "types": {"I8": 1982.5, "F32": 0.6}, "size": 2085294720}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 18.51, 3: 12.25, 4: 9.95, 32: 9.86 -> 16
- LLAMA_IDX8_T (tg): 256: 17.95, 128: 9.95, 512: 0.00 -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 18.49, 4: 14.63, 8: 18.49 -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 584.61, 128: 560.47, 512: 0.00 -> 256
- LLAMA_IDX8_TILES (pp): 1: 575.24, 2: 586.99, 4: 591.09 -> 2
- GQZ_FA_G6 (tg_deep): -: 17.86, 0: 17.53, 1: 17.84 -> -
- GQZ_FA_SCAN_MIN (pp): -: 584.51, 256: 585.65, 1024: 540.22 -> -
- GQZ_FA_STRIDE (pp): -: 585.90, 128: 585.87, 256: 582.96 -> -
- GQZ_FA_PB_MAX (pp): -: 587.25, -1: 583.79, 2: 584.34 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 583.24 | 586.36 | 0.995 |
| pp at depth 4096 | 430.38 | 432.45 | 0.995 |
| tg at depth 0 | 18.37 | 18.36 | 1.000 |
| tg at depth 4096 | 17.79 | 17.84 | 0.997 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 5.9e-05 | 5.9e-05 |
| coded | 5.9e-05 | 5.9e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default tg at depth 0: samples spread 38% (16.00-25.32 tokens/s)
- default tg at depth 4096: samples spread 37% (15.66-24.33 tokens/s)
- run 28 (knob_LLAMA_IDX8_T_512) exited -6: logs/028_knob_LLAMA_IDX8_T_512.err
- run 34 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/034_knob_LLAMA_IDX8_DECODE_T_512.err
- default tg at depth 0: samples spread 30% (12.93-18.40 tokens/s)
- default tg at depth 4096: samples spread 29% (12.63-17.85 tokens/s)
- tuned tg at depth 0: samples spread 30% (12.87-18.39 tokens/s)
- tuned tg at depth 4096: samples spread 29% (12.67-17.87 tokens/s)
- coded: the chosen switches gained under 2% when confirmed; keep the defaults

# autotune: q15-bf16.gguf

Conditions: {"date": "2026-11-08T22:32:32Z", "gpu": "NVIDIA RTX 2000 Ada Generation, 595.91.07, 16380, 8.9", "host": "x86_64", "env_commit": "?"}

## plain: q15-bf16.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"BF16": 2944.1, "F32": 0.6}, "size": 3093668992}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 64.84, 1: 62.29, 0: 64.81, default again 64.82 (noise 0.0%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 64.83, 64: 64.83, 128: 64.83, default again 64.82 (noise 0.0%, gain needed 2.0%) -> 32
- GQZ_FA_G6 (tg_deep): -: 61.98, 0: 61.99, 1: 61.95, default again 61.95 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 8620.13, 256: 8575.54, 1024: 8607.21, default again 8652.95 (noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 8531.33, 128: 8596.56, 256: 8521.76, default again 8613.24 (noise 1.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 8658.97, -1: 8604.75, 2: 8564.19, default again 8633.73 (noise 0.3%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 8484.80 | 8481.15 | 1.000 |
| pp at depth 4096 | 6909.83 | 6879.39 | 1.004 |
| tg at depth 0 | 64.74 | 64.69 | 1.001 |
| tg at depth 4096 | 61.82 | 61.80 | 1.000 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 8416.62, tg128 64.64 tokens/s

## coded: q15-idx8.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": true, "types": {"I8": 1982.5, "F32": 0.6}, "size": 2085294688}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 45.50, 3: 43.14, 4: 39.52, 32: 37.84, default again 45.54 (noise 0.1%, gain needed 2.0%) -> 16
- LLAMA_IDX8_T (tg): 256: 45.57, 128: 27.86, 512: 44.61, default again 45.56 (noise 0.0%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 45.57, 4: 45.64, 8: 45.65, default again 45.65 (noise 0.2%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 5666.89, 128: 5386.72, 512: 0.00, default again 5682.38 (noise 0.3%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 5684.57, 2: 5687.43, 4: 5565.81, default again 5674.53 (noise 0.2%, gain needed 2.0%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 46.02, 0: 46.06, 1: 50.46, default again 45.89 (noise 0.3%, gain needed 2.0%) -> 1
- GQZ_FA_G6 (tg_deep): -: 48.63, 0: 48.55, 1: 48.59, default again 48.35 (noise 0.6%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 5588.72, 256: 5627.69, 1024: 5585.07, default again 5569.73 (noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 5585.66, 128: 5585.90, 256: 5661.30, default again 5586.67 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 5634.57, -1: 5671.28, 2: 5609.67, default again 5624.86 (noise 0.2%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 5650.57 | 5587.73 | 1.011 |
| pp at depth 4096 | 4967.79 | 4882.33 | 1.018 |
| tg at depth 0 | 45.93 | 50.01 | 0.918 |
| tg at depth 4096 | 44.06 | 48.00 | 0.918 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 5.9e-05 | 5.9e-05 |
| coded | 5.9e-05 | 5.9e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 28% (6251.42-8612.80 tokens/s)
- tuned pp at depth 4096: samples spread 12% (6505.23-7315.44 tokens/s)
- run 45 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/045_knob_LLAMA_IDX8_DECODE_T_512.err

# autotune: q15-bf16.gguf

Conditions: {"date": "2026-11-08T21:13:10Z", "gpu": "NVIDIA RTX A6000, 595.91.07, 49140, 8.6", "host": "x86_64", "env_commit": "?"}

## plain: q15-bf16.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"BF16": 2944.1, "F32": 0.6}, "size": 3093668992}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): 1: 139.74, 0: 183.94 -> 0
- LLAMA_BF16_T (tg): 32: 184.29, 64: 182.85, 128: 182.47 -> 32
- GQZ_FA_G6 (tg_deep): -: 178.25, 0: 177.58, 1: 178.72 -> -
- GQZ_FA_SCAN_MIN (pp): -: 20809.80, 256: 20751.70, 1024: 20980.00 -> -
- GQZ_FA_STRIDE (pp): -: 21051.00, 128: 20915.60, 256: 21022.40 -> -
- GQZ_FA_PB_MAX (pp): -: 21072.70, -1: 19142.80, 2: 20967.10 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 20428.35 | 19762.50 | 1.034 |
| pp at depth 4096 | 16482.55 | 16494.95 | 0.999 |
| tg at depth 0 | 140.47 | 184.17 | 0.763 |
| tg at depth 4096 | 138.06 | 175.25 | 0.788 |

Reference llama.cpp: pp512 20384.10, tg128 184.79 tokens/s

## coded: q15-idx8.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": true, "types": {"I8": 1982.5, "F32": 0.6}, "size": 2085294688}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 98.54, 3: 92.67, 4: 80.47, 32: 88.45 -> 16
- LLAMA_IDX8_T (tg): 256: 99.33, 128: 59.65, 512: 95.38 -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 98.25, 4: 98.91, 8: 98.48 -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 13908.20, 128: 13087.80, 512: 0.00 -> 256
- LLAMA_IDX8_TILES (pp): 1: 13769.40, 2: 12805.50, 4: 11684.90 -> 1
- GQZ_FA_G6 (tg_deep): -: 97.86, 0: 97.70, 1: 97.74 -> -
- GQZ_FA_SCAN_MIN (pp): -: 14087.00, 256: 14050.90, 1024: 14139.20 -> -
- GQZ_FA_STRIDE (pp): -: 14016.10, 128: 14149.20, 256: 14179.70 -> -
- GQZ_FA_PB_MAX (pp): -: 14080.30, -1: 14079.60, 2: 13925.60 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 14024.05 | 13828.55 | 1.014 |
| pp at depth 4096 | 12004.05 | 11940.05 | 1.005 |
| tg at depth 0 | 99.16 | 98.78 | 1.004 |
| tg at depth 4096 | 96.44 | 96.59 | 0.998 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 6e-05 | 6e-05 |
| coded | 6e-05 | 6e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 25% (16355.20-21472.00 tokens/s)
- default pp at depth 4096: samples spread 19% (14258.50-17308.10 tokens/s)
- tuned pp at depth 0: samples spread 20% (16948.40-20976.70 tokens/s)
- tuned pp at depth 4096: samples spread 20% (13673.30-16902.30 tokens/s)
- run 35 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/035_knob_LLAMA_IDX8_DECODE_T_512.err

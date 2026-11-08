# autotune: q15-bf16.gguf

Conditions: {"date": "2026-11-08T23:06:21Z", "gpu": "NVIDIA GeForce RTX 5090, 595.99.02, 32607, 12.0", "host": "x86_64", "env_commit": "?"}

## plain: q15-bf16.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"BF16": 2944.1, "F32": 0.6}, "size": 3093668992}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 407.20, 1: 339.72, 0: 406.65, default again 406.49 (noise 0.2%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 407.11, 64: 406.56, 128: 407.07, default again 406.59 (noise 0.1%, gain needed 2.0%) -> 32
- GQZ_FA_G6 (tg_deep): -: 381.26, 0: 380.83, 1: 380.46, default again 381.13 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 41627.10, 256: 41343.70, 1024: 41954.00, default again 41794.80 (noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 41957.20, 128: 41546.00, 256: 41900.30, default again 42024.50 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 41641.10, -1: 41530.40, 2: 42012.80, default again 41713.80 (noise 0.2%, gain needed 2.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 41514.45 | 41619.25 | 0.997 |
| pp at depth 4096 | 33463.95 | 33443.85 | 1.001 |
| tg at depth 0 | 404.56 | 404.31 | 1.001 |
| tg at depth 4096 | 379.97 | 379.73 | 1.001 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 41392.40, tg128 401.74 tokens/s

## coded: q15-idx8.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": true, "types": {"I8": 1982.5, "F32": 0.6}, "size": 2085294688}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 178.39, 3: 163.39, 4: 172.39, 32: 173.73, default again 178.46 (noise 0.0%, gain needed 2.0%) -> 16
- LLAMA_IDX8_T (tg): 256: 178.54, 128: 88.94, 512: 179.82, default again 178.45 (noise 0.0%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 178.54, 4: 178.28, 8: 178.51, default again 178.55 (noise 0.0%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 28325.50, 128: 26892.10, 512: 0.00, default again 28496.80 (noise 0.6%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 28608.10, 2: 25893.70, 4: 23038.10, default again 28645.80 (noise 0.1%, gain needed 2.0%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 178.48, 0: 178.52, 1: 187.75, default again 178.54 (noise 0.0%, gain needed 2.0%) -> 1
- GQZ_FA_G6 (tg_deep): -: 182.92, 0: 182.78, 1: 182.97, default again 182.78 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 28254.10, 256: 28193.60, 1024: 28300.70, default again 28371.40 (noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 28594.00, 128: 28406.40, 256: 28553.20, default again 28408.30 (noise 0.6%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 28047.60, -1: 28293.80, 2: 28496.40, default again 28545.90 (noise 1.8%, gain needed 3.6%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 28448.55 | 28404.60 | 1.002 |
| pp at depth 4096 | 24910.40 | 24630.85 | 1.011 |
| tg at depth 0 | 178.03 | 186.80 | 0.953 |
| tg at depth 4096 | 172.72 | 180.97 | 0.954 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 5.9e-05 | 5.9e-05 |
| coded | 6e-05 | 6e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 38% (26358.50-42260.70 tokens/s)
- default pp at depth 4096: samples spread 26% (26124.00-34794.10 tokens/s)
- tuned pp at depth 0: samples spread 38% (26512.00-42218.80 tokens/s)
- tuned pp at depth 4096: samples spread 24% (26679.10-34706.70 tokens/s)
- run 45 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/045_knob_LLAMA_IDX8_DECODE_T_512.err

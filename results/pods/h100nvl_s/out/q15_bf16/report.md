# autotune: q15-bf16.gguf

Conditions: {"date": "2026-11-09T00:21:58Z", "gpu": "NVIDIA H100 NVL, 595.91.07, 95830, 9.0", "host": "x86_64", "env_commit": "?"}

## plain: q15-bf16.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"BF16": 2944.1, "F32": 0.6}, "size": 3093668992}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 412.91, 1: 239.50, 0: 411.16, default again 414.58 (noise 0.4%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 414.48, 64: 412.97, 128: 413.19, default again 413.11 (noise 0.3%, gain needed 2.0%) -> 32
- GQZ_FA_G6 (tg_deep): -: 386.49, 0: 386.77, 1: 385.53, default again 374.08 (noise 3.2%, gain needed 6.4%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 57606.50, 256: 56190.00, 1024: 58178.70, default again 57487.90 (noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 57231.50, 128: 57407.80, 256: 56370.00, default again 57210.90 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 58520.90, -1: 58701.60, 2: 58406.30, default again 54449.90 (noise 7.0%, gain needed 13.9%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 55173.80 | 54419.90 | 1.014 |
| pp at depth 4096 | 37899.20 | 36781.05 | 1.030 |
| tg at depth 0 | 406.20 | 400.39 | 1.014 |
| tg at depth 4096 | 383.24 | 376.80 | 1.017 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 55238.50, tg128 400.41 tokens/s

## coded: q15-idx8.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": true, "types": {"I8": 1982.5, "F32": 0.6}, "size": 2085294688}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 135.00, 3: 111.93, 4: 126.15, 32: 125.56, default again 134.60 (noise 0.3%, gain needed 2.0%) -> 16
- LLAMA_IDX8_T (tg): 256: 134.86, 128: 61.15, 512: 138.76, default again 135.09 (noise 0.2%, gain needed 2.0%) -> 512
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 138.51, 4: 138.24, 8: 138.64, default again 138.55 (noise 0.0%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 31685.40, 128: 30928.30, 512: 0.00, default again 30683.00 (noise 3.2%, gain needed 6.3%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 31807.40, 2: 28739.10, 4: 21703.50, default again 30829.00 (noise 3.1%, gain needed 6.2%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 138.90, 0: 130.11, 1: 138.72, default again 138.76 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_G6 (tg_deep): -: 136.12, 0: 135.87, 1: 135.79, default again 136.13 (noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 30648.20, 256: 30982.00, 1024: 31350.20, default again 30575.20 (noise 0.2%, gain needed 2.0%) -> 1024
- GQZ_FA_STRIDE (pp): -: 30674.90, 128: 30715.70, 256: 31501.60, default again 31888.70 (noise 4.0%, gain needed 7.9%) -> -
- GQZ_FA_PB_MAX (pp): -: 30580.80, -1: 31901.90, 2: 31644.80, default again 31953.30 (noise 4.5%, gain needed 9.0%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 31873.35 | 30982.20 | 1.029 |
| pp at depth 4096 | 26665.35 | 26579.00 | 1.003 |
| tg at depth 0 | 135.19 | 138.62 | 0.975 |
| tg at depth 4096 | 130.60 | 133.76 | 0.976 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 197 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 6.1e-05 | 6.1e-05 |
| coded | 6e-05 | 6e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- default pp at depth 0: samples spread 59% (26257.00-58998.80 tokens/s)
- default pp at depth 4096: samples spread 49% (26192.10-44693.40 tokens/s)
- tuned pp at depth 0: samples spread 56% (26004.50-56537.30 tokens/s)
- tuned pp at depth 4096: samples spread 53% (22777.80-42346.30 tokens/s)
- run 45 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/045_knob_LLAMA_IDX8_DECODE_T_512.err
- coded: the chosen switches lose over 2% on some test when confirmed; keep the defaults

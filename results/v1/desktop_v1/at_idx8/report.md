# autotune: model-bf16.gguf

Conditions: {"date": "2026-11-15T01:39:13Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "61d1d4e2", "argv": ["~/compression/gqz_live/v1_src/autotune/autotune.py", "--bin", "~/compression/mixed-precision-quantization/work/llama.cpp-v1/v1-gqz/build-cuda/bin", "--ref-bin", "~/compression/mixed-precision-quantization/work/llama.cpp-v1/v1-stock/build-cuda/bin", "--model", "~/compression/gqz_live/model-bf16.gguf", "--coded", "~/compression/gqz_live/model-idx8.gguf", "--text", "~/compression/gqz_live/C1p.txt", "--no-kv", "--out", "~/compression/gqz_live/v1/at_idx8"], "build": {"libggml-cuda.so": "3e45d90e8d423cd8", "libggml-base.so": "cc5878b84c57f30c", "libllama.so": "7b13b2903cc7d53d"}}

## plain: model-bf16.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 2, "idx8": false, "types": {"BF16": 1136.8, "F32": 0.2}, "size": 1198182176, "kv_heads": 8, "key_len": 128, "kv_lora_rank": 0, "rope_dim": 0, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_BF16_MMV (tg): -: 58.20/57.88/58.15, 1: 55.13/55.01/54.48, 0: 48.29/48.36/43.71 (per process; noise 0.1%, gain needed 2.0%) -> -
- LLAMA_BF16_T (tg): 32: 58.01/58.10/58.12, 64: 56.99/57.72/57.82, 128: 58.73/58.72/58.60 (per process; noise 0.0%, gain needed 2.0%) -> 32
- GQZ_FA_SCAN_MIN (pp): -: 1611.37/1620.77/1617.62, 256: 1616.99/1618.61/1619.79, 1024: 1482.67/1481.18/1251.78 (per process; noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 1368.51/1437.92/1616.91, 128: 1360.63/1429.96/1473.63, 256: 1400.12/1574.79/1573.32 (per process; noise 11.1%, gain needed 22.1%) -> -
- GQZ_FA_PB_MAX (pp): -: 1620.70/1467.96/1480.29, -1: 1455.36/1453.59/1465.39, 2: 1443.50/1456.39/1468.24 (per process; noise 8.7%, gain needed 17.3%) -> -
- GGML_CUDA_GRAPH_OPT (tg): -: 54.27/53.42/51.00, 1: 55.02/51.41/52.37 (per process; noise 1.6%, gain needed 3.1%) -> -
- LLAMA_CUDA_GRAPHS_PASCAL (tg): -: 52.78/54.30/53.10, 1: 54.26/53.81/53.74 (per process; noise 2.2%, gain needed 4.4%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1478.53 | 1479.76 | 0.999 |
| pp at depth 4096 | 608.37 | 607.75 | 1.001 |
| tg at depth 0 | 52.95 | 52.94 | 1.000 |
| tg at depth 4096 | 42.34 | 42.32 | 1.000 |

The defaults were kept: no switch gained enough.

Reference llama.cpp: pp512 1327.22, tg128 43.60 tokens/s

## Flash attention (suggestion, not applied)

`-fa 0` against `-fa 1`, 3 processes each, alternated; tokens/s, best process's median. KLD of off against on: 2 chunks of 2048 tokens, f16 cache.

| test | -fa 1 | -fa 0 | off / on |
|---|---|---|---|
| pp at depth 0 | 1477.92 | 1334.57 | 0.903 |
| pp at depth 8192 | 379.65 | 371.93 | 0.980 |
| tg at depth 0 | 52.87 | 48.81 | 0.923 |
| tg at depth 8192 | 35.32 | 14.58 | 0.413 |

Generation at depth 8192: noise 0.0%, gain needed 2.0% -> -fa 1; KLD -0.0, same top 100.0 %.
Flash attention on kept.

## coded: model-idx8.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 2, "idx8": true, "types": {"I8": 768.0, "F32": 0.2}, "size": 811483200, "kv_heads": 8, "key_len": 128, "kv_lora_rank": 0, "rope_dim": 0, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_VARIANT (tg): 16: 57.73/57.93/57.88, 3: 35.09/35.15/35.17, 4: 26.21/26.29/26.44, 32: 25.53/25.67/25.65 (per process; noise 0.1%, gain needed 2.0%) -> 16
- LLAMA_IDX8_T (tg): 256: 57.99/57.91/57.99, 128: 56.26/56.02/56.20, 512: 0.00/0.00/0.00 (per process; noise 0.0%, gain needed 2.0%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 58.22/58.22/57.34, 4: 52.01/52.03/51.97, 8: 57.92/57.93/57.86 (per process; noise 0.0%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 1363.17/1365.19/1363.18, 128: 1364.51/1364.86/1362.97, 512: 1365.51/1364.50/1363.44 (per process; noise 0.1%, gain needed 2.0%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 1364.80/1363.79/1364.13, 2: 1363.42/1363.50/1364.88, 4: 1364.04/1364.10/1364.41 (per process; noise 0.0%, gain needed 2.0%) -> 1
- LLAMA_IDX8_X3 (tg): -: 57.88/57.98/58.00, 0: 45.92/46.05/46.09 (per process; noise 0.0%, gain needed 2.0%) -> -
- LLAMA_IDX8_SM_IL (tg): -: 55.61/58.04/57.96, 0: 58.07/57.85/58.02, 1: 57.96/58.08/57.86 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 1364.68/1364.29/1365.34, 256: 1385.51/1363.74/1365.76, 1024: 1258.77/1257.31/1257.52 (per process; noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 1364.11/1363.24/1365.12, 128: 1356.00/1355.23/1356.96, 256: 1330.78/1330.23/1329.98 (per process; noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 1363.97/1362.04/1360.37, -1: 1339.15/1328.92/1338.07, 2: 1338.80/1335.94/1338.45 (per process; noise 0.1%, gain needed 2.0%) -> -
- GGML_CUDA_GRAPH_OPT (tg): -: 58.02/58.07/58.11, 1: 57.38/58.18/58.16 (per process; noise 0.1%, gain needed 2.0%) -> -
- LLAMA_CUDA_GRAPHS_PASCAL (tg): -: 58.27/58.13/58.19, 1: 58.01/58.06/57.96 (per process; noise 0.1%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1365.05 | 1362.35 | 1.002 |
| pp at depth 4096 | 586.84 | 587.06 | 1.000 |
| tg at depth 0 | 58.19 | 58.14 | 1.001 |
| tg at depth 4096 | 45.56 | 45.53 | 1.001 |

The defaults were kept: no switch gained enough.

GPU check (LLAMA_IDX8_CHECK, tuned settings): 788 checks (IDX8, X3_DECODE, X3_COLS lines), 0 wrong, 0 not run (no device memory)

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 5.5e-05 | 5.5e-05 |
| coded | 5.6e-05 | 5.6e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- run 87 (knob_LLAMA_IDX8_T_512_r1) exited -6: logs/087_knob_LLAMA_IDX8_T_512_r1.err
- run 90 (knob_LLAMA_IDX8_T_512_r2) exited -6: logs/090_knob_LLAMA_IDX8_T_512_r2.err
- run 93 (knob_LLAMA_IDX8_T_512_r3) exited -6: logs/093_knob_LLAMA_IDX8_T_512_r3.err

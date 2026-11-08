# autotune: olmoe-bf16.gguf

Conditions: {"date": "2026-11-08T21:48:04Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "7b80e3e"}

## plain: olmoe-bf16.gguf

Header: {"arch": "olmoe", "n_layer": 16, "n_expert": 64, "n_ctx_train": 4096, "gqa": 1, "idx8": false, "types": {"BF16": 13193.0, "F32": 8.5}, "size": 13844566048}

- placement tried (layers, pinned): 1/0: 12.24, 1/1: 7.74, 2/0: 13.05, 2/1: 13.09, 3/0: 12.42, 3/1: 13.60, 4/0: 14.39, 4/1: 14.13, 5/0: 15.53, 5/1: 15.23, 6/0: 4.94, 6/1: 4.23
- placement: -ngl 5 {'GGML_CUDA_NO_PINNED': '1'}

- LLAMA_BF16_MMV (tg): 1: 15.03, 0: 15.51 -> 0
- LLAMA_BF16_T (tg): 32: 15.51, 64: 15.34, 128: 14.47 -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 15.47, 1: 15.22 -> 0
- GQZ_FA_SCAN_MIN (pp): -: 191.08, 256: 190.78, 1024: 191.06 -> -
- GQZ_FA_STRIDE (pp): -: 187.95, 128: 191.92, 256: 189.34 -> 128
- GQZ_FA_PB_MAX (pp): -: 192.58, -1: 191.38, 2: 191.44 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 191.35 | 191.40 | 1.000 |
| tg at depth 0 | 14.57 | 14.14 | 1.031 |

## coded: olmoe-idx8.gguf

Header: {"arch": "olmoe", "n_layer": 16, "n_expert": 64, "n_ctx_train": 4096, "gqa": 1, "idx8": true, "types": {"I8": 8863.9, "F32": 8.5}, "size": 9305149728}

- placement tried (layers, pinned): 3/0: 12.93, 3/1: 12.65, 4/0: 12.00, 4/1: 9.45, 5/0: 13.84, 5/1: 9.22, 6/0: 15.14, 6/1: 13.96, 7/0: 13.14, 7/1: 15.23, 8/0: 3.32, 8/1: 3.37
- placement: -ngl 7 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 13.61, 128: 15.57, 512: 0.00 -> 128
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 15.52, 4: 13.24, 8: 14.29 -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 131.08, 128: 128.77, 512: 0.00 -> 256
- LLAMA_IDX8_TILES (pp): 1: 127.38, 2: 128.88, 4: 130.55 -> 4
- GQZ_FA_SCAN_MIN (pp): -: 126.42, 256: 130.47, 1024: 129.24 -> 256
- GQZ_FA_STRIDE (pp): -: 123.20, 128: 130.39, 256: 128.68 -> 128
- GQZ_FA_PB_MAX (pp): -: 127.06, -1: 127.85, 2: 129.49 -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 128.24 | 129.84 | 0.988 |
| tg at depth 0 | 15.01 | 15.76 | 0.952 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 43 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 6.2e-05 | 6.2e-05 |
| coded | 9.4e-05 | 9.4e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- speed falls at 6 GPU layers (pinned 1): 4.23 after 15.23 tokens/s, memory spilled
- speed falls at 6 GPU layers (pinned 0): 4.94 after 15.53 tokens/s, memory spilled
- default tg at depth 0: samples spread 31% (10.31-14.79 tokens/s)
- tuned tg at depth 0: samples spread 34% (10.55-15.41 tokens/s)
- plain: the chosen switches gained under 2% when confirmed; keep the defaults
- speed falls at 8 GPU layers (pinned 1): 3.37 after 15.23 tokens/s, memory spilled
- speed falls at 8 GPU layers (pinned 0): 3.32 after 13.14 tokens/s, memory spilled
- run 47 (knob_LLAMA_IDX8_T_512) exited -6: logs/047_knob_LLAMA_IDX8_T_512.err
- run 53 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/053_knob_LLAMA_IDX8_DECODE_T_512.err
- default pp at depth 0: samples spread 48% (68.39-130.07 tokens/s)
- default tg at depth 0: samples spread 41% (10.57-16.78 tokens/s)
- tuned tg at depth 0: samples spread 33% (10.94-16.22 tokens/s)

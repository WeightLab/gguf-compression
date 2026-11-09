# autotune: olmoe-bf16.gguf

Conditions: {"date": "2026-11-08T23:22:25Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "f8c8f1c"}

## plain: olmoe-bf16.gguf

Header: {"arch": "olmoe", "n_layer": 16, "n_expert": 64, "n_ctx_train": 4096, "gqa": 1, "idx8": false, "types": {"BF16": 13193.0, "F32": 8.5}, "size": 13844566048}

- placement tried (layers, pinned): 1/0: 9.76, 1/1: 1.55, 2/0: 13.21, 2/1: 13.20, 3/0: 9.47, 3/1: 13.57, 4/0: 14.21, 4/1: 14.11, 5/0: 14.14, 5/1: 15.11, 6/0: 9.38, 6/1: 5.64
- placement: -ngl 5 {}

- LLAMA_BF16_MMV (tg): -: 14.66, 1: 14.80, 0: 14.76, default again 15.04 (noise 2.6%, gain needed 5.2%) -> -
- LLAMA_BF16_T (tg): 32: 15.02, 64: 15.06, 128: 15.01, default again 14.86 (noise 1.1%, gain needed 2.2%) -> 32
- LLAMA_BF16_MMV_MOE (tg): 0: 14.75, 1: 14.63, default again 15.04 (noise 2.0%, gain needed 3.9%) -> 0
- GQZ_FA_SCAN_MIN (pp): -: 191.41, 256: 193.19, 1024: 191.51, default again 186.42 (noise 2.6%, gain needed 5.2%) -> -
- GQZ_FA_STRIDE (pp): -: 193.61, 128: 185.50, 256: 192.36, default again 191.81 (noise 0.9%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 188.20, -1: 190.32, 2: 191.61, default again 192.83 (noise 2.5%, gain needed 4.9%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 192.19 | 190.07 | 1.011 |
| tg at depth 0 | 14.51 | 14.27 | 1.017 |

The defaults were kept: no switch gained enough.

## coded: olmoe-idx8.gguf

Header: {"arch": "olmoe", "n_layer": 16, "n_expert": 64, "n_ctx_train": 4096, "gqa": 1, "idx8": true, "types": {"I8": 8863.9, "F32": 8.5}, "size": 9305149728}

- placement tried (layers, pinned): 3/0: 12.15, 3/1: 9.90, 4/0: 13.90, 4/1: 12.62, 5/0: 14.74, 5/1: 14.47, 6/0: 15.30, 6/1: 15.15, 7/0: 16.12, 7/1: 16.30, 8/0: 5.09, 8/1: 5.26
- placement: -ngl 7 {'LLAMA_GQZ_LIVE': '2', 'LLAMA_IDX8_FUSED': '1'}

- LLAMA_IDX8_T (tg): 256: 11.55, 128: 15.39, 512: 0.00, default again 15.98 (noise 38.3%, gain needed 76.6%) -> 256
- LLAMA_IDX8_MAX_PER_SM (tg): 32: 16.34, 4: 15.76, 8: 16.19, default again 16.23 (noise 0.7%, gain needed 2.0%) -> 32
- LLAMA_IDX8_DECODE_T (pp): 256: 131.18, 128: 129.89, 512: 0.00, default again 124.78 (noise 4.9%, gain needed 9.7%) -> 256
- LLAMA_IDX8_TILES (pp): 1: 131.15, 2: 127.89, 4: 125.56, default again 131.52 (noise 0.3%, gain needed 2.0%) -> 1
- LLAMA_IDX8_SM_IL (tg): -: 16.32, 0: 15.95, 1: 16.37, default again 15.22 (noise 6.8%, gain needed 13.6%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 130.47, 256: 128.06, 1024: 129.66, default again 131.02 (noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 127.39, 128: 130.19, 256: 130.51, default again 127.92 (noise 0.4%, gain needed 2.0%) -> 256
- GQZ_FA_PB_MAX (pp): -: 131.31, -1: 130.59, 2: 129.89, default again 127.59 (noise 2.8%, gain needed 5.7%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 131.05 | 130.18 | 1.007 |
| tg at depth 0 | 15.80 | 15.70 | 1.006 |

GPU check (LLAMA_IDX8_CHECK, tuned settings): 43 tensors, 0 wrong

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 6.2e-05 | 6.2e-05 |
| coded | 9.4e-05 | 9.4e-05 |

Generated tokens, plain and coded with their tuned settings: equal

## Alerts

- speed falls at 6 GPU layers (pinned 1): 5.64 after 15.11 tokens/s, memory spilled
- default pp at depth 0: samples spread 59% (80.98-195.20 tokens/s)
- default tg at depth 0: samples spread 32% (10.19-14.78 tokens/s)
- tuned pp at depth 0: samples spread 59% (81.91-194.91 tokens/s)
- tuned tg at depth 0: samples spread 32% (10.42-14.96 tokens/s)
- speed falls at 8 GPU layers (pinned 1): 5.26 after 16.30 tokens/s, memory spilled
- speed falls at 8 GPU layers (pinned 0): 5.09 after 16.12 tokens/s, memory spilled
- run 54 (knob_LLAMA_IDX8_T_512) exited -6: logs/054_knob_LLAMA_IDX8_T_512.err
- run 62 (knob_LLAMA_IDX8_DECODE_T_512) exited -6: logs/062_knob_LLAMA_IDX8_DECODE_T_512.err
- default tg at depth 0: samples spread 36% (11.42-17.08 tokens/s)
- tuned tg at depth 0: samples spread 34% (11.08-16.36 tokens/s)
- coded: the chosen switches gained under 2% when confirmed; keep the defaults

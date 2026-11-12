# autotune: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T12:02:53Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "4288ca5"}

## plain: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048768, "kv_heads": 2, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 67.89, 1x4: 69.85, 1x2: 68.83, 2x2: 68.11, 4x1: 58.45, default again 67.31 (noise 0.9%, gain needed 2.0%) -> 1x4
- LLAMA_MMVQ_FUSED (tg): -: 69.41, 1x2: 74.19, 1x1: 69.26, 2x1: 59.26, 4x1: 51.73, default again 68.52 (noise 1.3%, gain needed 2.6%) -> 1x2
- GQZ_FA_G6 (tg_deep): -: 66.21, 0: 62.04, 1: 66.11, default again 60.64 (noise 8.4%, gain needed 16.8%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 1114.29, 256: 1123.36, 1024: 1078.65, default again 1124.65 (noise 0.9%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 1114.22, 128: 1109.82, 256: 1106.00, default again 1115.87 (noise 0.1%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 1059.55, -1: 1053.84, 2: 1019.49, default again 1125.05 (noise 6.2%, gain needed 12.4%) -> -

| test | defaults (tokens/s, median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 1119.20 | 970.87 | 1.153 |
| pp at depth 4096 | 639.40 | 639.36 | 1.000 |
| tg at depth 0 | 66.90 | 67.87 | 0.986 |
| tg at depth 4096 | 55.47 | 65.20 | 0.851 |


## Alerts

- default tg at depth 4096: samples spread 14% (52.96-60.73 tokens/s)
- tuned pp at depth 0: samples spread 97% (177.07-1120.29 tokens/s)
- tuned tg at depth 4096: samples spread 33% (60.27-81.84 tokens/s)
- plain: the chosen switches lose over 2% on some test when confirmed; keep the defaults

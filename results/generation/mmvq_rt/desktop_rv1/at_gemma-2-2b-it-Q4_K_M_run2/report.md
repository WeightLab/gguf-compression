# autotune: gemma-2-2b-it-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T19:07:56Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d9c7824"}

## plain: gemma-2-2b-it-Q4_K_M.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q4_K": 921.4, "Q6_K": 701.4, "F32": 0.9}, "size": 1708582752, "kv_heads": 4, "key_len": 256, "value_len": 256}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 40.10/40.07/40.08, 1x4: 39.71/44.17/44.19, 1x2: 36.49/43.17/38.83, 2x2: 39.75/42.83/38.28, 4x1: 34.98/36.56/33.55 (per process; noise 0.0%, gain needed 2.0%) -> 1x4; again -: 40.09/40.00/40.03, 1x4: 44.12/44.09/44.12 (gain needed 2.0%) -> 1x4
- LLAMA_MMVQ_FUSED (tg): -: 44.21/44.16/44.11, 1x2: 45.29/45.40/45.30, 1x1: 40.12/44.00/44.10, 2x1: 37.97/41.83/38.31, 4x1: 34.11/37.56/34.71 (per process; noise 0.1%, gain needed 2.0%) -> 1x2; again -: 43.99/44.08/44.07, 1x2: 45.24/45.28/45.13 (gain needed 2.0%) -> 1x2
- GQZ_FA_SCAN_MIN (pp): -: 730.37/727.09/680.42, 256: 731.27/733.50/731.84, 1024: 699.11/648.66/698.58 (per process; noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 730.70/726.27/731.97, 128: 726.67/667.73/728.45, 256: 718.20/702.94/718.50 (per process; noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 731.18/670.24/727.84, -1: 727.43/729.55/727.29, 2: 711.02/729.05/727.33 (per process; noise 0.5%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 730.01 | 730.94 | 0.999 |
| pp at depth 4096 | 411.95 | 412.21 | 0.999 |
| tg at depth 0 | 40.03 | 45.32 | 0.883 |
| tg at depth 4096 | 34.34 | 38.03 | 0.903 |


## Alerts

- default tg at depth 0: samples spread 43% (23.06-40.15 tokens/s)
- default tg at depth 4096: samples spread 41% (20.41-34.34 tokens/s)
- tuned tg at depth 0: samples spread 47% (24.12-45.35 tokens/s)
- tuned tg at depth 4096: samples spread 43% (21.91-38.07 tokens/s)

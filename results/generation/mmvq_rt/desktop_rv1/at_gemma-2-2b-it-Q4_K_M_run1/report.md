# autotune: gemma-2-2b-it-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T18:49:10Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d9c7824"}

## plain: gemma-2-2b-it-Q4_K_M.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q4_K": 921.4, "Q6_K": 701.4, "F32": 0.9}, "size": 1708582752, "kv_heads": 4, "key_len": 256, "value_len": 256}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 36.95/40.38/40.17, 1x4: 44.51/44.32/41.38, 1x2: 43.52/43.52/43.42, 2x2: 43.26/43.21/43.12, 4x1: 36.89/36.91/36.82 (per process; noise 0.5%, gain needed 2.0%) -> 1x4; again -: 40.21/40.32/40.31, 1x4: 44.35/44.35/44.34 (gain needed 2.0%) -> 1x4
- LLAMA_MMVQ_FUSED (tg): -: 44.40/43.61/44.33, 1x2: 45.48/45.58/45.60, 1x1: 40.48/44.31/44.27, 2x1: 35.69/41.98/42.05, 4x1: 35.86/37.68/35.40 (per process; noise 0.2%, gain needed 2.0%) -> 1x2; again -: 41.84/44.08/44.11, 1x2: 45.50/45.47/45.48 (gain needed 2.0%) -> 1x2
- GQZ_FA_SCAN_MIN (pp): -: 680.02/622.36/732.82, 256: 684.35/671.68/735.33, 1024: 593.67/643.98/701.50 (per process; noise 7.2%, gain needed 14.4%) -> -
- GQZ_FA_STRIDE (pp): -: 735.41/727.62/735.49, 128: 728.88/729.39/730.65, 256: 721.45/720.30/695.46 (per process; noise 0.0%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 671.90/650.23/670.91, -1: 655.73/671.94/668.11, 2: 661.04/663.61/665.92 (per process; noise 0.1%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 673.45 | 730.34 | 0.922 |
| pp at depth 4096 | 410.87 | 412.54 | 0.996 |
| tg at depth 0 | 40.15 | 45.54 | 0.882 |
| tg at depth 4096 | 34.43 | 38.07 | 0.905 |


## Alerts

- default pp at depth 0: samples spread 88% (140.00-729.18 tokens/s)
- default tg at depth 0: samples spread 52% (20.91-40.18 tokens/s)
- default tg at depth 4096: samples spread 41% (20.35-34.44 tokens/s)
- tuned tg at depth 0: samples spread 40% (27.44-45.55 tokens/s)

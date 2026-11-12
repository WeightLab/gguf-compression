# autotune: gemma-2-2b-it-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T12:26:31Z", "gpu": "NVIDIA GeForce GTX 1050 Ti, 560.94, 4096, 6.1", "host": "x86_64", "env_commit": "d22a2b2"}

## plain: gemma-2-2b-it-Q4_K_M.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q4_K": 921.4, "Q6_K": 701.4, "F32": 0.9}, "size": 1708582752, "kv_heads": 4, "key_len": 256, "value_len": 256}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 38.42/38.48/38.46, 1x4: 43.43/43.29/43.39, 1x2: 41.68/41.77/42.40, 2x2: 41.24/41.32/41.41, 4x1: 35.61/35.48/35.47 (per process; noise 0.0%, gain needed 2.0%) -> 1x4
- LLAMA_MMVQ_FUSED (tg): -: 42.23/42.87/42.63, 1x2: 43.87/43.63/43.56, 1x1: 43.40/43.31/43.26, 2x1: 40.46/40.60/41.10, 4x1: 36.22/36.34/36.35 (per process; noise 0.6%, gain needed 2.0%) -> 1x2
- GQZ_FA_SCAN_MIN (pp): -: 710.07/696.42/707.24, 256: 708.88/712.51/705.17, 1024: 670.49/685.40/678.77 (per process; noise 0.4%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 704.11/716.99/705.63, 128: 697.92/704.87/703.48, 256: 704.35/696.25/689.18 (per process; noise 1.6%, gain needed 3.2%) -> -
- GQZ_FA_PB_MAX (pp): -: 701.11/681.09/743.23, -1: 716.34/680.72/738.81, 2: 712.60/735.99/736.35 (per process; noise 5.7%, gain needed 11.3%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 714.68 | 744.17 | 0.960 |
| pp at depth 4096 | 403.31 | 407.12 | 0.991 |
| tg at depth 0 | 39.27 | 45.53 | 0.863 |
| tg at depth 4096 | 33.62 | 37.22 | 0.903 |


## Alerts

- default tg at depth 0: samples spread 40% (24.26-40.00 tokens/s)
- default tg at depth 4096: samples spread 39% (21.11-34.23 tokens/s)
- tuned pp at depth 0: samples spread 81% (169.04-746.92 tokens/s)
- tuned tg at depth 4096: samples spread 42% (21.92-37.46 tokens/s)

# autotune: gemma-2-2b-it-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T16:48:39Z", "gpu": "NVIDIA RTX A5000, 595.91.07, 24564, 8.6", "host": "x86_64", "env_commit": "8b997a4"}

## plain: gemma-2-2b-it-Q4_K_M.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q4_K": 921.4, "Q6_K": 701.4, "F32": 0.9}, "size": 1708582752, "kv_heads": 4, "key_len": 256, "value_len": 256}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 229.47/231.95/231.12, 1x4: 239.35/239.00/238.81, 1x2: 232.87/231.94/232.29, 2x2: 239.40/239.39/239.09, 4x1: 231.70/229.21/231.20 (per process; noise 0.4%, gain needed 2.0%) -> 2x2
- LLAMA_MMVQ_FUSED (tg): -: 239.57/234.30/238.96, 1x2: 241.87/239.71/243.17, 1x1: 234.12/233.49/233.34, 2x1: 241.56/240.12/241.85, 4x1: 232.89/235.67/236.35 (per process; noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 10502.40/10780.90/10610.00, 256: 10329.80/10645.50/10298.70, 1024: 10587.10/10396.80/10397.70 (per process; noise 1.6%, gain needed 3.2%) -> -
- GQZ_FA_STRIDE (pp): -: 10677.50/10615.20/10573.00, 128: 10553.50/10564.00/10467.20, 256: 10750.60/10564.60/10344.00 (per process; noise 0.6%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 10417.10/10353.10/10553.10, -1: 10423.50/10593.00/10596.20, 2: 10585.40/10549.30/10021.90 (per process; noise 1.3%, gain needed 2.6%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 10691.00 | 10779.60 | 0.992 |
| pp at depth 4096 | 8673.34 | 8733.44 | 0.993 |
| tg at depth 0 | 231.32 | 238.24 | 0.971 |
| tg at depth 4096 | 200.78 | 205.34 | 0.978 |

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8064; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8064 | rate at 8064 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 208.0 | 0.0 | None | 232.18 | 192.15 | 1.000 | compiled |
| q8_0 q8_0 | 110.5 | 0.002791 | 96.872 | 212.23 | 187.89 | 0.978 | compiled |
| q8_0 q4_0 | 84.5 | 0.005082 | 95.65 | 213.94 | 185.55 | 0.966 | compiled |
| q4_0 q4_0 | 58.5 | 0.008309 | 94.673 | 217.79 | 190.24 | 0.990 | compiled |

Suggested: `-ctk q4_0 -ctv q4_0`: cache 58.5 MiB against 208.0, KLD 0.008309, rate at depth 8064 0.990 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.006875 | 0.007093 |


## Alerts

- default pp at depth 0: samples spread 11% (9585.64-10765.90 tokens/s)
- tuned pp at depth 4096: samples spread 16% (7684.59-9031.26 tokens/s)

# autotune: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T16:45:30Z", "gpu": "NVIDIA RTX A5000, 595.91.07, 24564, 8.6", "host": "x86_64", "env_commit": "8b997a4"}

## plain: Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

Header: {"arch": "qwen2", "n_layer": 28, "n_expert": 0, "n_ctx_train": 32768, "gqa": 6, "idx8": false, "types": {"Q4_K": 596.5, "Q6_K": 337.6, "F32": 0.6}, "size": 986048768, "kv_heads": 2, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 353.56/353.27/350.62, 1x4: 357.24/353.07/350.63, 1x2: 356.35/355.93/356.04, 2x2: 355.39/354.59/354.72, 4x1: 352.02/349.83/352.29 (per process; noise 0.1%, gain needed 2.0%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 352.11/354.51/354.29, 1x2: 365.39/362.62/360.75, 1x1: 336.93/340.60/340.34, 2x1: 360.71/359.77/356.74, 4x1: 356.85/355.36/351.28 (per process; noise 0.1%, gain needed 2.0%) -> 1x2
- GQZ_FA_G6 (tg_deep): -: 339.51/338.75/338.39, 0: 338.16/334.54/338.12, 1: 337.37/332.59/337.34 (per process; noise 0.2%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 14699.30/14394.70/13256.30, 256: 13576.40/14470.00/14190.60, 1024: 14493.30/14356.50/14695.30 (per process; noise 2.1%, gain needed 4.1%) -> -
- GQZ_FA_STRIDE (pp): -: 14512.70/14545.60/14629.20, 128: 14526.20/14625.10/14598.20, 256: 14590.50/14494.80/14430.90 (per process; noise 0.6%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 14505.50/14547.20/14492.20, -1: 14583.10/14315.80/14355.70, 2: 14537.20/14644.30/14513.40 (per process; noise 0.3%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 14734.30 | 14655.20 | 1.005 |
| pp at depth 4096 | 12537.30 | 12597.20 | 0.995 |
| tg at depth 0 | 349.86 | 363.01 | 0.964 |
| tg at depth 4096 | 323.54 | 336.12 | 0.963 |

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 56.0 | 0.0 | None | 360.00 | 317.50 | 1.000 | compiled |
| q8_0 q8_0 | 29.8 | 0.009186 | 94.868 | 337.25 | 256.43 | 0.808 | compiled |
| q8_0 q4_0 | 22.8 | 0.014272 | 93.06 | 338.28 | 254.99 | 0.803 | compiled |
| q4_0 q4_0 | 15.8 | 6.217375 | 3.03 | 336.40 | 258.78 | 0.815 | compiled |

Smallest, slower at depth: `-ctk q8_0 -ctv q8_0`: cache 29.8 MiB, KLD 0.009186, rate at depth 8192 0.808 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.012715 | 0.012131 |


## Alerts

- default pp at depth 0: samples spread 21% (11861.30-14909.80 tokens/s)
- default pp at depth 4096: samples spread 17% (10630.20-12716.50 tokens/s)
- tuned pp at depth 0: samples spread 18% (12394.20-15052.80 tokens/s)
- tuned pp at depth 4096: samples spread 19% (10326.40-12648.20 tokens/s)

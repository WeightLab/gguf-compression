# autotune: gemma-2-2b-it-Q4_K_M.gguf

Conditions: {"date": "2026-11-12T16:56:22Z", "gpu": "NVIDIA RTX A5000, 595.91.07, 24564, 8.6", "host": "x86_64", "env_commit": "8b997a4"}

## plain: gemma-2-2b-it-Q4_K_M.gguf

Header: {"arch": "gemma2", "n_layer": 26, "n_expert": 0, "n_ctx_train": 8192, "gqa": 2, "idx8": false, "types": {"Q4_K": 921.4, "Q6_K": 701.4, "F32": 0.9}, "size": 1708582752, "kv_heads": 4, "key_len": 256, "value_len": 256}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 231.97/226.14/232.77, 1x4: 239.68/231.75/239.34, 1x2: 232.13/230.41/232.36, 2x2: 239.30/238.95/237.51, 4x1: 228.81/232.44/230.01 (per process; noise 0.3%, gain needed 2.0%) -> 1x4
- LLAMA_MMVQ_FUSED (tg): -: 237.34/238.99/238.49, 1x2: 237.53/243.18/242.84, 1x1: 234.22/237.97/236.36, 2x1: 242.19/242.00/245.19, 4x1: 235.29/238.54/238.65 (per process; noise 0.2%, gain needed 2.0%) -> 2x1
- GQZ_FA_SCAN_MIN (pp): -: 10633.10/10577.90/10478.70, 256: 10508.40/10436.00/10529.50, 1024: 10705.80/10482.60/10671.00 (per process; noise 0.5%, gain needed 2.0%) -> -
- GQZ_FA_STRIDE (pp): -: 10555.60/10591.70/10511.00, 128: 10649.20/10749.40/10484.50, 256: 10571.80/10607.40/10801.10 (per process; noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_PB_MAX (pp): -: 10606.30/10570.00/10430.90, -1: 10426.20/10385.30/10418.20, 2: 10343.10/10565.30/10533.40 (per process; noise 0.3%, gain needed 2.0%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 10553.80 | 10743.20 | 0.982 |
| pp at depth 4096 | 8678.23 | 8609.40 | 1.008 |
| tg at depth 0 | 229.09 | 244.06 | 0.939 |
| tg at depth 4096 | 200.40 | 210.08 | 0.954 |

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8064; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8064 | rate at 8064 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 208.0 | 0.0 | None | 241.44 | 196.64 | 1.000 | compiled |
| q8_0 q8_0 | 110.5 | 0.002791 | 96.872 | 224.27 | 192.71 | 0.980 | compiled |
| q8_0 q4_0 | 84.5 | 0.005082 | 95.65 | 217.63 | 192.27 | 0.978 | compiled |
| q4_0 q4_0 | 58.5 | 0.008309 | 94.673 | 218.14 | 191.70 | 0.975 | compiled |

Smallest, slower at depth: `-ctk q4_0 -ctv q4_0`: cache 58.5 MiB, KLD 0.008309, rate at depth 8064 0.975 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.006875 | 0.006669 |


## Alerts

- default pp at depth 0: samples spread 11% (9400.96-10577.60 tokens/s)
- tuned pp at depth 0: samples spread 12% (9442.15-10746.30 tokens/s)

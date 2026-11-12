# autotune: Qwen3-1.7B-Q8_0.gguf

Conditions: {"date": "2026-11-12T16:52:46Z", "gpu": "NVIDIA RTX A5000, 595.91.07, 24564, 8.6", "host": "x86_64", "env_commit": "8b997a4"}

## plain: Qwen3-1.7B-Q8_0.gguf

Header: {"arch": "qwen3", "n_layer": 28, "n_expert": 0, "n_ctx_train": 40960, "gqa": 2, "idx8": false, "types": {"Q8_0": 1743.3, "F32": 0.5}, "size": 1834426016, "kv_heads": 8, "key_len": 128, "value_len": 128}

- fits: every layer on the GPU
- placement: -ngl 99 {}

- LLAMA_MMVQ_PLAIN (tg): -: 258.99/259.93/261.53, 1x4: 262.55/261.13/260.55, 1x2: 259.81/261.45/260.25, 2x2: 261.96/264.15/264.26, 4x1: 260.26/261.26/260.82 (per process; noise 0.6%, gain needed 2.0%) -> -
- LLAMA_MMVQ_FUSED (tg): -: 260.67/256.92/259.88, 1x2: 255.36/250.80/254.79, 1x1: 253.99/251.01/251.13, 2x1: 260.97/257.37/258.44, 4x1: 258.15/260.06/257.95 (per process; noise 0.3%, gain needed 2.0%) -> -
- GQZ_FA_SCAN_MIN (pp): -: 16779.90/16093.30/16162.70, 256: 16072.40/16399.40/15926.50, 1024: 15963.60/16122.80/16596.40 (per process; noise 3.7%, gain needed 7.4%) -> -
- GQZ_FA_STRIDE (pp): -: 16727.60/16492.00/16304.80, 128: 16591.00/16615.60/16571.20, 256: 16540.60/16192.20/16368.70 (per process; noise 1.4%, gain needed 2.8%) -> -
- GQZ_FA_PB_MAX (pp): -: 16165.20/16577.50/16234.50, -1: 16329.10/16345.70/16370.00, 2: 16672.30/16520.60/16195.50 (per process; noise 2.1%, gain needed 4.1%) -> -

| test | defaults (tokens/s, best process's median) | tuned | time tuned / defaults |
|---|---|---|---|
| pp at depth 0 | 16621.80 | 16535.30 | 1.005 |
| pp at depth 4096 | 14165.40 | 14059.70 | 1.008 |
| tg at depth 0 | 259.64 | 259.75 | 1.000 |
| tg at depth 4096 | 220.52 | 220.61 | 1.000 |

The defaults were kept: no switch gained enough.

## KV cache types (suggestions, not applied)

KLD against the f16 cache on the GPU, 2 chunks of 2048 tokens; generation of 64 tokens at depth 0 and 8192; cache size estimated from the header at context 2048 (all layers, full attention). Suggested only under KLD 0.01.

| -ctk -ctv | cache MiB (estimated) | mean KLD | same top % | tg at 0 (tokens/s) | tg at 8192 | rate at 8192 / f16 | kernel |
|---|---|---|---|---|---|---|---|
| f16 f16 | 224.0 | 0.0 | None | 259.78 | 191.92 | 1.000 | compiled |
| q8_0 q8_0 | 119.0 | 0.002429 | 97.996 | 248.13 | 190.38 | 0.992 | compiled |
| q8_0 q4_0 | 91.0 | 0.008362 | 95.748 | 247.31 | 186.41 | 0.971 | compiled |
| q4_0 q4_0 | 63.0 | 0.433448 | 76.002 | 244.76 | 188.01 | 0.980 | compiled |

Suggested: `-ctk q8_0 -ctv q8_0`: cache 119.0 MiB against 224.0, KLD 0.002429, rate at depth 8192 0.992 of f16's.
Smaller still, slower at depth: `-ctk q8_0 -ctv q4_0`: cache 91.0 MiB, KLD 0.008362, rate at depth 8192 0.971 of f16's.

## KLD against a CPU reference of the plain file

| file | defaults | tuned |
|---|---|---|
| plain | 0.002204 | 0.002204 |


## Alerts

- default pp at depth 0: samples spread 14% (14863.50-17126.50 tokens/s)
- tuned pp at depth 0: samples spread 17% (14152.10-16984.90 tokens/s)
- tuned pp at depth 4096: samples spread 14% (12685.40-14622.50 tokens/s)

| model                          |       size |     params | backend    | ngl |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | --: | --------------: | -------------------: |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  -1 |   1 |           pp512 |       1086.98 ± 0.26 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  -1 |   1 |           tg128 |         65.68 ± 0.19 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  -1 |   1 |   pp512 @ d4096 |        653.67 ± 1.70 |
| qwen2 1.5B Q4_K - Medium       | 934.69 MiB |     1.54 B | CUDA       |  -1 |   1 |   tg128 @ d4096 |         56.08 ± 0.12 |

build: 8f97d82da (11727)

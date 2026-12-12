# autotune

Picks the fastest settings of our llama.cpp patch (`llamacpp_gqz/gqz_stream.patch` or `gqz_stream_v1.patch`) for one model on one GPU, checks them,
and writes a report. It changes no code: every setting it tries is an environment switch the patch already reads or,
since 2026-11-14, a llama.cpp command-line option.

What it does, in order:

1. Reads the GPU (nvidia-smi; amd-smi on AMD, where the NVIDIA-only switches `LLAMA_MMVQ_PLAIN`, `LLAMA_MMVQ_FUSED` and
   `LLAMA_CUDA_GRAPHS_PASCAL` are skipped) and the model's GGUF header (architecture, layers, experts, query heads per KV head, bytes by
   type) without loading the model.
2. Placement. A file under 80% of the GPU's memory goes fully on the GPU. A larger one gets a ladder of GPU layer counts
   around an estimate, with pinned host memory and without (`GGML_CUDA_NO_PINNED=1`). The ladder stops when one more
   layer drops the rate under 60% of the previous count (memory spilled; RESULTS.md sections 56, 58). With
   `--place-depth N` (since 2026-11-14; default 0) the count is chosen by the generation rate at depth N instead of 0, so
   the KV cache's room on the GPU counts (a hypothesis from reading llama.cpp's source; measured in RESULTS.md section
   94: one layer fewer, 1.07-1.09x at depth 4,096 on the 14B dense file, not the 1.5x predicted).
   Since 2026-11-14, a split placement then goes through `llama-server` at `--server-ctx` (4,096; 0 skips it), with one
   prompt of about a third of that context from `--text`: while the server fails (does not come up, the request fails,
   or it exits after it), one GPU layer fewer. llama-bench, which measures the ladder, does not hold the server's
   buffers; a placement it chose aborted llama-server with CUDA out of memory (section 93).
3. Switches (`KNOBS` in `autotune.py`), one at a time from the defaults, each judged on the measure it acts on:
   generation at depth 0, generation at depth 4,096, or a prompt of 512. Each value runs in 3 processes (`ROUNDS`), the
   values alternated, and counts by its best process's median: on the GTX 1050 Ti some processes run every setting
   in a slower mode (sections 84, 87). A value is kept when it beats the default by at least 2% (`MIN_GAIN`) or twice
   the gap between the default's two best processes, whichever is larger; values within that margin of the best tie, and
   the first in `KNOBS` order wins; a value other than the default is measured again against it in new processes and kept
   only if chosen again (section 89). `LLAMA_CUDA_GRAPHS_PASCAL` is also among the switches. Since 2026-11-12 the switches include
   `LLAMA_MMVQ_PLAIN` and `LLAMA_MMVQ_FUSED`, warps x rows per block at one column (section 87). Since 2026-11-14
   they include llama.cpp's own `GGML_CUDA_GRAPH_OPT=1`, and, for split models only, two command-line options: `-t`
   (llama.cpp's default against one thread fewer than the host's CPUs) and `--poll 0` (against 50). A chosen option
   goes on the arguments line of `best_plain.env` (which `run_ce.sh` reads), not in its environment lines.
   Since 2026-11-26 they include `LLAMA_IDX8_BLOCKS=0` (one tile per block): 1.07x on the MI300X and the patch's HIP
   default since section 99, so on AMD it tests the same setting twice; on NVIDIA it is untested.
4. Confirmation: defaults against the chosen settings, 3 processes each, alternated, prompt 512 and generation 128 at
   depth 0 and 4,096 (when the model's context allows), compared by the best process's median. The chosen settings are
   kept only if some test gains 2% and none loses more than 2%; otherwise the defaults are kept and an alert says why.
5. Checks:
   - coded files: `LLAMA_IDX8_CHECK` with the chosen settings (every weight on the GPU against the decoder; the x3
     decoder's and the x3 product's lines, `X3_DECODE_CHECK` and `X3_COLS_CHECK`, count too, and a check that found
     no device memory raises an alert);
   - KLD against a CPU reference of the plain file (`CUDA_VISIBLE_DEVICES=`, `-ngl 0`, batches of 1), defaults and chosen;
   - generated tokens, plain against coded.
6. KV cache types (`KV_TYPES`: f16, q8_0-q8_0, q8_0-q4_0, q4_0-q4_0 for K-V), on the plain file with the chosen
   settings: generation at depth 0 and `--kv-depth` (8,192, capped by the model's context), KLD against the f16 cache on
   the GPU (`--kv-chunks` 2 of `--kv-ctx` 2,048 tokens), and the cache size llama.cpp allocates, read from its log
   (the KLD runs pass `-lv 4`, the verbosity at which it prints `llama_kv_cache: size`; two lines summed for
   sliding-window models), else estimated from the header (all layers, full attention; MLA as one latent per token).
   *Note 2026-11-14:* until this date the size was always the header estimate, which counted MLA models (deepseek2)
   as heads x (key + value), several times too large, and sliding-window layers at full context. They change the results, so
   they are suggested, never applied. Two suggestions at most, among the types under KLD 0.01 (`KV_KLD_MAX`, our
   threshold; RESULTS.md section 85 has 0.002-0.008 for q8_0 K and 0.35-6.3 for q4_0 K on Qwen models): the smallest
   cache that generates at depth at least 98% as fast as f16, and the smallest cache at any speed. A pair without a
   flash-attention kernel in the build (llama.cpp then converts K and V to f16, slow) is never suggested and raises an
   alert. Our patch compiles q8_0-q4_0 since 2026-11-12 (`GGML_CUDA_FA_QUANTS` default in `gqz_stream.patch`).
   Then (since 2026-11-14; `--no-fa` skips it) flash attention off (`-fa 0`) against on, the setting of every other
   measure here and of `run_ce.sh`: prompt 512 and generation 64 at depth 0 and the KV depth, 3 processes each,
   alternated, and the KLD of off against on (f16 cache). Suggested, not applied, when `choose()` keeps it on generation
   at depth and its KLD is under 0.01 (`FA_KLD_MAX`); the report shows the prompt rows too. A quantized V cache needs
   flash attention on. Section 94: off generated 2.41x as fast at depth 4,096 on DeepSeek-Coder-V2-Lite split on the
   GTX 1050 Ti.
7. Output in `--out`:
   - `report.md`, with an Alerts section;
   - `best_plain.env` and `best_coded.env`;
   - `runs.jsonl`, every command with its environment, exit code and raw samples;
   - `logs/`, each command's stdout and stderr.

Alerts mark what needs a person:
- a run that failed;
- a fall in speed when one more layer goes to the GPU;
- wrong weights;
- a KLD worse than the defaults' (above 1.5x plus 0.0005);
- samples spread over 10%;
- no gain from the chosen settings;
- different tokens. These are expected with quantized files (section 36), but not with BF16.

## Use

```
python3 autotune/autotune.py --bin BUILD/bin --model M-bf16.gguf --coded M-idx8.gguf \
    --ref-bin REFERENCE/bin --text C1p.txt --out results/autotune/M
```

- `--bin`: our build's directory, with `llama-bench`, `llama-perplexity` and `llama-gqz-prof`.
- `--ref-bin` (optional): llama.cpp without the patch at the same base commit, for one comparison line in the report.
- `--no-kld`: skips the CPU reference, which is slow for large models on a slow CPU.
- `--kld-ctx`: tokens of the KLD (256 by default).
- `--no-kv`: skips the KV cache types; `--kv-only`: placement, KV cache types and flash attention of the plain file,
  nothing else.
- `--no-fa`: skips flash attention off against on; `--server-ctx N`: context of the llama-server check (0: none).
- `--bin` needs `llama-server` too for a split model's check.

Python 3 standard library only. `test_autotune.py` checks the choice rules with a fake `llama-bench` (no GPU); it runs
under pytest or as a script.

*Note 2026-11-13:* until this date the GPU check counted only `IDX8_CHECK` lines, so wrong weights reported by
`X3_DECODE_CHECK` or `X3_COLS_CHECK` would not have raised an alert; the 18 committed `*check_idx8.err` logs have
no such lines (no x3 file went through autotune), so no reported check changes. The KV step also ran the f16
perplexity twice (the second only wrote the base again); it runs once now.

## What it cannot do

It searches the switches that exist. A new model or GPU can need work no search finds, as sections 55-59 did: a row
longer than 1,024 threads, a kernel for experts, experts out of the decode slot. The alerts are meant to show when that is
the case, not to fix it.

The defaults and the value lists were set on one GTX 1050 Ti. Earlier versions also ran on rented GPUs: RTX A6000,
RTX 2000 Ada, RTX 5090, RTX A5000, H100 NVL (RESULTS.md sections 64, 66-68, 70; `results/pods/*/out/*/report.md`). The version
with the best of three processes, the warps x rows switches and the KV step: GTX 1050 Ti (sections 86, 87) and section
88's rented GPU.
*Note 2026-11-12:* this paragraph said "only on one GTX 1050 Ti so far", which the pod runs above had made stale.

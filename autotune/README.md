# autotune

Picks the fastest settings of our llama.cpp patch (`llamacpp_gqz/gqz_stream.patch`) for one model on one GPU, checks them,
and writes a report. It changes no code: every setting it tries is an environment switch the patch already reads.

What it does, in order:

1. Reads the GPU (nvidia-smi) and the model's GGUF header (architecture, layers, experts, query heads per KV head, bytes by
   type) without loading the model.
2. Placement. A file under 80% of the GPU's memory goes fully on the GPU. A larger one gets a ladder of GPU layer counts
   around an estimate, with pinned host memory and without (`GGML_CUDA_NO_PINNED=1`). The ladder stops when one more
   layer drops the rate under 60% of the previous count (memory spilled; RESULTS.md sections 56, 58).
3. Switches (`KNOBS` in `autotune.py`), one at a time from the defaults, each judged on the measure it acts on:
   generation at depth 0, generation at depth 4,096, or a prompt of 512. After its values, the default is measured
   again; a value is kept when it raises the median rate by at least 2% (`MIN_GAIN`) or twice the difference between
   the two measures of the default, whichever is larger (section 64 saw 5% between two runs of one setting).
4. Confirmation: defaults against the chosen settings, 2 rounds alternated, prompt 512 and generation 128 at depth 0 and
   4,096 (when the model's context allows). The chosen settings are kept only if some test gains 2% and none loses more
   than 2%; otherwise the defaults are kept and an alert says why.
5. Checks:
   - coded files: `LLAMA_IDX8_CHECK` with the chosen settings (every weight on the GPU against the decoder);
   - KLD against a CPU reference of the plain file (`CUDA_VISIBLE_DEVICES=`, `-ngl 0`, batches of 1), defaults and chosen;
   - generated tokens, plain against coded.
6. Output in `--out`:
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

Python 3 standard library only. `test_autotune.py` checks the choice rules with a fake `llama-bench` (no GPU).

## What it cannot do

It searches the switches that exist. A new model or GPU can need work no search finds, as sections 55-59 did: a row
longer than 1,024 threads, a kernel for experts, experts out of the decode slot. The alerts are meant to show when that is
the case, not to fix it.

Only on one GTX 1050 Ti so far; the defaults and the value lists were set on that GPU.

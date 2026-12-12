# Methodology

Written 2026-10-28 (review `REVIEW_2026-10-28.md`, M2) from the scripts, the result files and
`RESULTS.md` sections 1-7; it describes the work as done from 2026-09-30 to 2026-10-22. *2026-12-12:* the machine table,
the llama.cpp protocol and the threats below cover the later sections; the models of the later sections are named in
`ATTRIBUTION.md` and in each section, not in the Data table.

## Question

Can the quantized weights of a llama.cpp GGUF file be made smaller losslessly, with a per-tensor
entropy code and an idx8-style block index (as in [idx8-kernels](https://github.com/WeightLab/idx8-kernels) `cuda/`), and by how much against
a general-purpose compressor? Section 5 asks a side question on BF16 weights (spatial structure,
neuron reordering) for DF11 and idx8.

## Data

| section | file | subset used |
|---|---|---|
| 1, 4 | bartowski/Llama-3.2-1B-Instruct-GGUF, Q8_0 | all 113 Q8_0 tensors; roundtrip on 2 |
| 2, 4 | same repo, Q6_K and Q4_K_M | all quantized tensors (113 each); roundtrip on 2 per file |
| 3, 4 | same repo, IQ4_XS | all 113 quantized tensors; roundtrip on 3 |
| 5 | Qwen/Qwen3-0.6B, BF16 safetensors | 198 matrices; FFN neurons of 28 layers reordered |
| 6, 7 | gianni-cor/bitnet_b1_58-large-TQ2_0 | section 6: all 169 quantized tensors; section 7: the 168 TQ2_0 tensors; roundtrip on 3 |
| 18 | bartowski's Qwen2.5-1.5B-Instruct, gemma-2-2b-it and Meta-Llama-3.1-8B-Instruct GGUF repos: Q8_0, Q6_K, Q4_K_M, IQ4_XS | whole files: containers, zstd, GPU decoder |

Revisions and SHA-256 of every file: `results/model_sha256.txt` (Qwen3-0.6B:
`results/structure/env.txt`). The files are not in the repository (`models/` is ignored); the
SHA-256 values equal the Hugging Face LFS records of those revisions.

## Hardware and software

*Status 2026-11-26, extended 2026-12-12:* the text below the table was written for sections 1-12 (CPU only). Where a
section of RESULTS.md gives other conditions, the section wins.

| machine | used in | hardware and software |
|---|---|---|
| dev box | sections 1-6 (i3), later CPU runs (i5) | Intel Core i3-2365M, 3 GiB, until 2026-10; Intel Core i5-3470T, 7,215 MiB, first recorded 2026-10-28; no GPU; CPU runs and pocl (OpenCL on the CPU, section 12) |
| desktop | sections 13 on (most GPU results) | Ryzen 3 1300X (4 cores), 23 GiB as WSL reports it (section 90), GTX 1050 Ti 4 GiB (Pascal, sm_61), driver 560.94, Windows with WSL2 Ubuntu 24.04, CUDA 12.6; its clock cannot be locked (no administrator rights in WSL, section 19) |
| Intel box | sections 14, 17, 43-44, 97 | Celeron J3455 with HD Graphics 500 (Gen9), NEO 24.35, about 1 GB free, shared with other services |
| RunPod pods | sections 64-70, 73, 79, 88 and others | A40, RTX A5000, RTX A6000, RTX 2000 Ada, RTX 4090, RTX 5090, H100 NVL, H100 SXM; one pod per session (several RTX 4090 and RTX A5000 sessions); type, driver, image, cost and duration in each section and its `results/pods/<pod>/session.log` |
| AMD droplet | sections 98-99 | one AMD Instinct MI300X VF (AMD Developer Cloud), ROCm image, llama.cpp built with `GGML_HIP` for gfx942 |

llama.cpp bases: b11727 (commit 8f97d82da) for `gqz.patch` and `gqz_stream.patch`; v1.0.0 (b1b770d90) for
`gqz_stream_v1.patch` (section 97). The patched build is checked for exactness with `LLAMA_IDX8_CHECK` (every weight of
a coded tensor through the product kernel and the decode kernel, against the host decode) and, for `.gqz` loads,
`LLAMA_GQZ_GPU_CHECK`; output against a reference by KLD (`llama-perplexity --kl-divergence`) and by tokens. Equal
tokens are no test on quantized files, where a rounding change alone moves them (section 36); a CPU reference needs
`CUDA_VISIBLE_DEVICES=` even at `-ngl 0` (section 37).

GPU timing from section 32 on: llama.cpp's own tools (`llama-bench`, `llama-batched-bench`) or `llama-gqz-prof`; the
variants run in separate processes in turn, several rounds, the median per process, and the ratio of medians; the clock
sampled during the runs (`nvidia-smi` at 1 Hz, or a `clock64` probe). Differences under about 3% are not resolved on
the desktop (section 37). Memory: VRAM used and reserved by the coded store, `nvidia-smi` peak, peak RSS; ratios are
written time A / time B or size A / size B as stated.

Sections 1-12, CPU only. Sections 1-6 (2026-09-30 to 2026-10-01): the dev box, an Intel Core i3-2365M with
3 GiB RAM as `free -g` rounds it (recorded in `results/q8_measure_env.txt` and `kq_measure_env.txt`; the other env
files of those days do not record the CPU). Section 7 (2026-10-22): `split_env.txt` records the
kernel and numpy but not the CPU. zstd split (2026-10-28): an Intel Core i5-3470T, recorded in
`results/zstd_split/zstd_split.txt`. Python 3.12.3 and numpy 2.5.3-2.5.4 per env file; the `gguf`
package 0.19.0 for the dequantizer check; torch 2.14.0 and transformers 5.17.0 for section 5's
validation. zstd 1.5.5 for the whole-file baselines of 2026-09-30/10-01, 1.5.7 for the split of
2026-10-28. `requirements.txt` lists the packages.

## What is measured

Per tensor, on the file's own values (`q8_measure.py`, `kq_measure.py`, `ternary_split.py`):

- q (the quantized integers, or 5-trit groups for TQ2_0): entropy and the exact size of a Huffman
  code built for the tensor (lengths limited to 32 bits), table counted (5 bits per alphabet
  symbol);
- each metadata field (scales, mins, FP16 d, dmin): entropy and a Huffman code with its table
  (5 bits per symbol for integer fields, 16 + 5 bits per distinct FP16 value), kept raw where
  coding is not smaller;
- the index over q: blocks of B symbols, B = 64 to 2048, in idx8's form (8-bit length field
  relative to the shortest block, escapes at 64 bits, a 32-bit offset per 32 blocks) and with
  the narrowest fixed width that fits every block; totals use the smaller per tensor.

## Accounting

- Sizes are code lengths computed from counts, not files written. ~~No container format was built.~~ (Superseded:
  written containers from sections 9-10; noted 2026-12-12.)
- Whole-file figures (estimated) are the coded tensor bytes (ceil of bits / 8) plus everything
  not coded at its stored size: the header (tokenizer and metadata, 7,831,552 bytes up to the
  data offset in the Llama files) and the F32 tensors; in section 7 also the Q6_K token_embd.
- ~~Metadata has no index: a decoder of one block cannot find its coded scales. That cost is not
  counted (hypothesis: under 0.01-0.02 bits per weight).~~ (Superseded: the containers of sections 9-10 index the
  metadata; noted 2026-12-12.)
- zstd baselines compress the whole file with `-T0` at `-3` and `-19`, and from 2026-10-29 the separated
  fields (section 11: per type and field, per tensor and field, per GGUF byte range); no `--long`, no
  `--ultra -22`, no lzma/xz. Because the idx8-style
  figures leave the header raw while zstd compresses it, the like-for-like comparison is with
  zstd on the tensor data alone, or the idx8-style figure with the header compressed by zstd
  (`results/zstd_split/`, 2026-10-28; RESULTS section 8).

## Correctness protocol

- Field extraction (`kquants.py`) against ground truth: packing the fields back gives the file's
  bytes for every quantized tensor of the 5 files, and the weights computed from the fields equal
  the `gguf` package's dequantizer on the first 4096 blocks of each tensor
  (`results/kquants_check.txt`); 12 mutants of the unpacking code all flagged
  (`results/kquants_mutants.txt`).
- Roundtrip in the size-model scripts (`--verify`, sections 1-7): the q stream of the named tensors is encoded and every block decoded
  starting from its own offset, then compared with the file's values. The offsets are the
  encoder's cumulative block lengths: the index format, the metadata codes, the Q8_0 d code and
  section 7's coded-both variant are counted, not encoded or decoded. Coverage is 2-3 tensors per
  file (Q8_0: 17.8 M of 1,236 M weights).
- Containers (sections 9-10, 2026-10-28/29): every file written (`gguf_pack.py`) and decoded from the
  written bytes alone, every block of q and of each coded metadata field found from the written index;
  each restored file's SHA-256 equals the original's (10 of 10 runs).
- GPU decoder (section 12): every container restored through the OpenCL kernels on pocl and compared with
  the original (SHA-256) and, tensor by tensor, with the CPU decoder; kernel mutants must fail the tests.
  ~~The CUDA dialect is checked by compiling with NVRTC only; no GPU has run it.~~ (superseded, noted 2026-11-26: it ran on the GTX 1050 Ti
  from section 13 and through HIP on the MI300X in section 98.)
- Each check has a corruption test (a flipped bit must be detected); unit tests have mutant
  records: `results/mutants.txt` (q8_measure), `results/structure/mutants.txt`,
  `results/ternary/mutants.txt` (ternary_split, 2026-10-28).
- Section 5's reordering is checked by generation: the same 20 greedy tokens from one prompt, and
  a broken order that changes them (`results/structure/validate_reorder.txt`).

## Timing

~~Not measured on a GPU.~~ (superseded, noted 2026-11-26: from section 13 on, GPU timings per section in RESULTS.md.) Run times in the logs are wall times of CPU scripts (and of the OpenCL kernels on a
CPU through pocl, section 12), for orientation only.

## Threats to validity

- One model per family (Llama-3.2-1B-Instruct from one quantizer build; one ternary conversion);
  other models or quantizer builds may code differently.
- Index blocks above 256 symbols were measured only in the size model; the written files (sections 9-10)
  are 0.03-0.18 points above it, almost all of it the metadata index.
- ~~Roundtrips cover a few tensors and only the q stream.~~ (Superseded by the whole-file SHA-256 restores of
  sections 9-10 and 18; noted 2026-12-12.)
- The zstd baselines are one general-purpose compressor at two levels; a format-aware baseline
  (per tensor, or on de-interleaved fields) may close part of the gap (hypothesis). (Tested in section 11: it does,
  by the cost of the index; noted 2026-12-12.)
- One GPU of each kind, one unit each; most GPU results on one GTX 1050 Ti under WSL2. Some MI300X results rest on
  transcribed logs (sections 98-99, labelled there). The repository commit that ran on the pods of sections 64, 68 and
  70 is not recorded (their autotune reports log `env_commit "?"`).
- Predictions for section 7 (P1, P3, P4) were arithmetic on counts already measured; only P2 was
  a test (RESULTS section 7, note of 2026-10-28).
- GPU timings (sections 13-19) run without a locked clock: the driver lowers the SM clock while the GPU
  waits between kernels, so a run's GB/s depends on its idle time and on the state it starts in (section 19).
  Compare rates only within one session, or per SM cycle.
- Env files record the parent commit plus "uncommitted script, committed with the results"; the
  exact script is the one in the next commit.

## How to reproduce

`README.md` § Reproduce says where the inputs come from; sections 1-31 of `RESULTS.md` give their exact commands, later
sections their run scripts; the exact command lines are in the env files and run logs under `results/`.

## Raw data

`results/` (layouts, per-tensor JSON, logs, env files, zstd baselines, mutant records);
`results/blocks/` (section 4), `results/structure/` (section 5), `results/ternary/` (sections 6-7),
`results/zstd_split/` (header and data compressed separately, 2026-10-28).

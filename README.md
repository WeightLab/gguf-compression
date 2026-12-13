# gguf-compression

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

Lossless compression of llama.cpp's GGUF model files, and BF16 weights kept coded in GPU memory while llama.cpp runs
the model. Three parts:

1. **A compressed container (GQZ2)** for GGUF files: each quantized tensor's fields (codes, scales) coded with Huffman
   and an idx8-style block index (one small offset per block of B symbols, as in
   [idx8-kernels](https://github.com/WeightLab/idx8-kernels)), so any block can be found without decoding the rest. Restored byte for byte by a
   CPU tool, a GPU decoder (one C source for OpenCL and CUDA/HIP) and a llama.cpp patch that loads `.gqz` files.
2. **Weights kept coded in VRAM** inside llama.cpp: the BF16 tensors of an idx8 GGUF (BF16 exponents entropy-coded
   with a block index, sign and mantissa bytes kept; written by
   [mixed-precision-quantization](https://github.com/WeightLab/mixed-precision-quantization)'s `scripts/idx8_gguf.py`)
   stay coded on the GPU and are decoded inside the matrix-vector product. The idx8 file holds 0.673 of the BF16 bytes;
   in VRAM the default form (x3, below) takes 0.70 of them, and the tokens are the same.
3. **llama.cpp's own kernels on older GPUs**: measured choices of warps and rows per block on Pascal, and `autotune`,
   which picks the patch's switches and llama.cpp's options for one model on one GPU.

Every number below is measured, on the files and GPUs named, and points to its section in `RESULTS.md`, which holds
the data files, commands and conditions.

## 1. Container size

Llama-3.2-1B-Instruct (bartowski's GGUFs) and one ternary model, % of the original file; index every 256 symbols;
zstd 1.5.7 on the whole file (section 10):

| file | GQZ2 | zstd -3 | zstd -19 |
|---|---|---|---|
| Q8_0 | 93.29% | 95.63% | 95.55% |
| Q6_K | 96.27% | 99.40% | 98.93% |
| Q4_K_M | 96.04% | 97.99% | 97.67% |
| IQ4_XS | 97.19% | 98.71% | 98.05% |
| bitnet_b1_58-large TQ2_0 (ternary) | 80.48% | 83.14% | 83.15% |

- On Qwen2.5-1.5B, gemma-2-2b and Llama-3.1-8B (same four formats) within 1 point of these, 0.66-3.23 points under
  zstd -3; all 24 containers (12 files at B = 64 and 256) restored byte for byte on CPU and GPU (section 18).
- 16-bit files: Qwen3-0.6B-Base BF16 66.72% (zstd -3 77.93%); BitNet b1.58 2B4T 70.65% (zstd -3 76.32%) (section 29).
- zstd given the same separated fields is 0.03-0.75 points smaller than GQZ2 at -19, because it pays for no
  random access: the index costs 0.36-0.84 points, and the container without it is smaller than that zstd (section 11).
- The ternary tensors of five ternary models code to 75.5-77.1% of TQ2_0's bits (code lengths, index every 256
  groups; containers written for two of the files) (section 24).

## 2. GPU decoding and llama.cpp

- **Restore on the GPU**: byte for byte on pocl (OpenCL on a CPU), a GTX 1050 Ti, an Intel HD Graphics 500 and an AMD MI300X (sections
  12-17, 98; the MI300X restore rests on a transcribed log). On the GTX 1050 Ti llama.cpp decodes a `.gqz` at load
  in 0.40-1.30 s against 2.31-8.18 s on the CPU (Ryzen 3 1300X), seven files (section 30).
- **Coded in VRAM** (`llamacpp_gqz/gqz_stream.patch`): at load each BF16 tensor becomes a fixed 3-bit code per weight
  over its 7 most frequent exponents plus escapes, with the 8-bit sign/mantissa byte kept ("x3", default since
  section 75), 0.702-0.704 of BF16's bytes. The form is not ours: NWC's layout 2 and ZipServ's TCA-TBE came first
  (`ATTRIBUTION.md`); ours is its use inside llama.cpp and the measurements;
  0 wrong weights against the host decode, same tokens as BF16 (section 72). Generation time, coded / plain BF16, one
  sequence:

| GPU | model | coded / plain | section |
|---|---|---|---|
| GTX 1050 Ti | Qwen2.5-1.5B, Qwen3-1.7B | 0.963, 1.075 | 72 |
| GTX 1050 Ti | granite-3.1-1b-a400m (MoE) | 0.58 | 72 |
| RTX 4090 | Qwen2.5-1.5B | 1.05 | 79 |
| H100 SXM | Qwen2.5-1.5B, granite | 2.02, 1.84 | 73 |

  On the GPUs measured, the faster the memory, the larger the cost (sections 64-70, 73). On the GTX 1050 Ti the
  exponent decode was about half of the coded time of the idx8 form, before x3 (section 71); on an H100 SXM other work grows with bandwidth too, not located (section 73).
  The idx8 form itself (entropy-coded, 0.673-0.674 of BF16) is kept as an option and takes 1.3-1.5x x3's time
  (sections 72, 73, 79). Both are exact.
- **Other back ends**: Intel HD Graphics 500 with OpenCL, Qwen3-0.6B: all weights coded (idx8), exact, 2.018x the time
  per token of llama.cpp's kernels on the F16 file, 329 MiB less peak RSS; our F16 kernels 0.716x (section 43).
  AMD MI300X, the fused idx8 path, exact: 2.14-2.17x BF16's time per token with the defaults set on NVIDIA, 2.00x on
  Qwen3-8B with one tile per block (sections 98, 99).
- **Patch versions**: written on llama.cpp b11727 (8f97d82); ported to v1.0.0 in `gqz_stream_v1.patch` (section 97).

## 3. llama.cpp's kernels on Pascal, and autotune

- One warp per block in llama.cpp's quantized matrix-vector product (`mmvq`) instead of four: 0.69-0.89x the time per
  token on 8 files of 3 models, GTX 1050 Ti (section 36); why, in sections 81-84. Batches of 2-32 and `mmq`: section 37.
- `autotune/` measures the patch's switches and llama.cpp's own options (placement, flash attention, KV cache types,
  threads) for one model on one GPU and writes the settings (`autotune/README.md`; sections 62, 87-90, 96).
- Places where llama.cpp leaves speed or exactness unused, solved or not: `LLAMACPP_MARGINS.md`.

## Scope and what did not work

One GPU of each kind, most results on one GTX 1050 Ti under WSL2. Failed or slower variants are kept with the
reason in their sections (for example: decode kernels v4 gained only about 1.1x at B = 256, section 23; a spinning keep-alive
kernel made generation 364-498x slower, section 47; a new FP32 attention kernel for prompts was not faster, section 54).

## Layout

| path | holds |
|---|---|
| `gguf_pack.py`, `gguf_read.py` | the container: pack, unpack, verify; the GGUF reader |
| `gpu_decode.py`, `gpu_kernels.py`, `gen_*_kernels.py` | the GPU decoder and its kernel generators |
| `llamacpp_gqz/` | the llama.cpp patches (`gqz.patch`, `gqz_stream.patch` on b11727, `gqz_stream_v1.patch` on v1.0.0) |
| `autotune/` | the settings search |
| `q8_measure.py`, `kq_measure.py`, `kquants*.py`, `zstd_*.py`, `container_*.py` | size measurements and baselines (sections 1-11) |
| `ternary_*.py`, `ternary_dot/` | ternary models (sections 6, 7, 24, 28) |
| `structure*.py`, `validate_reorder.py` | side study on BF16 weights (section 5) |
| `chunk_entropy.py`, `f16_split.py` | the zstd comparison (section 11); the F16 embedding of the ternary models (section 24) |
| `clock_*.py` and the other `*_table.py` | GPU clock probes and the scripts that build each section's tables |
| `test_*.py`, `mutants_*.py` | tests and mutant runners |
| `run_*.sh` | local and remote run scripts |
| `results/` | every session's logs, JSON and tables; `results/model_sha256.txt` names each model file |
| `RESULTS.md`, `PREDICTIONS.md`, `METHODOLOGY.md` | results by section; predictions committed before each run; method |
| `IDEAS.md`, `LLAMACPP_*_PLAN.md`, `REVIEW_*.md` | ideas (both since tested, see the file); the llama.cpp plans; reviews of the work |

## Reproduce

Model files are not in the repository. The quantized GGUFs of sections 1-18: revisions and SHA-256 in
`results/model_sha256.txt`; the ternary files of section 24: `results/ternary2/sources.txt`; the other models: their
revisions in `ATTRIBUTION.md` and in each section. The BF16 GGUF `model-bf16.gguf` (Qwen3-0.6B-Base), the idx8 GGUFs
and the text `C1p.txt` are made with mixed-precision-quantization's scripts (`ATTRIBUTION.md`). Python packages in
`requirements.txt`. Sections 1-31 give their exact command and the file that records their conditions; later sections
name their run script and data folder. The patch builds as `llamacpp_gqz/README.md` says. Tests: `python -m pytest` on the
`test_*.py` files (`test_gpu_decode.py` needs pyopencl); mutant runners `mutants_*.py`. Method, accounting and threats
to validity: `METHODOLOGY.md`.

## History and review

The repository was regenerated on 2026-12-12, before it went public, to keep small private details (a user name, a
home path, SSH public keys, pod addresses, a machine's host name) out of its history; contents and dates are otherwise
unchanged. Commit hashes cited before that date are mapped in [REWRITTEN_HASHES.md](REWRITTEN_HASHES.md); the checks
are in `history/`. The review before publication and what was done with each finding:
[REVIEW_2026-12-12.md](REVIEW_2026-12-12.md).

## How this was made

Written with Claude Code (Anthropic), under the author's direction. Claude Code wrote most of the code, kernels and
documentation and ran the tests and measurements; the author chose what to build and measure, and decides what to
publish. Every commit carries a `Co-Authored-By` trailer. Rules: [NORMS.md](NORMS.md); reporting a problem:
[REPORTING.md](REPORTING.md); outside work used: [ATTRIBUTION.md](ATTRIBUTION.md).

## Licence

MIT ([LICENSE](LICENSE)). The patches in `llamacpp_gqz/` and the `mmvq_*.cu` files under `results/` are derived from
llama.cpp (MIT, Copyright (c) 2023-2026 The ggml authors, [LICENSE.llama.cpp](LICENSE.llama.cpp)).

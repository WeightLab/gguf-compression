# gguf-compression

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

Can the quantized weights of a llama.cpp GGUF file be compressed further, losslessly?
First question: a Q8_0 file (8-bit integers in blocks of 32 with one FP16 scale per
block), and whether an entropy code with an idx8-style block index (as in
`../idx8-kernels/cuda`) makes it smaller, and by how much.

Status (2026-10-01): four files of Llama-3.2-1B-Instruct (bartowski) and one ternary model
(bitnet_b1_58-large, TQ2_0), coded
losslessly per tensor (Huffman + idx8-style index; measured code sizes, roundtrips
checked). Size of the whole file (idx8-style: measured coded data plus the unchanged
header and F32 tensors; zstd: measured). The index per block is the smaller of idx8's 8-bit
length field and the narrowest fixed width that fits (`RESULTS.md` section 4):

| file | index every 64 symbols | every 256 | every 2048 | zstd -3 |
|---|---|---|---|---|
| Q8_0 | 94.71% | 93.66% | 93.32% | 95.55% |
| Q6_K | 98.04% | 96.68% | 96.24% | 99.40% |
| Q4_K_M | 98.26% | 96.55% | 95.99% | 97.92% |
| IQ4_XS | 99.59% | 97.83% | 97.23% | 98.56% |
| bitnet_b1_58-large TQ2_0 (ternary; blocks of 5-trit groups) | 81.45% | 80.68% | 80.40% | 83.30% |

The ternary model as a zero mask plus a packed sign stream (`RESULTS.md` section 7, 2026-10-22):
a one-pass, table-free code at 2 - p0 bits per weight (1.6336 here, 1.65-1.69 with block
offsets; TQ1_0 is 1.6875); coding the two streams with Huffman and the index reaches 1.60-1.61,
not under the 5-trit code. The sign stream is incompressible; only the mask gives 0.05 bits.

No GPU decoder yet. Details and scope: `RESULTS.md`. Untested ideas: `IDEAS.md`.

Also measured (`RESULTS.md` section 5, Qwen3-0.6B BF16): weight matrices have no spatial
structure for a blob-based (Gaussian-splat) fit, as stored or after reordering FFN
neurons; and reordering neurons cannot help DF11 or idx8, whose codes ignore position
(at most 0.013 bits per weight for a coder using the neighbour's exponent).

To reproduce: download the file (revision and SHA-256 in `results/model_sha256.txt`)
into `models/`, then `python gguf_read.py models/FILE.gguf` (layout) and
`python q8_measure.py models/FILE.gguf --out results/q8_measure.json --verify
blk.0.attn_k.weight blk.15.ffn_down.weight`; for k-quants `python kquants_check.py FILE`
and `python kq_measure.py FILE --out ...` (commands in `results/kq_measure_env.txt`).
Tests: `python test_q8_measure.py`. Needs numpy (and the `gguf` package for the check).

Norms: `NORMS.md`; reporting problems: `REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.

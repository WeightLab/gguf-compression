# gguf-compression

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

Can the quantized weights of a llama.cpp GGUF file be compressed further, losslessly?
First question: a Q8_0 file (8-bit integers in blocks of 32 with one FP16 scale per
block), and whether an entropy code with an idx8-style block index (as in
`../idx8-kernels/cuda`) makes it smaller, and by how much.

Status (2026-10-28): four files of Llama-3.2-1B-Instruct (bartowski) and one ternary model
(bitnet_b1_58-large, TQ2_0). Per tensor, a Huffman code of q and of each metadata field plus an
idx8-style index over q; sizes are code lengths (measured), not files written. Roundtrips: for Q8_0
the whole file, written and decoded from its own index (section 9); for the others the q stream of
2-3 tensors per file, decoded from the encoder's offsets, with the metadata not indexed
(`METHODOLOGY.md`). Whole file, estimated: coded tensors plus the F32 tensors raw, with the
header compressed by zstd -3 as zstd compresses it; zstd: measured, whole file, zstd 1.5.7
(`RESULTS.md` section 8; the index per block is the smaller of idx8's 8-bit field and the
narrowest fixed width, section 4):

| file | index every 64 symbols | every 256 | every 2048 | zstd -3 | zstd -19 |
|---|---|---|---|---|---|
| Q8_0 | 94.29% | 93.24% | 92.89% | 95.63% | 95.55% |
| Q6_K | 97.49% | 96.13% | 95.69% | 99.40% | 98.93% |
| Q4_K_M | 97.56% | 95.86% | 95.29% | 97.99% | 97.67% |
| IQ4_XS | 98.83% | 97.07% | 96.47% | 98.71% | 98.05% |
| bitnet_b1_58-large TQ2_0 (ternary; blocks of 5-trit groups) | 81.22% | 80.45% | 80.17% | 83.14% | 83.15% |

Written and decoded (2026-10-28, `RESULTS.md` section 9): for Q8_0 a real file, with the metadata
indexed too, is 94.3403% (B = 64) and 93.2893% (B = 256) of the original, 0.054 points above the
estimate above, and decodes back to the original byte for byte (SHA-256). The other rows are still
estimates.

*Corrected 2026-10-28:* this table first left the 7.83 MB header raw in the idx8-style columns
while zstd compressed it, which made the idx8-style files 0.23 (ternary) to 0.76 (IQ4_XS)
points larger than like for like (review
`REVIEW_2026-10-28.md`, E1). zstd baselines are whole-file only; no format-aware baseline.

The ternary model as a zero mask plus a packed sign stream (`RESULTS.md` section 7, 2026-10-22):
a one-pass, table-free code at 2 - p0 bits per weight (1.6336 here, 1.65-1.69 with block
offsets; TQ1_0 is 1.6875); coding the two streams with Huffman and the index reaches 1.60-1.61,
not under the 5-trit code. The sign stream is incompressible; only the mask gives 0.05-0.06 bits per weight.

No GPU decoder yet. Details and scope: `RESULTS.md`. Untested ideas: `IDEAS.md`.

Also measured, outside the GGUF question (`RESULTS.md` section 5, Qwen3-0.6B BF16): weight
matrices have no spatial structure for a blob-based (Gaussian-splat) fit, as stored or after
reordering FFN neurons; reordering neurons does not change the size of DF11's or idx8's
per-tensor codes, which ignore position (idx8's index could change slightly, not measured); a
coder using the neighbour's exponent could gain at most 0.013 bits per weight.

To reproduce: download the files (revisions and SHA-256 in `results/model_sha256.txt`)
into `models/`; packages in `requirements.txt`. The exact command line of each run is in
its env file:

| section | command | conditions |
|---|---|---|
| layout | `python gguf_read.py models/FILE.gguf` | `results/gguf_layout*.txt` |
| 1 | `python q8_measure.py models/Llama-3.2-1B-Instruct-Q8_0.gguf --out results/q8_measure.json --verify blk.0.attn_k.weight blk.15.ffn_down.weight` | `results/q8_measure_env.txt` |
| 2-3 | `python kquants_check.py FILE ...`; `python kq_measure.py FILE --out results/kq_measure_TYPE.json --verify NAMES` | `results/kq_measure_env.txt`, `results/kq_measure_IQ4_XS_env.txt` |
| 4 | `kq_measure.py` on the four files into `results/blocks/`, then `python blocks_table.py` | `results/blocks_env.txt` |
| 5 | `python structure.py models/Qwen3-0.6B/model.safetensors --out results/structure`; `python structure_summary.py`; `python validate_reorder.py models/Qwen3-0.6B results/structure/ffn_orders.npz` | `results/structure/env.txt` |
| 6 | `python kq_measure.py models/bitnet_b1_58-large-TQ2_0.gguf --out results/ternary/kq_measure_bitnet_TQ2_0.json --verify ...` | `results/ternary/env.txt` |
| 7 | `python ternary_split.py models/bitnet_b1_58-large-TQ2_0.gguf --out results/ternary/split.json --verify ... --mutant`; `python ternary_wholefile.py` | `results/ternary/split_env.txt` |
| zstd | `./zstd_split.sh models/FILE.gguf OFFSET 3 19`; `python zstd_split_table.py` | `results/zstd_split/zstd_split.txt` |
| 9 | `./run_container.sh 64 256` | `results/container/run_B*.log` |

Tests: `python test_q8_measure.py`, `python -m pytest test_structure.py test_ternary_split.py test_gguf_pack.py`;
mutant runners `mutants_kquants.py`, `mutants_ternary.py`, `mutants_gguf_pack.py` (records in `results/`). Method,
accounting and threats to validity: `METHODOLOGY.md`.

Norms: `NORMS.md`; reporting problems: `REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.

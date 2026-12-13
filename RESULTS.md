# Results

## 1. Q8_0: lossless entropy coding with an idx8-style index (2026-09-30)

File: bartowski/Llama-3.2-1B-Instruct-GGUF, `Llama-3.2-1B-Instruct-Q8_0.gguf` (revision and
SHA-256 in `results/model_sha256.txt`), 1,321,083,008 bytes. Layout (measured,
`results/gguf_layout.txt`): 113 Q8_0 tensors, 1,235,746,816 weights, 1,312,980,992 bytes;
the rest (header, 34 F32 tensors: 33 norms and rope_freqs) 8,102,016 bytes.

Script: `q8_measure.py` (CPU, numpy; 78.0 s on the dev box). Data:
`results/q8_measure.json` (per tensor and total), log `results/q8_measure.log`,
conditions `results/q8_measure_env.txt`. Predictions, written first: `PREDICTIONS.md`.

What was coded (one code per tensor): q (the 32 int8 per block) with a Huffman code of
256 symbols; the FP16 scale d with a Huffman code of its 16-bit value, its table counted
(21 bits per distinct value); an idx8-style index over q (64-symbol blocks, 8 bits of
length each, a 32-bit offset per 32 blocks, 64 bits per escape). All measured on the
file's actual values; sizes are exact code lengths, not estimates, but no container
format was written (the file-level size below adds only the unchanged header and F32
tensors).

| Q8_0 data, all 113 tensors (measured) | bits per weight |
|---|---|
| stored (8 q + 0.5 d) | 8.5 |
| q: entropy (per tensor, weighted) | 7.661 |
| q: Huffman | 7.685 |
| index (idx8-style) | 0.141 |
| d: entropy | 0.236 (7.55 bits per scale) |
| d: Huffman, table included | 0.238 (7.61 bits per scale) |
| code tables (q, and the unused high-byte scale code) | 0.0002 |
| **total** | **8.064** (94.87% of stored) |

- Per tensor: q entropy 7.526-7.684 bits (lowest `blk.15.attn_v`), Huffman 0.024 bits
  above entropy (at most 0.028); longest code 11 bits.
- Every one of the 38,617,088 blocks holds a q of +127 or -127.
- Index: 0 escapes; 64-symbol block lengths span at most 165 bits within a tensor (range
  446-621 bits), so the 8-bit field fits everywhere.
- A simpler scale code (Huffman on the high byte, low byte raw) costs 10.26-11.68 bits
  per scale (0.333 bits per weight); the whole-value code is used above.
- Losslessness, checked on the q stream of `blk.0.attn_k` and `blk.15.ffn_down` (17.8 M of
  the 1,236 M weights): the q stream was encoded and every 64-symbol block decoded starting
  from its own offset, equal to the file's q. The offsets are the encoder's cumulative block
  lengths: the index format (8-bit fields, escapes, 32-bit offsets) is counted, not written
  or decoded; the d code is not roundtripped; no container was written. The check caught a real encoder bug on the first run (codes computed
  in uint8, wrapping above 255; log kept in `results/q8_measure_run1_verify_bug.log`);
  sizes did not depend on it (they use code lengths only).

| whole file | bytes | of original |
|---|---|---|
| original | 1,321,083,008 | 100% |
| idx8-style (estimated: coded Q8_0 data measured above + header and F32 unchanged) | 1,253,662,410 | 94.90% |
| zstd -3 (measured, `results/zstd_baseline.txt`) | 1,262,314,147 | 95.55% |
| zstd -19 (measured) | 1,262,113,046 | 95.54% |

Reading: Q8_0 leaves about 5% of redundancy: 0.34 bits per weight in q (8 stored, 7.66
entropy) and 0.26 in the scales (0.5 stored, 0.24 entropy). A per-tensor Huffman code
with an idx8 index captures most of it. ~~0.65 points of the file more than zstd~~
(*corrected 2026-10-28*: the idx8-style row leaves the 7.83 MB header raw and zstd
compresses it; with the header compressed by zstd in both, the gap is 1.35 points at B = 64,
section 8). zstd has no random access; the reason for the idx8 form would be decoding on the
GPU block by block, which is not measured here. The idx8 form's metadata has no index yet
(section 2).

Scope: one model, one quantization type (Q8_0), one quantizer build (bartowski's); CPU
size model and roundtrip, no GPU decoder, no speed.

Tests: `test_q8_measure.py` (5 tests at the time, 12 on 2026-10-28; `python test_q8_measure.py`). Each test was shown to
fail on a mutant: `results/mutants.txt`.

## 2. Q6_K and Q4_K_M: the same coding on k-quants (2026-09-30)

Files: `Llama-3.2-1B-Instruct-Q6_K.gguf` (1,021,800,576 bytes) and
`Llama-3.2-1B-Instruct-Q4_K_M.gguf` (807,694,464 bytes), same repo revision as section 1
(`results/model_sha256.txt`). Layouts: `results/gguf_layout_Q6_K.txt`,
`results/gguf_layout_Q4_K_M.txt`. The Q6_K file: 113 Q6_K tensors. The Q4_K_M file: 96
Q4_K tensors and 17 Q6_K (token_embd, 8 attn_v, 8 ffn_down). In both, header and F32
tensors are 8,102,016 bytes.

Scripts: `kquants.py` splits a block into its fields and packs them back; `kq_measure.py`
codes each field. Data: `results/kq_measure_{Q6_K,Q4_K_M}.json`, logs `.log`, conditions
`results/kq_measure_env.txt`. Predictions, written first: `PREDICTIONS.md` 7-13.

Field extraction checked against ground truth (`results/kquants_check.txt`): on all 226
k-quant tensors of the two files, packing the fields back gives the file's bytes, and the
weights computed from the fields equal those of the `gguf` package's dequantizer (0.19.0,
first 4096 blocks of each tensor, max difference 0). The check flags each of 5 mutants
(`results/kquants_mutants.txt`).

Coding: as in section 1 (per tensor, Huffman for q and for each metadata field with its
table; a field is kept raw where coding does not make it smaller), with the idx8-style
index over q at B = 64 symbols per block (as in idx8) and at B = 256 (one k-quant block).

| bits per weight (measured) | Q6_K (Q6_K file, 113 tensors) | Q4_K (Q4_K_M file, 96 tensors) |
|---|---|---|
| stored | 6.5625 (6 q + 0.5625 metadata) | 4.5 (4 q + 0.5 metadata) |
| q entropy | 5.784 | 3.864 |
| q Huffman | 5.818 | 3.902 |
| metadata: entropy / coded | 0.487 / 0.490 | 0.397 / 0.408 |
| index, B = 64 (0 escapes) | 0.141 | 0.141 |
| index, B = 256 | 0.035 (4 escapes, token_embd) | 0.035 (0 escapes) |
| total, B = 64 | 6.449 (98.27% of stored) | 4.451 (98.90%) |
| total, B = 256 | 6.343 (96.66%) | 4.345 (96.56%) |

- q per tensor: Q6_K entropy 5.704-5.798 bits, Huffman 0.024-0.038 above, longest code 8
  bits; Q4_K entropy 3.844-3.883, Huffman 0.035-0.040 above, longest code 5 bits.
- Metadata: Q6_K int8 scales 7.17-7.64 bits of entropy per scale (of 8), so they save
  0.046 bits per weight; Q4_K 6-bit scales 4.86-5.42 bits and mins 5.16-5.59 bits per
  value (of 6); coding FP16 d and dmin saves 0.035 bits per weight together (stored 0.125,
  coded 0.090).
- 64-symbol block lengths span at most 119 bits within a tensor; 256-symbol blocks at
  most 269 (Q6_K token_embd: 4 escapes), so the 8-bit field fits nearly everywhere.
- Losslessness: the q stream of blk.0.attn_k and blk.15.ffn_down (Q6_K file), and of
  blk.0.attn_q (Q4_K) and blk.0.ffn_down (Q6_K) in the Q4_K_M file, encoded and decoded
  block by block, each block from its own offset: equal to the file's q (4 of 4). As in
  section 1, the offsets come from the encoder and the metadata codes are not roundtripped.
- Metadata has no index (`kq_measure.py`): a decoder of one block cannot find its coded
  scales. Its cost is not counted (hypothesis: under 0.01-0.02 bits per weight). *Superseded by sections 9-10, which
  index the metadata and measure its cost (noted 2026-12-12, review before publication).*

| whole file | Q6_K | Q4_K_M |
|---|---|---|
| original | 1,021,800,576 (100%) | 807,694,464 (100%) |
| idx8-style, B = 64 (estimated: coded data + header and F32 unchanged) | 1,004,237,092 (98.28%) | 796,259,035 (98.58%) |
| idx8-style, B = 256 (same) | 987,945,540 (96.69%) | 779,967,483 (96.57%) |
| zstd -3 (measured, `results/zstd_baseline_k.txt`) | 1,015,679,070 (99.40%) | 790,922,168 (97.92%) |
| zstd -19 (measured) | 1,010,670,222 (98.91%) | 788,851,384 (97.67%) |

Reading: the lower the bit width, the less is left. q is close to uniform over its levels
(0.22 bits under 6, 0.14 under 4), the scales are nearly full-entropy, and the idx8 index
at B = 64 takes most of what remains: 1.1-1.7% of the data. A block of 256 symbols (one
k-quant block; its metadata could sit with it, not built) brings it to about 3.4%.
~~zstd, byte-oriented, gets 0.6% (Q6_K file) and 2.1% (Q4_K_M) at -3: less than the per-tensor
code on Q6_K, whose 6-bit values straddle bytes, and more than the B = 64 index on Q4_K_M,
whose 4-bit pairs are whole bytes.~~ *Corrected 2026-10-28 (section 8):* most of zstd's gain
on these files is the header (on the tensor data alone zstd -3 leaves 99.95% of Q6_K's and
98.67% of Q4_K_M's), and with the header treated alike the per-tensor code is smaller than
zstd -3 and -19 on both files at every index size, B = 64 included; the byte-alignment
reading is withdrawn.

Scope: one model, one quantizer build (bartowski's), Q6_K and Q4_K only; CPU size model
and roundtrip; no GPU decoder, no speed.

## 3. IQ4_XS: the same coding on an i-quant (2026-09-30)

File: `Llama-3.2-1B-Instruct-IQ4_XS.gguf` (743,141,504 bytes), same repo revision
(`results/model_sha256.txt`), quantized with an importance matrix. Layout
(`results/gguf_layout_IQ4_XS.txt`): 96 IQ4_XS tensors (956,301,312 weights, 4.25 bits per
weight), token_embd in Q6_K, the 16 attn_v in Q5_K; header and F32 8,102,016 bytes.
IQ4_XS: per 256 weights, 256 4-bit indices into a fixed table of 16 non-uniform levels, a
6-bit scale per 32 weights, one FP16 d.

Field extraction checked as in section 2 (`results/kquants_check.txt`: all 113 quantized
tensors repack to the file's bytes, dequant equal to the `gguf` package's); the check
flags each of 9 mutants, 4 of them on the IQ4_XS and Q5_K code
(`results/kquants_mutants.txt`). Data: `results/kq_measure_IQ4_XS.json`, `.log`,
conditions `results/kq_measure_IQ4_XS_env.txt`. Predictions: `PREDICTIONS.md` 14-18.

| bits per weight (measured) | IQ4_XS (96 tensors) | Q5_K (16 attn_v) | Q6_K (token_embd) |
|---|---|---|---|
| stored | 4.25 | 5.5 | 6.5625 |
| q entropy / Huffman | 3.904 / 3.953 | 4.850 / 4.888 | 5.772 / 5.804 |
| metadata: stored / coded | 0.25 / 0.194 | 0.5 / 0.435 | 0.5625 / 0.491 |
| total, index every 64 | 4.288 (100.90% of stored) | 5.463 | 6.436 |
| total, index every 256 | 4.183 (98.42%) | 5.357 | 6.330 |

- IQ4_XS index entropy per tensor 3.846-3.912 bits (of 4), 3.904 weighted, above Q4_K's
  3.864 weighted (the lowest IQ4_XS tensor is below it): the non-uniform levels are used
  more evenly. Huffman 0.035-0.052 above entropy; its
  6-bit scales 4.96-5.55 bits each. 0 escapes at 64 and 256.
- Losslessness: q of blk.0.attn_q and blk.15.ffn_down (IQ4_XS) and blk.0.attn_v (Q5_K),
  encoded and decoded block by block from the encoder's offsets: equal to the file's (3 of
  3); metadata not roundtripped, as in section 2.

| whole file | bytes | of original |
|---|---|---|
| original | 743,141,504 | 100% |
| idx8-style, index every 64 (estimated: coded data + header and F32) | 743,454,949 | 100.04% |
| idx8-style, index every 256 (same) | 727,163,397 | 97.85% |
| zstd -3 (measured, `results/zstd_baseline_iq4xs.txt`) | 732,452,633 | 98.56% |
| zstd -19 (measured) | 728,902,422 | 98.08% |

Reading: on the IQ4_XS tensors, the idx8 index every 64 symbols costs more than the
coding saves (the file gets 0.04% larger); with an index every 256 the file is 2.15%
smaller. At B = 256 the gain is 8.05 MB from the IQ4_XS tensors, 7.63 MB from the Q6_K
token_embd (29% of the bytes) and 0.30 MB from the Q5_K tensors (`results/kq_measure_IQ4_XS.json`;
*corrected 2026-10-28*, first written "most of the file's gain comes from its Q6_K token_embd",
true only at B = 64, where the IQ4_XS tensors lose 4.56 MB). Against zstd with the header treated
alike: section 8 (at B = 64 zstd is smaller; ~~0.71 points~~ (corrected 2026-10-28, review E1: the header was left raw) at B = 256 the idx8 form is 1.64
points smaller than zstd -3 and 1.06 than -19).

Scope: one model, one quantizer build; CPU size model and roundtrip, no GPU decoder.

## 4. Index block size: 64 to 2048 symbols, all four files (2026-09-30)

Same coding as sections 1-3 (all four files now through `kq_measure.py`; Q8_0 added to
`kquants.py`, checked like the others: `results/kquants_check.txt`, 4 of 4 files). The
index over q is measured for B = 64, 256, 512, 1024 and 2048 symbols per block, in two
forms, each with a 32-bit offset per 32 blocks: idx8's 8-bit length field (escapes at 64
bits), and the fewest bits per block that fit every block of the tensor ("fixed width").
Totals use the smaller of the two per tensor. Data: `results/blocks/kq_measure_*.json`,
table `results/blocks/table.txt` (`python blocks_table.py`), conditions
`results/blocks_env.txt`. Predictions: `PREDICTIONS.md` 19-22.

Whole file, estimated (measured coded data + unchanged header and F32 tensors):

| B | Q8_0 | Q6_K | Q4_K_M | IQ4_XS |
|---|---|---|---|---|
| 64 | 94.71% | 98.04% | 98.26% | 99.59% |
| 256 | 93.66% | 96.68% | 96.55% | 97.83% |
| 512 | 93.48% | 96.44% | 96.24% | 97.49% |
| 1024 | 93.37% | 96.31% | 96.07% | 97.32% |
| 2048 | 93.32% | 96.24% | 95.99% | 97.23% |
| zstd -3 (measured, zstd 1.5.5) | 95.55% | 99.40% | 97.92% | 98.56% |

The rows above leave the header raw and zstd compresses it, so they are not like with like;
section 8 compares the two with the header compressed by zstd in both (added 2026-10-28).

Index cost, bits per weight (measured; same for all four files within 0.001 unless noted):

| B | 8-bit field | tensors with escapes (Q8_0 / Q6_K / Q4_K_M / IQ4_XS, of 113) | fixed width | widest field |
|---|---|---|---|---|
| 64 | 0.1406 | 0 / 0 / 0 / 0 | 0.119-0.125 | 7-8 bits |
| 256 | 0.0352 | 29 / 1 / 1 / 1 | 0.035-0.037 | 9 |
| 512 | 0.040-0.079 | 89 / 53 / 18 / 22 | 0.018-0.019 | 9-10 |
| 1024 | 0.025-0.063 | 113 / 94 / 61 / 69 | 0.010-0.011 | 10 |
| 2048 | 0.015-0.034 | 113 / 113 / 95 / 99 | 0.005-0.006 | 11 |

- Beyond 256 symbols, block lengths within a tensor span more than 255 bits (up to 1792
  at 2048 in Q8_0), so idx8's 8-bit field escapes often and costs more than a wider
  field; with the fixed width the index keeps falling, about 11 / B bits per weight.
- From 256 to 2048 the files get 0.34 (Q8_0) to 0.60 (IQ4_XS) points smaller. Most of
  the gain from larger blocks is already taken at 256.
- Not measured, and the cost of large blocks: a decoder decodes a block serially, so B =
  2048 means 2048 symbols per thread and 8 to 32 times fewer blocks to spread over a GPU
  than at 256 or 64.
- Changes against sections 1-3: the whole-file totals are 0.18 (Q8_0) to 0.45 (IQ4_XS)
  points lower at B = 64 and 0.002-0.022 points lower at B = 256, from taking the smaller of
  the two indexes (*corrected 2026-10-28; first written as "0.02-0.2 points"*). Q8_0 with idx8's index at B = 64: 8.0634
  bits per weight (section 1: 8.0635).
- A summary bug on the first run of this section (each tensor's index cost counted again
  as metadata, about +0.19 bits per weight) was caught by the disagreement with sections
  1-3; fixed, tested, rerun. The wrong table is kept in
  `results/blocks/table_WRONG_summary_bug.txt`.

## 5. Spatial structure and neuron reordering in BF16 weights (2026-09-30)

Two questions: step 1 of the Gaussian-splat idea (`IDEAS.md`): is there anything smooth
in a weight matrix for blobs to fit? And can reordering neurons, which leaves the model's
function unchanged, help lossless BF16 compression (DF11, idx8)?

Model: Qwen/Qwen3-0.6B at c1899de (one of idx8's models; `model.safetensors` SHA-256 in
`results/structure/env.txt`), BF16, 198 matrices (7 per layer x 28, the embedding, and
an `lm_head.weight` that is a byte-identical copy of the embedding, 311 MB of the 1.5 GB
file: `results/structure/lm_head_duplicate.txt`). Script `structure.py` (tests
`test_structure.py`, 8 mutants caught: `results/structure/mutants.txt`); data
`results/structure/structure.json`, summary `results/structure/summary.txt`
(`python structure_summary.py`). Predictions: `PREDICTIONS.md` 23-28.

As stored (measured, 198 matrices; median, range):

| measure | value | reference |
|---|---|---|
| correlation of horizontally adjacent weights | -0.0001 (-0.004 to +0.005) | smooth image: near 1 |
| correlation of vertically adjacent weights | +0.0002 (-0.006 to +0.121) | |
| energy in the low-frequency quarter (2D Fourier) | 24.94% (24.66-28.16%) | white noise: 25% |
| energy in the largest 10% / 25% of singular values | 32.5% / 60.5% | Gaussian noise, depends on shape: 21.1% / 45.6% (3072 x 1024) to 31.2% / 62.3% (1024 x 1024), measured, `summary.txt` |
| exponent entropy H(e) | 2.634 bits (2.573-2.872) | |
| H(e) - H(e given left neighbour) | 0.0046 bits (0.0003-0.0606) | |
| H(e) - H(e given upper neighbour) | 0.0028 bits (0.0002-0.0231) | |

- The only matrix with any neighbour correlation is the embedding (and its copy):
  vertically adjacent rows, that is tokens with adjacent ids, correlate at 0.12, and
  its low-frequency share is 28.2%. Every other matrix is indistinguishable from noise
  on both measures.
- The largest exponent context gain as stored is in q_proj along its rows (median 0.026
  bits per weight, at most 0.061) and k_proj (0.013): at most 0.4% of 16 bits.
- Low rank, against Gaussian noise of the same shape (largest 25% of singular values,
  median): k_proj 0.787 (noise 0.623), q_proj 0.720 (0.507), FFN 0.515-0.549 (0.456).
  The weights are somewhat more concentrated than noise, far from low rank.

Reordered FFN neurons (per layer, greedy chain on the cosine similarity of gate row, up
row and down column; the same order on all three):

| 28 layers, median (range) | gate rows | up rows | down columns |
|---|---|---|---|
| correlation along the reordered axis | 0.152 (0.085-0.180) | 0.060 (0.022-0.117) | 0.104 (0.051-0.132) |
| low-frequency energy | 29.3% (27.5-30.1%) | 26.8% (25.6-28.5%) | 28.2% (26.5-28.9%) |
| H(e) - H(e given neighbour along the axis) | 0.0058 bits (max 0.0134) | 0.0025 (max 0.0079) | 0.0053 (max 0.0076) |

Adjacent neurons' mean cosine similarity: 0.0039 before, 0.109 after (median of layers).

Validity (`validate_reorder.py`, torch 2.14.0 CPU, transformers 5.17.0; output
`results/structure/validate_reorder.txt`): structure.py's reader gives values equal to
torch's for three tensors; the reordered model generates the same 20 greedy tokens as the
original from one prompt (`validate_reorder.py`), largest logit difference 0.29 (BF16 on CPU; the reordered sum in down_proj
rounds differently); undoing the order gives the same tokens again; a broken order (gate
reordered alone) changes the tokens (largest logit difference 25.3).

Reading:
- Splats (step 1): as stored, the matrices are noise to a spatial method: 25% of energy
  at low frequency, as for white noise. Reordering neurons makes the gate matrix only
  slightly smooth (29% against 25%; a natural image has most of its energy there). A
  blob-based fit has almost nothing to capture; what structure exists is a modest
  concentration in rank (q_proj, k_proj; compared with noise of the same shape). Step 2 is not warranted on
  this evidence.
- Lossless BF16: DF11's and idx8's codes count symbols per tensor regardless of
  position, so reordering does not change their code sizes. idx8's index can change: its
  escapes and a fixed-width field depend on the spread of block lengths, which depends on
  order (not measured; with the 8-bit field and no escapes it is unchanged). A coder using the
  neighbour's exponent as context could gain at most 0.013 bits per weight after
  reordering (0.08% of 16 bits); the larger as-stored gain in q_proj (0.026-0.061 bits)
  needs no reordering.

Scope: one model (0.6 B parameters), FFN neurons only (attention heads and the hidden
dimension were not reordered), one reordering method; CPU.

## 6. A ternary model: bitnet_b1_58-large, TQ2_0 (2026-10-01)

File: gianni-cor/bitnet_b1_58-large-TQ2_0 at e3131d7 (`results/model_sha256.txt`), a
TQ2_0 conversion of 1bitLLM/bitnet_b1_58-large (an open reproduction of BitNet b1.58,
about 0.7 B parameters), 217,082,208 bytes. Layout (`results/gguf_layout_bitnet_TQ2_0.txt`):
168 TQ2_0 tensors (679,477,248 weights, 175,177,728 bytes), token_embd in Q6_K (49.2 M
weights, 40,322,520 bytes), 97 F32. TQ2_0: per 256 weights, 2-bit codes 0, 1, 2 for -1,
0, +1 and one FP16 scale; 2.0625 bits per weight. llama.cpp's denser TQ1_0: 1.6875.
Chosen as the smallest trained ternary language model found in a llama.cpp type that
the `gguf` package can decode. Microsoft's bitnet-embedding-270m was also considered and
set aside as an embedding model in BitNet.cpp's own i2_s format (from its model page; the
page was not recorded).

Field extraction checked as before (`results/kquants_check.txt`: all 169 quantized
tensors repack to the file's bytes, dequant equal to the `gguf` package's; 12 mutants of the
unpacking code, 2 of them on TQ2_0, all flagged: `results/kquants_mutants.txt`). Coding: the
trits in groups of 5 (243 symbols, base 3; a tensor's last group padded with zeros, at
most 4 trits) with a Huffman code per tensor; the index over the groups (a block of B
groups is 5B weights; a tensor's short last block gets its own 32-bit offset); the scale
as a field (a constant field is stored once). Data: `results/ternary/`. Predictions:
`PREDICTIONS.md` 29-35.

| TQ2_0 tensors, bits per weight (measured) | value |
|---|---|
| stored (TQ2_0) | 2.0625 |
| shares of -1 / 0 / +1 | 0.3165 / 0.3664 / 0.3171 |
| trit entropy | 1.5778 (log2 3 = 1.585) |
| Huffman on single trits | 1.6336 |
| entropy of 5-trit groups, per weight | 1.5753 |
| Huffman on 5-trit groups | 1.5794 |
| scale (one value per tensor; two in some) | 0.0004 |
| index, 64 groups per block (idx8 field / fixed width) | 0.0355 / 0.0192 |
| index, 2048 groups per block | 0.0022 / 0.0009 |
| **total, 64 groups** | **1.5990** (77.53% of TQ2_0, 94.75% of TQ1_0) |
| **total, 2048 groups** | **1.5807** (76.64% of TQ2_0, 93.67% of TQ1_0) |

- The three values are close to equally likely, so the entropy is within 0.0072 bits of
  the ternary maximum; neighbouring trits are nearly independent (groups of 5 gain 0.0025
  bits per weight over single trits).
- Per tensor the share of zeros is 0.33-0.51: attn_q and attn_k have the most (up to
  0.515, entropy down to 1.484), and their zeros are uneven across blocks, so idx8's
  8-bit field escapes in 24 of them (77,728 escapes at 64 groups). The fixed-width field
  (9 bits there) costs less.
- Losslessness: 3 tensors (blk.0.attn_q, blk.0.ffn_down, blk.23.ffn_up) encoded in
  5-trit groups and decoded block by block from the encoder's offsets: equal. The scale
  field and the index format are not roundtripped.

| whole file | bytes | of original |
|---|---|---|
| original (TQ2_0) | 217,082,208 | 100% |
| coded, 64 groups per block (estimated: coded data + header and F32 unchanged) | 176,820,737 | 81.45% |
| coded, 2048 groups per block (same) | 174,533,693 | 80.40% |
| zstd -3 (measured, `results/ternary/zstd_baseline.txt`) | 180,818,913 | 83.30% |
| zstd -19 (measured) | 180,446,485 | 83.12% |

Reading: TQ2_0 spends 2 bits on a value worth 1.58, so the coding takes 23% off the
ternary tensors and 18.6-19.6% off the file (the Q6_K embedding, 18.6% of the file,
gains 2.2% at 64 groups and 4.0% at 2048). Against TQ1_0, which already packs 5 trits per byte, the gain is
5-6%. zstd gets 16.7-16.9% of the whole file (with the header treated alike the coded form is
1.9-3.0 points smaller than zstd: section 8). The lower bound of an order-0 code of these trits is their entropy, 1.5778 bits, 0.0072
under log2 3 = 1.585 (the cost of a dense packing): ternary weights leave almost nothing beyond
a dense packing.

Scope: one model, one conversion; CPU size model and roundtrip, no GPU decoder.

## 7. The ternary model as a zero mask plus a sign stream (2026-10-22)

The idea of `IDEAS.md` (2026-10-22), tested on the same file as section 6 (`results/model_sha256.txt`)
with `ternary_split.py`; data `results/ternary/split.json`, log `split.log`, conditions
`split_env.txt`; unit tests `test_ternary_split.py` (roundtrip on random trits, a flipped sign
bit detected, sizes by hand; from 2026-10-28 also entropies, byte codes and the coded-both summary
by hand, after a review found 5 of 6 mutants surviving: `mutants_ternary.py`, record
`results/ternary/mutants.txt`, 6 of 6 caught). The 168 TQ2_0 tensors (679,477,248 weights) are coded as one mask
bit per weight, one sign bit per non-zero packed densely, and per block of B weights a sign
offset (relative within a superblock of 32 blocks, bit_length(32 B) bits, plus one 32-bit
absolute offset per superblock). A block then decodes from its offset alone, with no code table.
On top of that, the mask bytes and the sign bytes get the per-tensor Huffman code and the idx8
index of section 6 ("idx8 on each file"). Roundtrip: blk.0.attn_q, blk.0.ffn_down, blk.23.ffn_up
encoded and every 256-weight block decoded from its own absolute sign offset (computed by the
encoder; the relative offsets that are counted are not written): equal; with one sign bit of
the stream flipped, the check fails (mutant, `split.log`). The "both streams coded" variant is
counted, not encoded or decoded.

| TQ2_0 tensors, bits per weight (measured) | value |
|---|---|
| stored (TQ2_0) | 2.0625 |
| share of zeros (per tensor 0.3303 to 0.5150) | 0.3664 |
| trit entropy | 1.5778 |
| mask + packed signs, no offsets (= 2 - p0) | 1.6336 |
| + offsets per 256 weights (14 + 32/32 bits) | 1.6922 |
| + offsets per 1024 weights (16 + 32/32 bits) | 1.6502 |
| mask bytes: entropy / Huffman with table, per mask bit | 0.9404 / 0.9456 |
| mask bytes Huffman + best index per 32 / 64 / 256 bytes, per mask bit | 0.9774 / 0.9632 / 0.9507 |
| sign bytes: entropy / Huffman with table, per sign | 0.9999 / 1.0005 |
| both streams coded (raw when smaller) + index per 64 / 256 mask bytes (512 / 2048 weights) + sign offsets per 1024 weights | 1.6134 / 1.6009 |
| section 6, 5-trit Huffman + index per 64 / 256 / 512 / 2048 groups (320 / 1,280 / 2,560 / 10,240 weights) | 1.5990 / 1.5858 / 1.5830 / 1.5807 |

The coded-both rows add sign offsets per 1024 weights to mask blocks of 512 or 2048 weights.
At 64 mask bytes (512 weights), half the mask blocks start inside a sign-offset block, so the
scheme as counted cannot decode such a block from offsets alone (it needs the popcount of the
preceding 512 mask bits); at 256 mask bytes every mask block starts on a sign offset.

| whole file (estimated: coded TQ2_0 tensors + token_embd, F32 and header unchanged; `results/ternary/wholefile.txt`, `python ternary_wholefile.py`) | bytes | of original |
|---|---|---|
| mask + signs + offsets per 256 | 185,629,185 | 85.51% |
| mask + signs + offsets per 1024 | 182,062,593 | 83.87% |
| both streams coded, index per 64 / 256 mask bytes | 178,938,507 / 177,876,845 | 82.43% / 81.94% |
| section 6 code on the same tensors, 64 / 2048 groups | 177,713,779 / 176,158,775 | 81.86% / 81.15% |

*Corrected 2026-10-28 (review E2):* the section 6 row first read 176,820,737 / 174,533,693
(81.45% / 80.40%), which also codes the Q6_K token_embd, while the split rows leave it raw; the
both-coded row read 178,938,506 (floor instead of ceil).

- Splitting creates nothing to remove: the two streams coded reach 1.6009 (2048-weight mask
  blocks) to 1.6134 (512), the same region as the 5-trit code and above it at every block size
  measured (5-trit code: 1.5830 at 2,560 weights, 1.5990 at 320). The lower bound of an order-0
  code of single trits is the trit entropy (1.5778); for 5-trit groups it is their entropy
  (1.5753).
- The sign stream is incompressible (1.0005 bits per sign with the table; 0.9999 entropy).
- The mask is the only compressible stream and gives 0.05-0.06 bits per weight: its entropy
  is 0.9404 per mask bit here because zeros are 0.37 of the weights, not more.
- What the split does give: a fixed-width, table-free code at 2 - p0 bits per weight plus
  offsets, decodable in one pass (sign position = popcount of the mask bits before the weight),
  that is 0.792 of TQ2_0 without offsets, 0.800 (offsets per 1024) to 0.820 (per 256) with
  them, and 0.978 (per 1024) to 1.003 (per 256, slightly larger than TQ1_0's 1.6875); the six
  attn_q / attn_k tensors with p0 = 0.48-0.52 sit within 0.00081 bits of their entropy before
  offsets.
- Hypothesis, not measured: the "idx8 on the mask file" step only pays for ternary models with
  a far larger share of zeros (the gap 1 - Hb(p0) is 0.085 at p0 = 0.33, 0 at 0.5, 0.53 at 0.9).
  The share of zeros of larger trained ternary models (BitNet b1.58-2B-4T, Falcon-E) is the
  open question. *Answered in section 24: 0.297-0.422 (noted 2026-12-12, review before publication).*

Predictions of `IDEAS.md` (written 2026-10-22 before the run, commit 8514c06): P1 (16-bit offset
per 256, as written: 1.6961 measured, predicted 1.696 ± 0.002) held; P2 (0.95-0.99 per mask bit
at 64-byte blocks: 0.9632; full scheme 1.60-1.63 and not below the 5-trit code: 1.6134) held;
P3 (signs at or above 1.000: 1.0005) held; P4 (p0 near 0.5 within 0.01 of entropy: 0.0008) held.

*Note 2026-10-28 (review M4):* only P2 tested something not already known. P1's "measured" 1.6961
is the formula of the prediction (2 - p0 + 16/256) evaluated on the counts; P3's sign entropy and
P4's gap follow from the per-tensor counts already in `kq_measure_bitnet_TQ2_0.json`. They held
as arithmetic checks, not as tests.

Scope: one model, one conversion; CPU, 31 s; size model and roundtrip, no decoder kernel.

## 8. zstd like with like: header compressed in both (2026-10-28)

Why: the whole-file rows of sections 1-4 and 6 add the GGUF header (tokenizer and metadata,
7,831,552 bytes up to the data offset in the Llama files, 740,224 in the ternary one) uncompressed
to the coded tensors, while zstd compresses the whole file, header included (review
`REVIEW_2026-10-28.md`, E1). Measured: zstd 1.5.7, `-T0`, on the header alone, on the tensor data
alone and on the whole file (`zstd_split.sh`; `results/zstd_split/zstd_split.txt`, conditions on its
first line; the five files checked against `results/model_sha256.txt`, `sha256_check.txt`).
Estimated: the idx8-style file with its header replaced by the header's zstd size at the same level
(`python zstd_split_table.py`, `results/zstd_split/table.txt`; F32 tensors stay raw; index = the
better of the two per tensor, as in section 4; the ternary rows code all 169 tensors, as in section 6).

| file | zstd -3 whole | idx8-style, B = 64 | B = 256 | B = 2048 | zstd -19 whole | idx8-style, B = 64 (header -19) | B = 256 | B = 2048 |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | 95.63% | 94.29% | 93.24% | 92.89% | 95.55% | 94.24% | 93.19% | 92.85% |
| Q6_K | 99.40% | 97.49% | 96.13% | 95.69% | 98.93% | 97.43% | 96.08% | 95.63% |
| Q4_K_M | 97.99% | 97.56% | 95.86% | 95.29% | 97.67% | 97.49% | 95.79% | 95.22% |
| IQ4_XS | 98.71% | 98.83% | 97.07% | 96.47% | 98.05% | 98.76% | 96.99% | 96.40% |
| bitnet TQ2_0 | 83.14% | 81.22% | 80.45% | 80.17% | 83.15% | 81.19% | 80.42% | 80.13% |

Tensor data alone (bytes after the data offset), % of the data: zstd -3 leaves 96.03% (Q8_0),
99.95% (Q6_K), 98.67% (Q4_K_M), 99.47% (IQ4_XS), 83.33% (TQ2_0); zstd -19 96.00%, 99.52%, 98.42%,
98.89%, 83.46%; the coded tensors (B = 256) 93.62%, 96.66%, 96.52%, 97.80%, 80.62%.

- The header compresses to 2.19 MB at -3 and 1.64 MB at -19 (from 7.83 MB): 0.43 (Q8_0) to 0.76
  (IQ4_XS) points of the file at -3, as the review estimated.
- With the header alike, the per-tensor code is smaller than zstd -3 and -19 at every index size in
  every file except IQ4_XS at B = 64, where the index costs more than the coding saves (0.12 points
  larger than zstd -3, 0.71 than -19).
- Q4_K_M at B = 64: 97.56% against zstd -3's 97.99% (0.42 points smaller), and 0.18 points smaller
  than -19. Section 2's reading (zstd beats the B = 64 index there) is reversed, as the review
  estimated (97.56% against 97.92% with zstd 1.5.5).
- zstd 1.5.7 and the 1.5.5 of sections 1-4 differ on the same whole files: Q8_0 -3 1,263,373,845
  against 1,262,314,147 bytes (+0.08 points), Q4_K_M -3 97.99% against 97.92%, ternary -3 83.14%
  against 83.30%. Only this section's numbers (one version) are compared with each other.

Not done: `--long`, `--ultra -22`, xz/lzma, and a format-aware general-purpose baseline (zstd per
tensor, or on de-interleaved q and metadata streams); part of the per-tensor code's lead may come from
separating the fields rather than from the code (hypothesis). The idx8 form still has no metadata index
(section 2).

## 9. A real Q8_0 container, written and decoded (2026-10-28)

Question: do the code lengths of sections 1, 4 and 8 add up to a file that exists and decodes? Predictions
C1-C7, written before the code (`PREDICTIONS.md`, commit 465fdfe). Code: `gguf_pack.py` (format in its
docstring), tests `test_gguf_pack.py` (14, including a whole-file roundtrip of a synthetic GGUF at B = 64,
256 and 1000), mutants `mutants_gguf_pack.py` (7 of 7 caught, `results/container/mutants.txt`); runs
`./run_container.sh 64 256`; data `results/container/` (its README lists the files). CPU only: Intel
Core i5-3470T, 4 threads, 7,215 MiB RAM, Python 3.14.4, numpy 2.3.5.

What the file holds: the header compressed with zstd level 3 (Python's `compression.zstd`, libzstd
1.5.7); per Q8_0 tensor, q coded with its canonical Huffman code and indexed every B symbols (fixed width
or idx8's field, the smaller), and d coded with a Huffman code of its 16-bit value and indexed every 64
values (2,048 weights); the F32 tensors and padding raw. The decoder reads only the file and finds each
block from the written index.

| measured | B = 64 | B = 256 |
|---|---|---|
| written file, bytes | 1,246,313,915 | 1,232,429,216 |
| of the original (1,321,083,008) | 94.3403% | 93.2893% |
| section 8 estimate | 94.2865% | 93.2354% |
| written - estimate | 711,555 B (0.0539 points) | 711,958 B (0.0539 points) |
| decoded file | SHA-256 equal to the original, `cmp` identical | same |
| pack: wall / user time, peak RSS | 252 s / 216 s, 5.39 GB | 633 s / 216 s, 5.78 GB |
| unpack: wall time, peak RSS | 108 s, 3.42 GB | 98 s, 3.37 GB |

Part by part (`results/container/compare_Q8_0_B*.txt`):
- The q and d streams have exactly the size model's Huffman bits (difference 0 bits in every tensor;
  longest codes 11 and 23 bits, under the 24-bit cap).
- The q index is 611 bytes (B = 64) and 1,013 bytes (B = 256) larger than the model's: the per-tensor
  form byte, shortest length and escape count, and byte padding.
- The difference to the estimate is almost all the d index, which the model did not count: 707,310 bytes,
  0.0046 bits per weight. With it the metadata can be found from a block's position, so the file decodes
  by random access (the q index gives the q stream, the d index the scales).
- The header compresses to 2,194,647 bytes with the library against 2,194,888 with the zstd command line.

Reading: the estimate of sections 1, 4 and 8 was right to 0.054 points for this file; what it left out
(the metadata index, container fields) costs 0.71 MB. Against zstd on the whole file (section 8, same
libzstd version): 1.29 points smaller than zstd -3 at B = 64 and 2.34 at B = 256 (zstd -19: 1.21 and 2.26).
The pack's wall time at B = 256 is 2.9 times its user time: the machine was near its memory limit (peak
5.78 of 7.2 GB); not investigated.

Scope: one file (Q8_0), one machine, CPU numpy code; no GPU decoder, no k-quant or ternary container yet.

*Note 2026-10-29:* `gguf_pack.py` and `run_container.sh` now hold the generic format GQZ2 (section 10);
the GQZ1 code of this section is at commit d4256c5. The k-quant and ternary containers are in section 10.

## 10. The container for every format (2026-10-29)

Predictions D1-D7, written before the code (`PREDICTIONS.md`, commit ef69d56). `gguf_pack.py` made
generic (format GQZ2) over `kquants.py`'s fields: q coded as in sections 4 and 6 (TQ2_0 in 5-trit groups)
with its index every B symbols; each metadata field coded with its own index every 64 values when that,
with its table, is smaller than the field at its stored width, stored once when constant, else raw (a raw
field needs no index). A short last block of a stream is left out of the index fields and gets its own
u32 offset, as in `kq_measure.py`. Tests `test_gguf_pack.py` (32: every type with coded, raw and constant
metadata; a synthetic GGUF with one tensor of each type at B = 64, 256, 1000); mutants
`mutants_gguf_pack.py`, 10 of 10 caught (`results/container/mutants_gqz2.txt`). Runs `./run_container.sh
STEM 64 256` on each file; same machine as section 9. Table: `python container_table.py`,
`results/container/table.txt`; parts: `results/container/compare_*_B*.txt`.

| file | B = 64 written | B = 256 written | estimate (section 8), 64 / 256 | zstd -3 / -19 (whole file) |
|---|---|---|---|---|
| Q8_0 | 94.3403% | 93.2893% | 94.2865% / 93.2354% | 95.63% / 95.55% |
| Q6_K | 97.6306% | 96.2749% | 97.4891% / 96.1333% | 99.40% / 98.93% |
| Q4_K_M | 97.7479% | 96.0408% | 97.5637% / 95.8566% | 97.99% / 97.67% |
| IQ4_XS | 98.9555% | 97.1925% | 98.8321% / 97.0691% | 98.71% / 98.05% |
| bitnet TQ2_0 | 81.2530% | 80.4825% | 81.2240% / 80.4536% | 83.14% / 83.15% |

All ten written files decode back to the original byte for byte (SHA-256 equal, `cmp` identical).
Measured, per part:
- The q streams and every coded metadata stream have exactly the size model's Huffman bits (0 bits
  difference in every tensor and field).
- The q index is within 8,436 bits per file of the model's (form byte, shortest length, escape count,
  byte padding).
- The difference to the estimate is the metadata index, which the model did not count: 0.133 (TQ2_0) to
  0.140 bits per indexed value; per weight 0.0006 (TQ2_0), 0.0046 (Q8_0), 0.0059 (IQ4_XS), 0.0093
  (Q6_K), 0.0096 (Q4_K_M). Written minus estimate: 0.029 (TQ2_0) to 0.184 (Q4_K_M) points.
- Metadata fields: Q6_K 215 coded, 11 raw; Q4_K_M 376 coded, 42 raw; IQ4_XS 229 coded, 29 raw; TQ2_0
  30 coded, 140 constant (its scales); Q8_0 all 113 coded.
- Pack 33-255 s, unpack 21-106 s; peak RSS 0.62-2.68 GB pack, 0.21-1.14 GB unpack.
- Q8_0 in GQZ2 is 226 bytes larger than in GQZ1 (section 9): the per-field mode bytes and the d table's
  count.

Reading: the estimates of sections 4, 6 and 8 hold for every file to within 0.19 points; the real cost they
left out is the metadata index, largest where metadata is densest (Q4_K's scales and mins every 32
weights). Against zstd on the whole file: smaller than zstd -3 and -19 at B = 256 in every file (by 0.86
points, IQ4_XS against -19, to 3.13, Q6_K against -3); at B = 64 IQ4_XS is larger than both, and Q4_K_M is
0.24 points under zstd -3 but 0.08 points over zstd -19 (97.7479% against 97.6728%).

Failures kept (`results/container/README.md`): the first TQ2_0 run included each stream's short last block
in the index fields, which set the shortest length and widened every field (81.5061% instead of 81.2530%,
decoded identical; fixed, with a test and a mutant); the first Q6_K B = 256 and Q8_0 runs stopped with the
disk full (restored copies of earlier runs left on disk), rerun after deleting those copies.

Scope: one model per family, one quantizer build, CPU numpy code, one machine; no GPU decoder.

## 11. A format-aware zstd baseline (2026-10-29)

Question (review 2026-10-28, U2): how much of the containers' lead over whole-file zstd comes from
separating the fields? Predictions Z-P1 to Z-P5 (commit 779e29c), Z3-P1 to Z3-P3 (2987ce5, added after the
first Z1 result) and L-P1, L-P2 (423128d), each before its run. zstd 1.5.7 command line, `-T0`; the header
at the same level, F32 tensors and padding raw, 8 bytes per stream for its length; no random access inside
a stream. Scripts `zstd_fields.py` (Z1: one stream per type and field, tensors concatenated; Z2: one per
tensor and field; one byte per value, two for FP16, TQ2_0 as 5-trit groups), `zstd_ranges.py` (Z3: one
stream per type and byte range of the GGUF block, GGUF's own packing); tests `test_zstd_fields.py`,
`test_zstd_ranges.py` (5 mutants caught, `results/zstd_fields/mutants.txt`). Data `results/zstd_fields/`;
table `python zstd_table.py`, `results/zstd_fields/table.txt`. Measured, % of the original file:

| file | whole -3 / -19 | Z1 -3 / -19 | Z2 -3 / -19 | Z3 -3 / -19 | container B = 256 | same without its indexes |
|---|---|---|---|---|---|---|
| Q8_0 | 95.63 / 95.55 | 93.98 / 93.26 | 93.99 / 93.46 | 93.98 / 93.26 | 93.29 | 92.82 |
| Q6_K | 99.40 / 98.93 | 95.72 / 95.64 | 95.72 / 95.69 | 98.44 / 98.21 | 96.27 | 95.60 |
| Q4_K_M | 97.99 / 97.67 | 98.91 / 95.29 | 98.86 / 95.33 | 96.58 / 96.27 | 96.04 | 95.20 |
| IQ4_XS | 98.71 / 98.05 | 100.13 / 96.44 | 100.08 / 96.51 | 97.25 / 96.98 | 97.19 | 96.36 |
| bitnet TQ2_0 | 83.14 / 83.15 | 80.45 / 80.38 | 80.48 / 80.38 | 80.97 / 80.89 | 80.48 | 80.12 |

- Separating the fields is most of zstd's gap: Z1 at -19 is 1.61 (IQ4_XS) to 3.29 (Q6_K) points under
  whole-file zstd -19.
- zstd per field at -19 is smaller than the B = 256 container (by 0.03 on Q8_0 to 0.75 on Q4_K_M and
  IQ4_XS), but not because it codes better: on q its bits per value equal or exceed the per-tensor Huffman
  code's (Q6_K 5.819 against 5.818; Q4_K 3.908 against 3.902; IQ4_XS 3.960 against 3.953; Q8_0 7.687
  against 7.685), and the container without its indexes is smaller than Z1 at -19 in every file, by 0.04
  (Q6_K) to 0.44 (Q8_0) points (`zstd_vs_container.py`, `results/zstd_fields/zstd_vs_container.txt`).
  What zstd does not pay is the index: random access costs the container 0.36 (TQ2_0) to 0.84 (Q4_K_M)
  points at B = 256.
- One byte per 4-bit value hurts zstd at -3 (Q4_K_M 98.91%, IQ4_XS 100.13%, worse than whole-file zstd);
  at -19 it recovers. GGUF's own packing (Z3) is worse than one byte per value at -19 except on Q8_0, where
  the bytes are the same.
- Hypothesis L (zstd's per-block tables capture local statistics) is refuted: q's order-0 entropy over
  131,072-value chunks is only 0.006-0.021 points of the file under the per-tensor entropy, and above it
  once a table per chunk is counted (`chunk_entropy.py`, `results/zstd_fields/*_chunk_entropy.txt`).
- Run time: up to 28.3 minutes per file for Z1 and Z2 at both levels (IQ4_XS), 4.1 minutes for Z3.

Scope: zstd 1.5.7 at two levels; no `--long`, `--ultra -22` or xz; one model per family.

## 12. A GPU decoder for the container: correctness on a CPU OpenCL device (2026-10-29)

Predictions G-P1 to G-P5 (commit e82cda7, before the code; correctness only, speed predictions per GPU go
before each GPU session). Code: `gpu_kernels.py` (one C source with a few macros, compiled as OpenCL C and
as CUDA/HIP), `gpu_decode.py` (host: OpenCL through pyopencl, or CUDA/HIP through cupy). Kernels: block
starts from the index as written (one work-item per block, sum within its superblock; idx8 field with
escapes, or fixed width; the short last block's u32), Huffman decode per block (a 12-bit window table,
canonical decode above), FP16 rank-to-value map, fixed-width unpack of raw fields, and the repack of each
type's fields into its GGUF block bytes (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, TQ2_0). The host reads headers and
code tables and fills constant fields; index fields, offsets, escapes and streams go to the device as
written. No shared memory and no subgroup operations: the source does not depend on the warp or
wavefront size.

Measured on pocl 3.0 (OpenCL on this machine's CPU, Intel Core i5-3470T, 4 threads), `./run_gpu_decode.sh
pocl` (log `results/gpu_decode/run_pocl.log`, one JSON per run):
- All ten section-10 containers restore to the original files byte for byte (SHA-256, 20 of 20 runs), and
  with `--check-cpu` every tensor equals `gguf_pack.py`'s CPU decode (10 of 10 runs).
- Kernel time per file 1.8-4.4 s; whole restore 5.1-27.5 s wall (host parsing, transfers, writing the
  file); peak RSS 0.31-1.49 GB. These are CPU numbers: they say nothing about a GPU.
- Tests `test_gpu_decode.py` (22: every type with coded, raw and constant metadata at B = 64, 256, 1000;
  both index forms with escapes; codes past the window table; a whole synthetic GGUF); 14 kernel mutants,
  all caught (`mutants_gpu.py`, `results/gpu_decode/mutants.txt`).
- CUDA: the source compiles with NVRTC 12.9 for sm_61, sm_80 and sm_90, 10 kernels
  (`gpu_compile_check.py`, `results/gpu_decode/nvrtc_compile.txt`). The first compile failed: helper
  functions need `__device__` in CUDA (`nvrtc_compile_failed_no_device_annotation.txt`); a `DEV` macro
  fixed it. The cupy backend has not run on a GPU.

Not yet measured: any GPU. The GTX 1050 Ti desktop, the Ryzen laptop (gfx90c) and the Intel HD 500 box were
not reachable on 2026-10-29 (connection timed out; no route; host key changed).

## 13. The GPU decoder on a GTX 1050 Ti, CUDA through cupy (2026-10-30)

Predictions N1-N7 (commit 684c322, before the run). The Windows desktop's WSL2 Ubuntu: GTX 1050 Ti 4 GB
(compute capability 6.1), driver 560.94, PCIe gen 3 x16, cupy 14.2.0 (CUDA runtime 12.9), Python 3.12.3;
code at commit 48b9db1 (`run_gpu_remote.sh`, `TAG=gtx1050ti BACKEND=cupy`). The ten section-10 containers
were copied there and matched their SHA-256 here; each restored file is checked against
`results/model_sha256.txt`. Data: `results/gpu_decode/gtx1050ti/` (log, one JSON per run with the time of
each kernel, pip freeze, a GPU monitor sampled once a second).

- First run of the CUDA dialect on a GPU: the 54 tests pass (`test_gpu_decode.py` with the cupy backend,
  `test_gguf_pack.py`); all ten containers restore byte for byte (20 of 20 runs), and with `--check-cpu`
  every tensor equals the CPU decoder's (10 of 10).

| container | kernel time, B = 64 / 256 | same on pocl (section 12) | GGUF bytes per kernel second, 64 / 256 |
|---|---|---|---|
| Q8_0 | 1.41 / 3.29 s | 4.35 / 3.84 s | 0.94 / 0.40 GB/s |
| Q6_K | 2.64 / 4.43 s | 4.18 / 3.68 s | 0.39 / 0.23 GB/s |
| Q4_K_M | 2.28 / 3.91 s | 3.89 / 3.69 s | 0.35 / 0.21 GB/s |
| IQ4_XS | 2.16 / 3.76 s | 3.93 / 3.56 s | 0.34 / 0.20 GB/s |
| bitnet TQ2_0 | 0.48 / 0.58 s | 1.88 / 1.84 s | 0.45 / 0.38 GB/s |

- At B = 256 the GPU is no faster than pocl on this machine's CPU on the Llama files (pocl / GPU 0.83-1.17);
  at B = 64 it is 1.58-3.08 times faster; on TQ2_0 3.2-3.9 times. The output rate is 0.20-0.94 GB/s, under
  1% of the card's 112 GB/s (specification).
- decode takes 65-91% of the kernel time at B = 256; at B = 64 the repack kernels take as much or more
  (IQ4_XS 44%, Q6_K 59%); on TQ2_0 repack_tq2_0 takes 45-54%.
- Whole restore (host parsing, transfers, writing the file) 2.1-17.8 s wall; peak RSS 0.44-1.13 GB.
- The SM clock moved between 1303 and 1708 MHz during the session (and lower between runs;
  `gpu_monitor_gtx1050ti.csv`), as in earlier sessions on this card; kernel times within a run are at
  whatever clock the driver chose.

Reading (hypothesis, not measured): the kernels are limited by their memory access pattern, not by
arithmetic. Each thread reads its own block's stream byte by byte (five byte loads per symbol) and writes
its symbols with a stride of B values, so a warp's accesses fall in different sectors and are not
combined; at B = 256 each thread's chain is also four times longer. Candidates, untested: 32- or 64-bit
aligned loads into a bit buffer, read-only cached loads, and staging each block's output in shared memory
so the writes are coalesced.

Scope: one GPU, one session, the CUDA path only; the AMD (HIP) and Intel (OpenCL) GPUs are not measured.

## 14. The GPU decoder on an Intel HD Graphics 500, OpenCL (2026-10-30)

Predictions I1-I3 (commit 21c23ef, before the run). The Intel box (Celeron J3455, HD Graphics 500, Gen9,
12 execution units, memory shared with the CPU), Intel compute runtime (NEO) 24.35.030872, OpenCL 3.0,
pyopencl 2026.1.4, Python 3.14.4; code at commit 94b85f5 (`run_gpu_remote.sh`, `TAG=hd500
BACKEND=opencl STEMS=bitnet_b1_58-large-TQ2_0`). The box runs other services with about 1 GB of RAM free, so
only the TQ2_0 containers were run. Data: `results/gpu_decode/hd500/` (device details read right after the
session in `device_info.txt`; no clock monitor on this box).

- Both containers restore byte for byte (4 of 4 runs), and every tensor equals the CPU decoder's (2 of 2).
  The unit tests were not run: the box's environment has no pytest, and it was not changed.
- Kernel time 4.81 s (B = 64) and 5.12 s (B = 256), 0.042-0.045 GB/s of GGUF bytes; repack_tq2_0 takes 3.2 s
  of it (its trit loop: four divisions per weight), decode 0.71-1.08 s. Peak RSS 435-542 MB.
- Against the other devices on the same container (B = 256): GTX 1050 Ti 0.58 s, pocl on the i5-3470T
  1.84 s, HD 500 5.12 s.

Scope: one container type on this GPU (the Llama files need more memory than the box has free); the same
access-pattern hypothesis as section 13 applies, untested.

## 15. Kernels v2: the access-pattern hypothesis tested (2026-10-30)

Predictions V1-V5 (commit e3188b4, before the code). Hypothesis from section 13: the v1 kernels are limited
by their memory access pattern. v2 (`gpu_kernels.py`, commit efd5b49): decode2 reads the stream as aligned
32-bit words into a 64-bit bit buffer and stages each work-group's 64 blocks of output in local memory
(B up to 256), written out coalesced; repack2_* run one work-item per output byte group, so neighbouring
work-items read neighbouring values; TQ2_0's trits from a 243 x 5 digit table. Same containers, same
outputs; `gpu_decode.py --kernels 2`. Tests: `test_gpu_decode.py` over both versions (44); 25 kernel
mutants caught (one equivalent mutant tried and replaced, noted in `mutants_gpu.py`;
`results/gpu_decode/mutants.txt`). NVRTC compiles the 17 kernels for sm_61/80/90.

GTX 1050 Ti, same machine and software as section 13, v1 and v2 alternating within every container and
pass (`run_gpu_remote.sh`, `KERNELS="1 2"`; `results/gpu_decode/gtx1050ti_v2/`): all 40 restores byte for
byte, and every tensor of the 20 check runs equal to the CPU decoder; 76 tests pass there.

| container | kernel time v1 / v2 | v1 / v2 | decode v1 / v2 | repack v1 / v2 | v2 GGUF bytes per kernel second |
|---|---|---|---|---|---|
| Q8_0, B = 64 / 256 | 1.43 / 0.47 s; 3.27 / 0.56 s | 3.1; 5.8 | 2.9; 6.2 | 4.6; 4.2 | 2.84; 2.36 GB/s |
| Q6_K | 2.63 / 0.53; 4.43 / 0.67 | 5.0; 6.6 | 2.4; 4.7 | 35.6; 35.3 | 1.94; 1.53 |
| Q4_K_M | 2.28 / 0.39; 3.90 / 0.51 | 5.8; 7.7 | 3.2; 6.1 | 17.3; 17.2 | 2.05; 1.59 |
| IQ4_XS | 2.15 / 0.48; 3.76 / 0.61 | 4.5; 6.2 | 2.3; 4.7 | 19.1; 19.1 | 1.56; 1.22 |
| bitnet TQ2_0 | 0.48 / 0.11; 0.57 / 0.13 | 4.5; 4.5 | 2.9; 3.2 | 6.6; 6.8 | 2.04; 1.70 |

- The hypothesis holds: with aligned word reads, coalesced writes and coalesced repack reads, the kernels
  take 3.1-7.7 times less time. Decode is now 74-95% of the kernel time.
- On pocl (this machine's CPU, `results/gpu_decode/pocl_v2/`), v2 takes 0.71-1.31 times v1's time, and all
  40 restores are byte for byte: coalescing does not help a CPU.
- v2 still reaches only 1.2-2.8 GB/s, about 1-2.5% of the card's 112 GB/s. Next suspect (hypothesis, not
  measured): occupancy. decode2's 32 KiB local tile per work-group of 64 allows few work-groups per SM, and
  each work-item's symbol chain is serial; smaller tiles, or several work-items per block, would test it.
- SM clock during the session: mostly 1303 and 1708 MHz, as before (`gpu_monitor_gtx1050ti_v2.csv`).

## 16. decode3: the occupancy hypothesis tested (2026-10-31)

Predictions O1-O4 (commit c4c6933, before the code). Hypothesis (section 15): decode2 is limited by
occupancy, its static 32 KiB local tile per work-group of 64 (for any B) allowing at most 3 work-groups per
SM on the GTX 1050 Ti. decode3 (`gpu_kernels.py`, commit 3fa807f) decodes each block in chunks of 64 symbols,
writing every chunk out coalesced before the next: 8 KiB of local memory per work-group for any B, and no
limit on B. Kernels v3 = decode3 + v2's other kernels (`--kernels 3`).

- Kernel attributes recorded by cupy on the GTX 1050 Ti: decode2 32,768 bytes of static shared memory and
  27 registers; decode3 8,192 bytes and 48 registers.
- Correctness: 40 of 40 restores byte for byte in the first A/B session (`results/gpu_decode/gtx1050ti_v3/`,
  98 tests pass there) and 100 of 100 in the repeat session; the 20 check runs equal the CPU decoder.
- Tests found a weakness of their own: on the GPU, two decode3 mutants survived because cupy's memory pool
  handed a new output buffer that still held the right values of an earlier run. Every device buffer is now
  filled with a poison byte (0xA5) first (commit 0cc61ba); one of the two is then caught. 28 of 29 mutants
  are caught on the GPU and on pocl (`results/gpu_decode/gtx1050ti_v3b/mutants_gtx1050ti.txt`,
  `mutants_pocl.txt`). The survivor removes decode3's barrier after each chunk's write-out: a race between
  the work-group's two warps that the tests do not provoke on either device. The barrier stays; that race is
  not covered by a test.
- Timing: single runs per container (first session) were too noisy to decide (v2's times differed from
  section 15's by up to 1.9x). Five rounds, versions alternating (`run_gpu_repeats.sh`, `repeats_table.py`,
  `results/gpu_decode/gtx1050ti_v3b/repeats/table.txt`), medians:

| container | v2 kernel time | v3 kernel time | v2 / v3 total | v2 / v3 decode | v3 GGUF bytes per kernel second |
|---|---|---|---|---|---|
| Q8_0, B = 64 / 256 | 0.501 / 0.641 s | 0.301 / 0.309 s | 1.67 / 2.07 | 1.99 / 2.38 | 4.39 / 4.27 GB/s |
| Q6_K | 0.505 / 0.535 | 0.295 / 0.292 | 1.71 / 1.83 | 1.73 / 2.08 | 3.46 / 3.50 |
| Q4_K_M | 0.423 / 0.600 | 0.296 / 0.324 | 1.43 / 1.85 | 1.63 / 2.18 | 2.72 / 2.49 |
| IQ4_XS | 0.393 / 0.524 | 0.322 / 0.275 | 1.22 / 1.90 | 1.36 / 2.16 | 2.30 / 2.70 |
| bitnet TQ2_0 | 0.110 / 0.159 | 0.105 / 0.119 | 1.04 / 1.34 | 1.46 / 1.75 | 2.06 / 1.83 |

  Within a container and version the slowest of the five rounds took 1.10-1.47 times the fastest (2.62 once,
  TQ2_0 v2 at B = 64); the SM clock moved between 1303 and 1594+ MHz (`gpu_monitor_gtx1050ti_v23.csv`).
- Reading: occupancy was a limit (decode 1.4-2.4 times faster with a quarter of the local memory), not the
  main one: v3 reaches 2.3-4.4 GB/s on the Llama files, 2-4% of the card's 112 GB/s. Next suspect
  (hypothesis): each work-item decodes its block's symbols one after the other, a chain of dependent
  lookups whose latency the GPU can hide only with more independent work per SM.
- From v1 (section 13) to v3, median kernel time per Llama file at B = 256 fell from 3.3-4.4 s to
  0.28-0.32 s.

## 17. Kernels v1-v3 on the Intel HD Graphics 500 (2026-10-31)

Predictions J1-J5 (commit a849355, before the run). Same box and runtime as section 14; code at commit
a849355; pytest 9.2.0 added to the box's Python environment; every run under a 1.5 GB memory cap
(`systemd-run --scope -p MemoryMax=1500M`), after stopping another session to free memory. Data:
`results/gpu_decode/hd500_v123/` (TQ2_0: tests, mutants, timing and check passes, five repeat rounds) and
`results/gpu_decode/hd500_llama/` (Llama-3.2-1B: one timing pass and one check pass per container and
version; `table.txt`).

- Correctness: the 98 tests pass on this device (66 of them the GPU decoder's); 84 of 84 restores byte for
  byte (TQ2_0 42, Llama 42); the 24 check passes that ran equal the CPU decoder. Q8_0's check pass (the
  file in memory twice) was killed by the memory cap at B = 64, so Q8_0 has timing passes only (3 per B).
- Mutants: 28 of 29 caught, the same survivor as on the GTX 1050 Ti and pocl (decode3 without the
  barrier after a chunk's write-out; `mutants_hd500.txt`).
- Timing, TQ2_0, medians of five rounds (`repeats_table_v*.txt`; slowest round within 1.02x of the fastest):

| B | v1 total / decode | v2 total / decode | v3 total / decode | repack_tq2_0 v1 / v2 |
|---|---|---|---|---|
| 64 | 4.561 / 0.615 s | 2.372 / 1.947 | 1.341 / 0.910 | 3.052 / 0.339 |
| 256 | 4.894 / 1.013 | 2.389 / 2.004 | 1.348 / 0.962 | 3.058 / 0.342 |

- Timing, Llama-3.2-1B, single passes (`hd500_llama/table.txt`): v3 total 6.5-7.4 s per file,
  0.11-0.19 GB/s of GGUF bytes; v2 13.1-14.5 s. v1 total 6.3-27.0 s, its repacks dominating except for Q8_0.
  Decode alone: v1 3.0-4.3 s at B = 64 and 5.8-7.3 s at B = 256; decode2 12.5-13.4 s; decode3 5.7-6.2 s
  at either B.
- Reading: on this GPU the decode kernel goes the other way from the GTX 1050 Ti. decode2 (aligned word
  reads, a local tile, coalesced writes) is 2-3x slower than v1's decode; decode3 recovers about half of
  that (2.1x faster than decode2, as occupancy predicts) but is still slower than v1's decode at B = 64
  and equal or faster at B = 256 (TQ2_0 0.96 against 1.01 s, Llama 5.8-6.2 against 5.8-7.3 s). v2's repack kernels gain 9x (TQ2_0) to 39x (Q6_K). So v3 is the fastest version
  overall on every container except Q8_0 at B = 64 (v1 6.3 s, v3 7.4 s), and a v1 decode with v2 repacks
  would be faster still at B = 64 (estimated from the per-kernel times, not run). Hypothesis, untested:
  with memory shared with the CPU through the last-level cache, coalescing gains little here, while the
  local tile and barriers cost more than they save.

Scope: one Intel GPU (Gen9, 12 execution units), one session; Llama timings are single passes (TQ2_0's
rounds varied by under 2%, the GTX 1050 Ti's by up to 47%).

## 18. Other models: Qwen2.5-1.5B, gemma-2-2b, Llama-3.1-8B (2026-10-31 to 11-01)

Predictions M1-M6 (commit a849355, before the files were downloaded). Twelve files from bartowski's GGUF
repos (Q8_0, Q6_K, Q4_K_M, IQ4_XS of Qwen2.5-1.5B-Instruct, gemma-2-2b-it and Meta-Llama-3.1-8B-Instruct;
revisions and SHA-256 in `results/model_sha256.txt`, all equal to the Hugging Face LFS records). Containers
written and decoded on the desktop's CPU (Ryzen 3 1300X, WSL2, 24 GB; three files at a time), the GPU
decoder (kernels v3) on its GTX 1050 Ti (driver 560.94, cupy 14.2). Data: `results/models_session/`
(scripts `cpu.sh`, `wide/wide.sh`, `control/ctl.sh`; tables `table.txt` from `models_table.py`).
The box has no zstd command line and no sudo: the zstd numbers come from a stand-in on python-zstandard
0.25.0 (libzstd 1.5.7, `zstd_standin.sh`), which gives the same bytes as the zstd 1.5.7 CLI reading stdin on
a test file (`zstd_standin_check.txt`; its first version read its own script from stdin and was fixed
before any run used stdin).

**A format limit found.** gemma-2-2b Q8_0's embedding (256,000 x 2,304 = 590 M weights) codes to
4,500,988,735 bits, past the u32 superblock offsets (2^32 bits); the packer refused it ("stream past the
u32 offsets"). The format now stores u64 offsets for a stream whose last block starts at bit 2^32 or later,
flagged by bit 0x80 of the index's form byte (commit 8540793). Every other stream is written as before:
three section 10 containers rewritten byte for byte (`results/container/wide_compat.txt`). Tests at the
boundary and past 2^32 through idx_starts; mutants 14 of 14 (`results/container/mutants_wide.txt`), GPU 32
of 33 on pocl and on the GTX 1050 Ti (`results/gpu_decode/mutants_pocl_wide.txt`,
`models_session/wide/mutants_gtx1050ti_wide.txt`; the survivor is section 16's barrier race). gemma Q8_0
was then redone with that code (`models_session/wide/`); in it only the embedding's q stream is wide.
Llama-3.1-8B's 525 M-weight tensors stayed under the limit.

Container size, fraction of the original file (`table.txt`; reference Llama-3.2-1B from section 10):

| model | Q8_0 B = 256 | Q6_K | Q4_K_M | IQ4_XS | same at B = 64 |
|---|---|---|---|---|---|
| Llama-3.2-1B (section 10) | 93.29% | 96.27 | 96.04 | 97.19 | |
| Qwen2.5-1.5B | 93.43 | 96.51 | 96.34 | 97.66 | 94.48, 97.86, 98.08, 99.53 |
| gemma-2-2b | 93.48 | 96.57 | 96.37 | 97.58 | 94.56, 97.93, 98.08, 99.32 |
| Llama-3.1-8B | 93.68 | 96.77 | 96.52 | 98.15 | 94.75, 98.15, 98.35, 100.11 |
| zstd -3, whole file: Qwen / gemma / 8B | 95.59 / 95.84 / 96.15 | 99.45 / 99.80 / 99.87 | 97.84 / 98.52 / 98.28 | 98.32 / 99.11 / 99.41 | |
| zstd -3 per type and field (Z1): Qwen / gemma / 8B | 93.96 / 94.20 / 94.36 | 95.75 / 96.02 / 96.21 | 99.35 / 99.26 / 100.43 | 100.88 / 100.56 / 101.99 | |

- All 24 containers restore byte for byte on the CPU decoder (gemma Q8_0 with the wide-offset code).
- The sizes carry over: every file is within 1 point of Llama-3.2-1B at the same format, each a little
  larger (+0.14 to +0.96). Llama-3.1-8B is the farthest at each format (+0.39 to +0.96).
- At B = 256 the container is smaller than zstd -3 on the whole file by 0.66-3.23 points. Z1 (zstd per type
  and field, no random access) is smaller than the container for the three Q6_K files (by ~~0.55-0.76~~ 0.55-0.75, from unrounded `models_session/table.txt`, points, corrected 2026-12-12) and larger for the rest, as for Llama-3.2-1B (section 11).
- At B = 64 the index costs 1.05-1.96 points more; Llama-3.1-8B IQ4_XS at B = 64 is 0.11% larger than the
  original file.
- CPU cost: packing Llama-3.1-8B Q8_0 took 2,604 s with 4.7 GB peak RSS; the largest peak was 5.3 GB (gemma
  Q8_0, its 590 M-weight embedding).

GPU decoder, kernels v3, GTX 1050 Ti (`table.txt`): 120 of 120 restores byte for byte (24 containers, five
runs each), and in the 24 check passes every tensor equals the CPU decoder's. The 525-590 M-weight tensors
fit: peak device memory 2,994 MiB of 4,096 (nvidia-smi samples). Medians of three timing rounds: 1.63-4.52
GB/s of GGUF bytes, under 2 GB/s for 4 of 24 (Llama-3.1-8B Q4_K_M at both B, Q6_K at B = 256, Qwen IQ4_XS at
B = 64); slowest round within 1.04-2.13x of the fastest. decode3 is 59-82% of the kernel time.

- Size and speed, separated from session conditions: in this session, tensors of the same size ran about
  30% slower than in section 16's session (4.2 M and 16.8 M weights, Q8_0), so comparing Llama-3.1-8B with
  section 16's Llama-3.2-1B would mix the two. A control in one session, both models alternating, five
  rounds, B = 256 (`control/`): Llama-3.2-1B 4.09 GB/s (Q8_0) and 2.50 (IQ4_XS), Llama-3.1-8B 3.36 and
  2.16, so the 8B file is decoded at 0.82-0.86 of the 1B file's rate. Per tensor size the two are close
  (3.2-4.4 G weights/s for tensors of 4.2 M weights and up), so the gap is not explained by tensor size;
  the cause is not measured. *Update 2026-11-01: measured in section 19; the GPU's clock, which the driver
  lowers while the GPU waits between kernels, not the model.*

Scope: three more model families and sizes, four formats each, one GPU. Timings: three rounds per
container (five in the control), with run-to-run spread up to 2.13x.

## 19. Why Llama-3.1-8B decoded slower than Llama-3.2-1B: the GPU clock (2026-11-01)

Predictions K1-K6 (commit c7d0077, before the run). Section 18's control gave the 8B file 0.82-0.86 of the
1B file's rate. From the data already recorded, the code was ruled out for Q8_0: both q codes take
7.69-7.75 bits per symbol and the longest code is 11 bits, so every symbol is found in the 12-bit window
table; the repack kernel, which does not read the code, was slower too.

Method (`clock_probe.py`; script `results/clock/run_clock.sh`; tables `results/clock/table.txt` from
`clock_table.py`): Q8_0, B = 256, kernels v3, GTX 1050 Ti (driver 560.94, WSL2). Before every decode3 and
repack launch a one-thread kernel counts 100,000 `clock64` cycles against `globaltimer`: the SM clock at that
moment. Under a steady load the probe reads 0.980-0.987 of nvidia-smi's clock (calibration at start and
end). nvidia-smi logged at 4 Hz with P-state and throttle reasons. Five conditions, three rounds,
alternating: each model as is; the 1B file with a 0.8 s sleep before each tensor (the 8B run's idle time per
tensor); each model with a keep-alive thread (a one-block spin kernel, 0.5 ms on, 0.5 ms off, on its own
stream). Then one run of each without probes.

Measured (medians of three runs; GB/s of GGUF bytes per kernel second):

| condition | GB/s (runs) | probed SM clock at decode3, median (MHz) | decode3 symbols per SM cycle, 16.8 M q streams |
|---|---|---|---|
| 1B | 4.44 (4.27, 4.48, 4.44) | 1684 | 3.59 |
| 8B | 3.14 (2.70, 3.14, 3.53) | 1269 | 3.96 |
| 1B, 0.8 s sleep per tensor | 0.93 (1.18, 0.82, 0.93) | 607 | 3.58 |
| 8B, keep-alive | 4.05 (3.84, 4.05, 4.11) | 1684 | 3.21 |
| 1B, keep-alive | 3.39 (3.39, 3.43, 2.13) | 1685 | 3.27 |
| 1B, no probe (one run) | 3.37 | | |
| 8B, no probe (one run) | 3.49 | | |

- All 17 restores byte for byte.
- The cause: the driver lowers the SM clock while the GPU waits between kernels. nvidia-smi gives "GPU idle"
  as the throttle reason and P-states P5 and P8 in every 8B run, and P0 only in the 1B runs that ran at full
  clock. The 8B run spends 2.1-3.2 s in kernels out of 72-158 s of wall time, so most of its kernels start
  after a wait, at 291-1303 MHz instead of 1708-1721 (nvidia-smi medians while busy).
- Shown both ways. Adding waits to the 1B run (sleep per tensor) drops its clock to 607 MHz and its rate to
  0.21 of the plain run. Keeping the GPU busy (keep-alive) holds the 8B run at full clock, and it is then
  1.19x the rate of the 1B run under the same keep-alive.
- At the same clock the 8B file is decoded no slower: decode3 does 0.98 of the 1B run's symbols per cycle on
  the same stream size with the keep-alive. Without it the 8B run does 1.10 times as many symbols per cycle,
  because the memory clock stays at 3504 MHz while the SM clock drops, so memory waits cost fewer SM cycles.
- The rate of a run depends on the state the GPU starts in: the probes alone (one short kernel before each
  launch) kept the 1B run at full clock (4.44 GB/s), while without them it ran at 1303 MHz (3.37 GB/s). In one
  of three keep-alive runs (1B, round 3) the clock still dropped (median 997 MHz, 2.13 GB/s). Sections 13-18
  timed runs without a fixed clock, so their GB/s carry this variation (section 16 recorded clocks of
  1303-1708 MHz); the clock cannot be locked on this machine (no administrator rights in WSL).

Not measured: the driver's thresholds (how long a wait lowers the clock, how quickly it rises again); other
formats than Q8_0 for the probe (section 18's IQ4_XS gap, 0.86, is assumed to have the same cause, not
measured); a native Linux driver.
*Note 2026-11-03*: section 20 measured both: a single wait of up to 2000 ms after 1 s of load does not lower
the clock, and at IQ4_XS the clock explains part of the gap, not all of it.

Scope: one GPU (GTX 1050 Ti) under WSL2, driver 560.94, one format, three rounds per condition.

## 20. The driver's clock thresholds, and IQ4_XS under the probe (2026-11-03)

Predictions T1-T5 (commit 2076568, before the run). Script `results/clock_threshold/run_clock2.sh` (code e7c153f);
data `results/clock_threshold/` (`trials.json`, `r*_*.json`, `gpu_monitor_clock2.csv`, `run_clock2.log`); tables
`table.{txt,json}` from `clock_threshold_table.py`. GTX 1050 Ti, driver 560.94, WSL2, cupy 14.2.0, as section 19.
Measured.

**Thresholds** (`clock_threshold.py`): 1 s of spin kernels on 6 blocks, a probe ("before"), a host sleep of 0-2000
ms, then 150 probes each followed by a 2 ms spin kernel; 12 gaps, three rounds, shuffled.

| gap (ms) | 0 | 1-10 | 20-200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|
| first probe / before, median of 3 | 0.9997 | 0.9994-1.0038 | 0.9952-1.0000 | 1.0003 | 0.9980 | 1.0005 |
| lowest probe of the ramp (MHz) | 1683.8 | 1683.7 | 1668.0-1683.8 | 1683.7 | 1667.9 | 1667.2 |

- **No wait of up to 2000 ms after 1 s of load lowered the clock.** The first probe, 0.17-0.52 ms after the sleep,
  reads 1684.0-1693.1 MHz (median per gap); the lowest single probe of any ramp is 1667.2 MHz. nvidia-smi agrees: 1708 MHz in 211 busy samples, P0, no throttle reason,
  through the whole step (it reads 0 % utilisation in the gaps). So the drop of section 19 is not set by the
  length of one wait. *Hypothesis*, not tested: the driver decides on the load over a longer window; the runs that
  dropped in section 19 were idle most of the time for tens of seconds (8B: 2.1-3.2 s in kernels out of 72-158 s;
  the 1B run with a 0.8 s sleep before each of its tensors).
- The ramp could not be measured: the clock never fell.

**IQ4_XS** (`clock_probe.py`, B = 256, Llama-3.2-1B and Llama-3.1-8B; three rounds alternating). GB/s of GGUF bytes
per kernel second, medians of three runs; decode3 probed clock, median per run:

| condition | GB/s (runs) | probed clock at decode3 (MHz, runs) |
|---|---|---|
| 1B | 2.859 (2.859, 2.860, 2.852) | 1684.4 (1684.4, 1684.4, 1684.2) |
| 8B | 2.597 (2.208, 2.597, 2.746) | 1684.1 (1482.7, 1684.3, 1684.1) |
| 1B, keep-alive | 1.920 (1.920, 1.947, 1.908) | 1684.6 |
| 8B, keep-alive | 2.388 (2.388, 2.388, 2.363) | 1684.8 |

- All 12 restores byte for byte.
- 8B / 1B: 0.908 plain (section 18: 0.86), 1.244 with keep-alive. Only the first 8B run lost clock (1482.7 MHz,
  nvidia-smi 1518 MHz while busy, P5 and P8, "GPU idle"; wall 81.3 s against 39.2-40.6 s for the others); the
  other two ran at full clock and still reached 0.908 and 0.960 of the 1B rate. At IQ4_XS the clock explains part
  of section 18's gap, not all of it; what else differs was not measured.
- The keep-alive costs rate at full clock: 0.671 of plain for the 1B file and 0.919 for the 8B (section 19 at
  Q8_0: 0.76 for the 1B file). The keep-alive kernel takes one block of the GPU's six SMs half of the time; the
  8B / 1B ratio with keep-alive (1.244) is therefore not a like-for-like comparison of the files.

Scope: one GPU under WSL2, driver 560.94; the threshold test uses one load pattern (1 s busy, then one wait).
Predictions: T1 held; T2, T3, T4 missed (the clock did not drop); T5 half (details in `PREDICTIONS.md`).

## 21. The container read by llama.cpp (2026-11-03)

Plan `LLAMACPP_GQZ_PLAN.md`; predictions F1-F4 (commit 95706e7, before any code); patch `llamacpp_gqz/gqz.patch`
on llama.cpp b11727; data `results/llamacpp_gqz/` (conditions in `conditions.txt`). Dev box, Intel i5-3470T, 4
cores, CPU build. (Section 20, the clock-threshold run, came after this one.) All *measured*.

The patch ports `gguf_pack.py unpack` to C++ and makes llama.cpp's loader accept a .gqz path: the container is
restored into a memory file and loaded as the GGUF it was made from.

- **Byte for byte**: `llama-gqz-unpack` restores the 10 containers of section 10 (Llama-3.2-1B-Instruct Q8_0, Q6_K,
  Q4_K_M, IQ4_XS and bitnet TQ2_0, B = 64 and 256) to files with the original sha256, 10 of 10 (`f1.txt`).
- **Through the loader**: `llama-perplexity` on the .gqz (B = 256) and on the .gguf, Q4_K_M and Q8_0, 4 chunks of
  512 tokens: logit files byte for byte identical, KLD 0.000000, same top token 100% (`f2.txt`).
- **Decode speed** (4 threads): 61.6-97.6 MB/s of GGUF bytes when the tool writes the file to disk (TQ2_0 62-63,
  the others 76-98; `f1.txt`), 150.5 MB/s (Q4_K_M, 5.37 s) and 233.1 MB/s (Q8_0, 5.67 s) when the loader restores
  into memory (`f2_*_gqz.log`). Python's `unpack` does 8-13 MB/s on the same machine.
- **Memory**: peak RSS of the one-chunk runs 1,625,992 kB from the .gqz against 1,275,172 from the .gguf (Q4_K_M),
  2,573,156 against 1,777,176 (Q8_0): the restored file is held in RAM (the memory file) while the container is
  mapped too.
  *Note 2026-11-04 (section 25)*: the excess was the container's own mapped pages, not a second copy of the restored
  file; with each chunk's pages released after it is read, this path's peak RSS equals the .gguf's (1.000x) and so
  does the one-pass reader's (1.005-1.010x). Load from the .gguf was 8.3 s and 13.2 s here, from a cold page cache on this machine's disk; the
  runs were not repeated warm, so no load-time comparison is drawn.
- **Mutants** (`mutants.txt`): wrong canonical code order and block starts without the preceding lengths change all
  10 files; the swapped nibbles in the 12-byte scale/min packing change the Q4_K_M and the IQ4_XS files (the
  IQ4_XS file holds 16 Q5_K tensors, which share that packing); the reversed trit order changes only TQ2_0.
- Not measured: GPU back ends with a .gqz (the restored file is an ordinary GGUF, so any back end should load it;
  not tested; measured on CUDA in section 26, added 2026-11-04); the other three models of section 18; a streaming restore that would not hold both copies.
- Predictions: F1, F2 right; F3 half (in-memory restore in range, the tool's restore to disk below 80 MB/s for 3 of
  10 files); F4 half (every mutant caught; the Q4_K mutant also hit Q5_K tensors).

## 22. When the driver lowers the clock, and the 8B / 1B rate at full clock (2026-11-04)

Predictions L1-L5 and W1-W4 (commit 4b775c0), I1-I3 (commit 0268b0f), each before its run. Scripts
`results/clock_idle/run_idle_rate.sh`, `results/clock_idle2/run_idle2.sh`; data `results/clock_idle/`,
`results/clock_idle2/` (trials, `r*_*.json` from `clock_probe.py`, nvidia-smi at 4 Hz); tables `table.{txt,json}` from
`clock_idle_table.py` and `clock_idle2_table.py`. GTX 1050 Ti, driver 560.94, WSL2 (WDDM), cupy 14.2.0; display mode
enabled, display not active, at the start and end of each run. Measured.

**Load patterns** (`clock_idle.py`: 1 s of load, a probe "before", then the pattern; probe as section 19's).

| pattern | rounds | clock after it / before |
|---|---|---|
| bursts of 1 ms every 800 ms, 30 s | 2 | 0.078 (131 MHz) from 3.20 s on, in both |
| bursts of 10 ms every 800 ms | 2 | 0.078 from 3.20 s on, in both |
| bursts of 100 ms every 800 ms | 2 | 0.987, 1.004 |
| bursts of 400 ms every 800 ms | 2 | 0.988, 0.987 |
| one idle period of 5 s / 10 s / 20 s / 40 s / 80 s | 8 each | dropped in 2 / 4 / 4 / 7 / 8 of 8 |

- **A load of 1.25% or less lowers the clock every time, 3.20 s after it starts; 12.5% or more keeps it.** Section
  20's pattern (1 s busy, then at most 2 s idle) is above that threshold, which is why it never dropped.
- **An idle GPU drops after about 2.6-2.8 s at the earliest, but not always.** In the six idle-only rounds, every
  drop went P0 -> P5 (exactly 10 samples, 2.5 s) -> P8, and the first sample out of P0 came 2.64-2.83 s after the
  sleep began in 7 of the 20 drops, later in the rest (5.0-7.3 s, 12-18 s, 30-42 s); every trial without a drop stayed
  in P0 for the whole sleep. *Hypothesis*, not tested: other clients of the GPU restart the driver's idle timer;
  Windows lists 27 processes with a graphics context on this card (shell, browsers, a remote-desktop host that
  captures the screen, messaging apps; `results/clock_idle2/gpu_clients.txt`). Testing it needs those programs closed,
  which was not done on the author's working machine.
- **From P8 the clock takes 577-729 ms of load to return to 0.95 of before** (the 20 drops of the idle-only rounds; first run: still 0.75-0.85
  after its 0.32-0.40 s ramp).
- What it means for the decoder: a restore keeps the GPU busy 1.4-10.8% of its wall time (`r*_*_plain.json`,
  kernel / wall), below the 12.5% that held the clock, so a restore that waits on the host loses clock. Section 19's
  keep-alive held it, at the cost below.

**8B / 1B at full clock** (Llama-3.2-1B and Llama-3.1-8B Instruct, B = 256, kernels v3, five rounds alternating).

- Per symbol the decoder runs at the same speed: decode3 on q streams of 16.8-58.7 M symbols, plain runs at full
  clock, 6.890 G symbols/s (1B, 48 launches) and 7.003 (8B, 617): 8B / 1B 1.016.
- The GB/s difference is the bytes per weight: 0.5948 B per quantized weight in the 1B IQ4_XS file (its embedding is
  Q6_K, 29% of its bytes), 0.5528 in the 8B file, ratio 0.929. Runs entirely at full clock (99% of decode3 probes at
  1650 MHz or more; one 1B run, three 8B runs): 8B / 1B 0.958 in GB/s, 1.041 in weights per kernel second.
- One line per kernel (time = fixed + per element, least squares over every launch), fitted on both models' runs at
  full clock together, gives 0.252 s for the 1B run (measured 0.259) and 1.618 s for the 8B runs (1.615-1.616); fixed
  costs per launch are 6 ms and 14 ms of those totals. Nothing else is needed to explain the two files.
- **The keep-alive adds a fixed cost to every launch**: fitted the same way on the keep-alive runs (all at full
  clock), 0.11-0.26 ms per launch (plain: 0.002-0.04), 27-32% of the 1B runs' time and 10-14% of the 8B runs'; the
  model is within 1-3.5% of every run, both formats. That is why the 8B file was 1.19x (section 19, Q8_0) and 1.244x
  (section 20, IQ4_XS) the 1B file's rate under keep-alive: it has fewer launches per weight. Short launches (under
  0.05 ms plain) take 0.041-0.057 ms longer (median per round).
- Q8_0 at full clock without keep-alive could not be compared: no 1B Q8_0 plain run had a decode3 probe at 1650 MHz
  or more, and one 8B run of five had most of them (the runs start after the GPU has idled while the next file loads).

- Predictions: L3, L4, W1, W4, I2, I3 held; L1 missed (5 s: 1 of 2 dropped), L2 half (80 s yes; 20 and 40 s 1 of 2
  each), L5 not testable in that run (ramp too short; I3 measured it), W2 not testable, W3 missed (0.041-0.057 ms,
  under 0.05 in 14 of 20 rounds), I1 missed for 10 s (4 of 6, predicted at most 2). Details in `PREDICTIONS.md`.
- **Error found in the run logs**: the scripts of sections 20 and 22 (`run_clock2.sh`, `run_idle_rate.sh`, and
  `results/gpu_v4/run_v4.sh` of section 23; also `results/clock_idle2/run_idle2.sh`, noted 2026-12-12, review before publication) logged `echo "$(date ...) ... exit $?"`; the command substitution runs
  first, so `$?` is date's status, always 0. Those "exit 0" lines prove nothing; the results were checked from their
  own files (trials and JSON written, restores IDENTICAL by sha256, test and mutant outputs). Scripts written after
  this keep `rc=$?` first. A rule was added to NORMS.md (5.7).

Scope: one GPU, one driver, Windows with its usual programs running; patterns of one period (800 ms).

## 23. Kernels v4: what limits decode3, in four rounds (2026-11-04)

Predictions V1-V6 (commit 14a1177), V7-V11 (76924ae), V12-V15 (3bfbf31),
V16-V18 (dad2c8e), each before its round. Kernels in `gpu_kernels.py` (v4 candidates, selectable with `gpu_decode.py
--kernels 4 --v4 NAME`); benches `gpu_v4_bench.py` (round 1), `gpu_v5_bench.py` (rounds 2-4); run scripts
`results/gpu_v4/run_v4.sh` ... `run_v7.sh`; data `results/gpu_v4/` (`bench.json`, `bench2-4.json`, tests and
mutants of each round); tables `table.txt` (`gpu_v4_table.py`) and `table_rounds2-4.txt` (`gpu_v5_table.py`). GTX
1050 Ti (6 SMs, 96 KiB of local memory per SM), driver 560.94, cupy 14.2.0; every timed launch after a clock probe,
all at 1650 MHz or more except 2 of 1,920 rows. Time ratios are kernel / decode3 on the same stream, medians of five
rounds; under 1 is faster. Measured.

**Correctness.** Every candidate's output equals decode3's on every stream and round (rounds 1-4). Tests: 200 to
364 (one more test per round's kernels, each kernel through every test) pass on pocl and on the GTX 1050 Ti.
Mutants: 40 of 42 (round 1), 42 of 44 (round 2), 44 of 46 (round 4, both staging mutants included) caught on the GPU, the same on pocl where run;
the survivors remove a barrier (decode3's, as in section 16, and decode4si's; races the tests do not provoke). In
round 4's first run a third survived ("decode6: staged words used one past those copied"): no test made a chunk need
more stream words than decode6 copies; `test_stream_of_long_codes` (blocks of 20-bit codes) now catches it on pocl.

**Round 1: decode3 is limited by latency.** Occupancy sweep (decode3 launched with extra dynamic local memory;
resident work-groups per SM computed from 96 KiB, the driver's query returned nothing), Llama-3.2-1B Q8_0, B = 256:

| resident work-groups per SM | 12 | 9 | 8 | 6 | 4 | 3 | 2 |
|---|---|---|---|---|---|---|---|
| decode3 time / time at 12 | 1.00 | 1.23 | 1.34 | 1.68 | 2.27 | 2.74 | 3.64 |
| pure latency limit (12 / resident) | 1.00 | 1.33 | 1.50 | 2.00 | 3.00 | 4.00 | 6.00 |

(IQ4_XS: 1.00 to 3.55.) The candidates that took more local memory or registers per chain were slower on the 1B
streams: decode4s (window table in local memory) 1.99-2.53, decode4i (two blocks per work-item) 1.40-1.78,
decode4si 2.50-3.06, decode4n (no tile) 2.52-4.65; decode4p (padded tile) 0.99-1.06. The 8B streams of round 1 ran
with the card's memory full (nvidia-smi 3,840-4,096 MiB for about 4.7 minutes, WDDM paging; the bench kept four
streams' buffers) and are not used; rounds 2-4 measure each stream inside the restore (free memory at least 0.20 GiB
on every row, rates equal to a plain restore's).

**Rounds 2-4** (`table_rounds2-4.txt`; q streams of 16.8-525 M symbols, Llama-3.2-1B and Llama-3.1-8B):

| kernel | B = 256, Q8_0 (5 streams) | B = 256, IQ4_XS (5) | B = 64, IQ4_XS (3) |
|---|---|---|---|
| decode3, G symbols/s | 6.03-6.32 | 6.57-7.06 | 7.78-7.92 |
| decode4p (tile rows padded, conflict-free) | 1.03-1.05 | 0.98-1.05 | 0.69-0.71 |
| decode5_32 (chunks of 32: half the tile) | 1.03-1.06 | 0.90-1.00 | 0.70-0.71 |
| decode5_16 / decode5_16r (chunks of 16; _r: 32 registers) | 1.33-1.41 / 1.43-1.51 | 1.08-1.23 / 1.07-1.28 | 0.80 / **0.63-0.64** |
| decode6_32 / decode6_16 (stream words staged in local memory) | 0.96 / **0.90** | 0.94-0.98 / 0.92-1.00 | 0.89-0.90 / 0.76-0.81 |

- **At B = 64 the gain is real: decode5_16r decodes at 12.3-12.5 G symbols/s, 1.58x decode3** (removing the tile's
  bank conflict alone gives 1.41-1.46x); at B = 64 each block is one chunk, so the conflicted tile writes weigh more.
- **At B = 256 the best is about 1.1x** (decode6_16 on Q8_0, 0.895-0.90; decode5_32 on IQ4_XS, 0.90-1.00, no gain on the 1B file's embedding). More
  resident work-groups than decode3's 12 do not help there, while fewer hurt (round 1).
- **Round 3 located the cost at B = 256** with diagnostic kernels (each is decode3 without its tile, diag_notile, with
  one more part taken out; their outputs are not the decode): against diag_notile, without the stream reads 0.14-0.27
  of the time, without the window-table reads 0.28-0.71, without both 0.07-0.14. The stream reads inside each
  work-item's dependent chain are the largest part. Round 4 staged those reads through local memory with coalesced
  copies and gained 0-11%: the copy happens between barriers, so its latency is not hidden by the decode (and
  decode6 needs 60 registers). *Hypothesis*, not tested: overlapping the next chunk's copy with the current chunk's
  decode (double buffering), or several work-items per block, is what B = 256 needs. (Double buffering tested and
  confirmed in section 27, added 2026-11-04.)
- For a restore, a per-stream choice would use decode5_16r at B = 64 and decode6_16 (Q8_0) or decode5_32 (4-bit
  types) at B = 256; not built into `gpu_decode.py` yet (v3 stays the default). (Superseded by decode7, section 27,
  added 2026-11-04.)

- Predictions: V1-V5 missed (H-chain held, not H-lsu: the bank conflict and the table gathers were not the limit at
  B = 256); V6, V10 held; V7 half (B = 64 yes, B = 256 no), V8 missed, V9 half (no spills; faster only at B = 64), V11
  missed (0.20 GiB, without paging); V12 half, V13 half, V14 missed (the stream reads, not the table, are the largest
  part), V15 held; V16, V17 missed, V18 held (details in `PREDICTIONS.md`).
- The round 1 run log's "exit 0" lines come from the `$?` error of section 22 (fixed from round 2 on).

Scope: one GPU (Pascal, 6 SMs), work-groups of 64, five model files of two families.

## 24. Ternary models trained from scratch against ternary models converted from full precision (2026-11-04)

Predictions TT1-TT6 (commit e48b97f, before any statistic) and RC1-RC3 (c5a6bfb, before the coded sizes). Files and
revisions: `results/ternary2/sources.txt` and `sha256.txt` (each equal to the Hugging Face LFS record). Scripts
`results/ternary2/run_measure.sh` (section 6's measurement: `kq_measure.py` on the TQ2_0 GGUF files,
`ternary_safetensors.py` on the packed safetensors, its unpacking checked against transformers' own BitNet packer),
`ternary_rows.py` (rows and columns), `ternary_rowclass.py` (a code using them), `results/ternary2/run_containers.sh`;
tables `results/ternary2/table.txt` (`ternary_models_table.py`). Dev box CPU. Bits per weight are over the ternary
linear tensors only (embeddings and output layers are not ternary in these files); TQ2_0 stores 2.0625, TQ1_0 1.6875.
Measured.

| model | how it became ternary | ternary weights | -1 / 0 / +1 | trit entropy | coded, index every 256 groups | / TQ2_0 | / TQ1_0 |
|---|---|---|---|---|---|---|---|
| bitnet_b1_58-large (0.7 B, section 6) | trained ternary from scratch | 679 M | 0.317 / 0.366 / 0.317 | 1.5778 | 1.5858 | 0.769 | 0.940 |
| BitNet b1.58 2B4T (Microsoft) | trained ternary from scratch | 2,084 M | 0.289 / 0.422 / 0.289 | 1.5546 | 1.5579 | 0.755 | 0.923 |
| Falcon-E-1B-Base (TII) | trained ternary from scratch | 1,585 M | 0.294 / 0.411 / 0.295 | 1.5629 | 1.5752 | 0.764 | 0.933 |
| Falcon3-1B-Instruct-1.58bit (TII) | converted from Falcon3-1B-Instruct, continued training | 1,132 M | 0.351 / 0.297 / 0.352 | 1.5801 | 1.5909 | 0.771 | 0.943 |
| Llama3-8B-1.58-100B-tokens (HF1BitLLM) | converted from Llama-3-8B-Instruct, 100 B tokens | 6,979 M | 0.322 / 0.357 / 0.322 | 1.5784 | 1.5877 | 0.770 | 0.941 |

- **The models trained from scratch have more zeros** (0.37-0.42 against 0.30-0.36) and so code smaller: 1.558-1.586
  against 1.588-1.591 bits per weight with the index every 256 groups; the like-for-like pair (Falcon-E-1B against
  Falcon3-1B, same family and architecture) differs by 0.0157. The converted Falcon3 sits at 0.297 zeros, close to
  the 0.31 that absmean ternarization of Gaussian weights gives (*estimate*, 2 Phi(0.399) - 1).
- **Where the zeros are differs too.** Median share of zeros by tensor type: in the three trained-from-scratch models
  attn_q and attn_k have the most (0.436-0.459, against 0.351-0.424 for the other types); in Falcon3 every type is
  0.292-0.308; in Llama3-8B-1.58 attn_v has the most (0.566) and attn_k the fewest (0.248).
- **All five leave little to a code:** the trit entropy is 1.5546-1.5801 bits against log2 3 = 1.585, so the coded
  tensors are 75.5-77.1% of TQ2_0 and 92.3-94.3% of TQ1_0. 5-trit groups gain 0.0005-0.0025 bits per weight over
  single trits in four models and 0.0129 in BitNet 2B4T.
- **BitNet 2B4T's rows and columns are uneven**: 19,847 rows and 11,242 columns hold only zeros; the zero share across
  rows spreads 7.1x a binomial's (median per tensor; 2.6-9.1x in the five models); one distribution per row would
  lower its trit entropy by 0.039 bits per weight (plug-in, bias 0.0005; side information not counted). As a real
  code with every bit counted (`ternary_rowclass.py`: rows in K classes by share of zeros, a 5-trit Huffman code per
  class, class ids, tables, a one-bit flag per row of zeros only; no index): BitNet 2B4T 1.5480 -> 1.5238 bits per
  weight (8 classes and the flags; the flags alone 1.5294), the others 0.004-0.007 lower at best (bitnet-large 1.5823
  -> 1.5750, Falcon-E 1.5692 -> 1.5642, Falcon3 1.5859 -> 1.5818, Llama3-8B 1.5822 -> 1.5758). Worth 1.6% at most; not
  added to the container.
- **Containers** of the two new TQ2_0 GGUF files (`results/container/run_*`, `results/ternary2/zstd.txt`): all four
  restore byte for byte. % of the file:

| file | B = 64 | B = 256 | zstd -3 | zstd -19 |
|---|---|---|---|---|
| BitNet b1.58 2B4T, TQ2_0 (1,203,563,648 B) | 89.02% | 88.61% | **76.32%** | **75.59%** |
| Llama3-8B-1.58, TQ2_0 (2,534,699,776 B) | 83.47% | **82.50%** | 84.85% | 84.68% |

  **zstd wins on BitNet 2B4T, because the container stores F16 tensors raw**: that file's embedding is F16
  (656,670,720 B, 55% of the file), and the GQZ2 format codes only the quantized types. Measured on that tensor
  (`results/ternary2/f16_embedding.txt`): entropy of the 16-bit value 10.5852 bits (of 16), mantissa 6.9727 (of 10),
  sign and exponent 3.6519 (of 6); the lowest three mantissa bits are zero in 99.9952% of the values (the tensor was
  converted from BF16, 7 mantissa bits; the exceptions are probably values that became subnormal); zstd -3 on the
  tensor alone 0.7665 of it. A code of the whole value at its order-0 entropy would put the container at about
  844 MB, 70.2% of the file (*estimate*: entropy, no index or table counted), against zstd -3's 76.3%. Coding F16
  and BF16 tensors (DF11 or idx8 style, as in this project's other repositories) is the container's missing piece
  for files that keep their embedding in 16 bits. Llama3-8B-1.58 keeps its embedding in Q6_K and its output in Q4_K,
  and there the container is 2.35 points under zstd -3. *Added 2026-11-04: F16 and BF16 are coded in section 29; BitNet 2B4T went from 88.61% to 70.65%.*
- **The split of a 16-bit value, added 2026-11-04** (`f16_split.py`, one histogram over all tensors of the type,
  `results/ternary2/f16_split.txt`, entropies only, no table or index counted). Bits per value:

| file, type, values | whole value | first field + second field | first field + 8 raw | exponent + raw |
|---|---|---|---|---|
| BitNet 2B4T, F16, 328,335,360 | 10.5852 | 2.6524 + 7.9717 = 10.6241 | 10.6524 | 2.6522 + 11 = 13.6522 |
| `model-bf16.gguf` of `mixed-precision-quantization`, BF16, 595,984,384 | 10.5800 | 2.6478 + 7.9721 = 10.6199 | 10.6478 | 2.6478 + 8 = 10.6478 |

  First field: BF16 exponent; F16 exponent and its lowest three mantissa bits. Second field: sign and the seven high
  mantissa bits. The second field is close to incompressible, so coding only the first gives up 0.067-0.068 bits per
  value against the whole value. For BitNet 2B4T that is about 2.8 MB, moving the 70.2% estimate above to about 70.4%
  (*estimate*). A plain DF11 split of F16 leaves 13.65 bits, because its 11 raw bits include the three zero bits. The first run of this
  measurement widened every field to int64, about 10.5 GB for the F16 tensor, and the kernel OOM killer stopped it and
  the session on the 7 GB dev box; it produced no output.
- No ternary model quantized after training without retraining was found to compare; the converted group is the
  closest (continued training from a full-precision model).

- Predictions: TT1, TT4, RC1, RC2, RC3 held; TT2 missed for BitNet 2B4T (1.5579, under the 1.56 predicted), TT3
  missed for BitNet 2B4T (0.0129), TT6 missed for both converted models (attn_v, not attn_q or attn_k); TT5 held
  (details in `PREDICTIONS.md`).

Scope: five models, one file each (two of them converted to TQ2_0 by third parties); weight statistics and coded
sizes only, no quality measurement.

## 25. The container read by llama.cpp in one pass (2026-11-04)

Predictions S1-S5 (commit 0a5841d) and S6-S7 (commit 8648f6c, written after one check each), before their runs.
Patch `llamacpp_gqz/gqz_stream.patch` on llama.cpp b11727 (8f97d82); scripts `results/llamacpp_gqz_stream/run_stream.sh`,
`run_mutants.sh`; data `results/llamacpp_gqz_stream/` (first run, before the fix below, in `run1_before_release/`
with its README). Dev box, Intel i5-3470T, 4 threads, CPU build; text C1p, 512-token chunks. Measured.

The reader (`src/llama-gqz.{h,cpp}`): the container is mapped and its chunks located without decoding; the GGUF
reader gets a memory file of the original size holding only the header (sparse: the tensor data is never stored
there); `load_all_data` decodes each tensor straight into its buffer (or into one staging buffer the size of the
tensor for a non-host buffer; replaced in section 26 by one slice at a time), in slices of quantization blocks of about 2 M weights, each slice starting on an index
block of every field; each chunk's container pages are released after it is read. `LLAMA_GQZ_FULL=1` keeps section
21's path (restore into a memory file, then load it), now through the same decoder.

- **Exact**: `llama-gqz-unpack` (now through the slice decoder) restores the ten containers of section 10 with the
  original sha256, 10 of 10 in each of two runs; logits of the .gqz (B = 256) and of the .gguf byte-identical for
  Llama-3.2-1B Q8_0, Q6_K, Q4_K_M, IQ4_XS and bitnet TQ2_0 (4 chunks), in both runs.
- **Memory** (peak RSS, one chunk; `s3_*.log`):

| | .gguf, `--load-mode none` | .gqz one pass | .gqz, section 21's path |
|---|---|---|---|
| Q4_K_M | 1,147,320 kB | 1,158,988 (1.010x) | 1,147,340 (1.000x) |
| Q8_0 | 1,648,496 | 1,656,716 (1.005x) | 1,648,664 (1.000x) |

  The first run (before the release) had 1.43x and 1.57x for the one-pass reader: the container, read through a
  private mapping, stayed resident. Releasing its pages fixed both paths, so section 21's excess was those pages,
  not the restored copy (note added there). On a CPU with mmap the two paths now peak alike, because section 21's
  path uses the memory file itself as the weights. What only the one-pass reader gives: no memory file of the whole
  restored model, so loading with `--load-mode none` or into GPU buffers keeps one copy (the GPU case is by
  construction, not measured here).
- **Speed** (`s7_repeats.txt`, idle CPU, load average under 0.5 before each run): one pass 3.94-4.13 s for Q4_K_M
  (196-205 MB/s of GGUF bytes) and 3.91-3.93 s for Q8_0 (336-338 MB/s), section 21's path 4.09-4.20 s for both
  (Python's `unpack`: 8-13 MB/s). Not used, with the reason: the first round of `s7_repeats.txt` (5.1 and 11.6 s) and
  the decode times in the second run's S3 logs (5.25 and 4.67 s), taken while pocl tests of section 23, started by us,
  ran on the same four cores; and the first run's S4 times (another of our jobs, section 24's row analysis, running).
- **Mutants** (`mutants.txt`): a slice starting one index block late (fails with an error on all 10 files), a slice one
  block short, slices not on block starts decoded from the wrong block, the header copied one byte late: each makes
  all 10 restored files differ.
- Predictions: S1, S2, S5, S7 held; S3 missed in the first run (cause and fix above); S4's measurement was not usable
  (replaced by S7); S6 held for the one-pass reader (1.005-1.010x) and missed its second part (section 21's path fell
  to 1.000x with the same fix). Details in `PREDICTIONS.md`.

Scope: one CPU, CPU build, one model per format; not measured here: GPU back ends with a .gqz (section 26, added
2026-11-04), the 8B models.

## 26. The container read by llama.cpp with the model on the GPU (2026-11-04)

Predictions G1-G3 (commit cfaee3d, before the run). Desktop: Ryzen 3 1300X, GTX 1050 Ti 4 GiB, driver 560.94, WSL2, CUDA
12.6 build for sm_61 of llama.cpp b11727 (8f97d82) + `llamacpp_gqz/gqz_stream.patch`. Llama-3.2-1B Q4_K_M and Q8_0,
B = 256, `-ngl 99` (17 of 17 layers), one chunk of 512 tokens of C1p, one run of each way of loading, CPU decoder with
4 threads. Script `results/llamacpp_gqz_gpu/run_gpu_stream.sh`; data `results/llamacpp_gqz_gpu/`. Measured.

**First run: 1.30x, and the fix.** With one staging buffer the size of the tensor, Q8_0's one-pass run peaked at
1,133,216 kB against 870,048 for the .gguf without mmap. The excess, 263,168 kB, is close to the largest tensor (the
embedding, 279,085,056 B = 272,544 kB), which a non-host buffer does not need in host memory all at once. Now each slice is sent to
the device as it is decoded, from a buffer of one slice (`llama_gqz_read_to`). That run is in
`run1_before_slice_upload/` with its README; its Q4_K_M part did not run (wrong container path).

Second run, with the fix:

| | .gguf, mmap | .gguf, `--load-mode none` | .gqz one pass | .gqz, section 21's path |
|---|---|---|---|---|
| Q4_K_M, peak host RSS (kB) | 1,077,136 | 810,232 | 830,672 (1.025x no mmap) | 1,077,856 |
| Q8_0, peak host RSS (kB) | 1,578,416 | 870,012 | 890,868 (1.024x no mmap) | 1,579,516 |
| Q4_K_M, elapsed (s) | 5.16 | 5.37 | 7.32 | 11.67 |
| Q8_0, elapsed (s) | 2.43 | 2.65 | 7.19 | 11.92 |

- **Exact:** logits of the three other ways byte-identical to the .gguf with mmap, for both files, and the same perplexity
  in all four (Q4_K_M 13.7557 +/- 2.27860, Q8_0 13.3857 +/- 2.23488). The two .gguf files restored by the patched
  `llama-gqz-unpack` have the recorded sha256. On the dev box the ten containers of section 10 restore with the original
  sha256, 10 of 10 (`f1_sink_devbox.txt`).
- **Memory:** one pass peaks 2.4-2.5% over the .gguf without mmap, and 247,184 kB (Q4_K_M) and 688,648 kB (Q8_0) under
  section 21's path.
- **Time:** the elapsed figures are single runs with the page cache in no controlled state, and they only rank the ways
  of loading. Q8_0's one-pass run took 4.68 s to decode its coded tensors on the CPU (log line `load_all_data`), about
  the 4.54 s it took over the .gguf without mmap. The loader does not use this repository's GPU decoder.
- **Mutants** (`mutants.txt`, on the GPU, Q4_K_M): every slice sent to offset 0 (perplexity 109,713.7) and every slice
  one byte short: each makes the logits differ. With the source restored and rebuilt, logits identical again.
- Predictions: G1 and G3 held. G2's first part missed in the first run (1.30x, cause and fix above) and held in the
  second (1.024-1.025x). G2's second part missed in both: section 21's path peaked at 0.34 (Q4_K_M) and 0.55 (Q8_0) of
  the restored file over the .gguf without mmap, against at least 0.9 predicted. The whole file is not resident at the
  peak, and that path peaks where the .gguf with mmap does; we did not locate why.

Scope: one GPU, one desktop, two models, one run of each way of loading after the fix; not measured: the 8B models, a .gqz
on a GPU with less memory than the model, GPU back ends other than CUDA.

## 27. Kernels v4, round 5: the next stream word requested one refill ahead (2026-11-04)

Predictions V19-V21 (commit cb021a9, after the kernels and their pocl tests, before any GPU run). decode7_<CH>
(`gpu_kernels.py`, commit 3a3e469): decode5's chunks with a register double buffer. At each refill the word already
loaded is used and the following one requested, so a load's latency overlaps the symbols decoded until the next refill.
It reads one word past decode3 (the stream buffer is padded). GTX 1050 Ti, driver 560.94, cupy 14.2.0; same bench and files as round 4
(`gpu_v5_bench.py`, `results/gpu_v4/run_v8.sh`, `bench5.json`, `table_round5.txt`). Times are decode kernels only (no
repack, no transfer), medians of five rounds, on q streams of Q8_0 and IQ4_XS. Measured.

Time / decode3's time on the same stream (lower is faster):

| streams (at least 16 M symbols) | decode3, G symbols/s | decode7_64 | decode7_32 | decode7_16r | best earlier in this bench |
|---|---|---|---|---|---|
| Q8_0, B = 256, 5 streams | 6.05-6.31 | **0.777-0.783** | 0.891-0.914 | 1.41-1.56 | decode6_16 0.896-0.904 |
| IQ4_XS, B = 256, 5 streams | 6.58-7.05 | 0.80-0.855 | **0.739-0.890** | 1.08-1.30 | decode5_32 0.899-0.987 |
| IQ4_XS, B = 64, 3 streams | 7.83-7.91 | 0.96-0.964 | 0.617-0.620 | **0.536-0.540** | decode5_16r 0.635-0.636 |

- **The fastest kernel on each stream is a decode7, at every B tried:** 7.77-8.08 G symbols/s on Q8_0 at B = 256 (1.28-1.29x
  decode3), 8.21-9.27 on IQ4_XS at B = 256 (1.23-1.35x), 14.52-14.76 on IQ4_XS at B = 64 (1.85-1.87x). The best
  before this round were about 1.1x and 1.58x. So the stream reads' latency in the chain was what could still be recovered,
  as round 3 located.
- decode7_32 uses 4,096 bytes of local memory and 48 registers (decode3 8,192 and 48); decode7_16r 2,048 and 32.
- **Correct:** every output equal to decode3's (455 rows); 442 tests pass on pocl and on the GPU; on the GPU 45 of 47 mutants
  caught, among them the new one, and the two that survive remove a barrier (decode3's and decode4si's, as in section 23).
- Clock: 454 of 455 rows at 1650 MHz or more (the other, a decode6_16 row, 1576 MHz). Lowest free GPU memory 0.195 GiB.
- Predictions: V19 held (decode7_32 / decode3 0.739-0.914), V20 held (decode7_16r / decode5_16r 0.844-0.849), V21 held.
  None predicted decode7_64 as the best on Q8_0.
- Not done: decode7 is not the default of `gpu_decode.py` (v3 is), no per-stream choice is built, and no restore or TQ2_0
  was timed with it. *Corrected 2026-11-04: the default of `--kernels` was v1, not v3; the runs named v3 passed it explicitly.
  All of this was done in section 29.*

Scope: one GPU (Pascal, 6 SMs), two model families, q streams of two types; B = 64 on one file only.

## 28. A product over ternary weights decoded while multiplying (2026-11-04)

Predictions D1-D7 (commit 481c83d, before any timing). So far a .gqz is decoded once, at load, and RAM holds TQ2_0 (section 25).
This asks what section 7's zero mask + sign stream costs if a CPU reads it during the product, to save RAM. `ternary_dot/ternary_dot.cpp`
(commit 843cac2): one matrix-vector product over real tensors, one thread count at a time, against a Q8_K vector of Gaussian
values. tq2_ggml and tq1_ggml are ggml's kernels at b11727; mask_scalar walks the mask's set bits; mask_avx2_lut and
mask_avx2_pdep take 32 weights at a time, expanding the signs by a 64 KiB table or by pdep. Dev box (i5-3470T, no AVX2) and desktop
(Ryzen 3 1300X, AVX2, WSL2). Medians of 7 rounds. Data `results/ternary_dot/{devbox,desktop}/`, table `results/ternary_dot/table.txt`
(`ternary_dot/table.py`). Measured.

**Size**, bits per weight, each distinct d stored once and one 32-bit sign offset per row (a row reads its signs in order). TQ2_0
stores 2.0625 and TQ1_0 1.6875:

| tensor | zeros | mask + signs | / TQ2_0 | / TQ1_0 |
|---|---|---|---|---|
| bitnet-large blk.0.ffn_down | 0.3444 | 1.6634 | 0.806 | 0.986 |
| bitnet-large blk.0.attn_q | 0.3601 | 1.6607 | 0.805 | 0.984 |
| BitNet 2B4T blk.0.ffn_down | 0.3879 | 1.6167 | 0.784 | 0.958 |
| BitNet 2B4T blk.0.attn_q | 0.5083 | 1.5042 | 0.729 | 0.891 |

These tensors hold one or two distinct d; with d stored per block, as TQ1_0 does, add 0.0625 (mask 1.5667-1.7259).

**Speed**, G weights/s, one thread, ranges over the four tensors:

| machine | tq2_ggml | tq1_ggml | best mask kernel | best mask / tq2_ggml, time | best mask / tq1_ggml, time |
|---|---|---|---|---|---|
| desktop | 28.2-33.0 | 14.0-15.7 | mask_avx2_lut 4.22-4.53 | **6.68-7.29** | **3.33-3.49** |
| dev box | 8.30-8.53 | 3.98-4.02 | mask_scalar 0.48-0.64 | 12.9-17.5 | 6.2-8.4 |

- **Decoding while multiplying is not worth it on this evidence.** Against TQ1_0, a format ggml already has, the mask saves 1.4-10.9% of
  RAM and takes 3.3-3.5 times as long on the desktop. Keeping a smaller format in RAM would have to pay through memory bandwidth, and
  nothing here shows that: see the limit below.
- **Which assumptions were wrong.** D1 and D3 assumed that skipping zeros would offset the cost of decoding. In TQ2_0 every weight sits at a fixed
  position, so a whole vector unpacks at once. In the mask format each group's signs depend on how many non-zeros came before, which is a
  serial chain, and mask_avx2_lut pays a table lookup for each 8 weights. D4 assumed ggml's generic kernels are scalar on the dev box; they run at 8.3-8.5 G
  weights/s, about 3 weights per cycle, which suggests the compiler vectorized them (not checked).
- pdep is 2.97-3.74 times slower than the table on the desktop (Ryzen 3 1300X).
- **4 threads, weaker evidence.** Desktop rounds differed by up to 2.97x, so we do not quote its ratios as stable (mask_avx2_lut / tq2_ggml 3.95-7.12, / tq1_ggml 2.39-3.17). Dev
  box rounds within 1.03x: mask_scalar / tq2_ggml 9.2-10.5.
- **Correct:** every kernel equals the scalar product of the trits on every row of the four tensors, on both machines. Mutants: a wrong
  sign offset caught on both machines, a dropped mask bit caught on the desktop (`mutant_m2.txt`; it has no effect on the dev box, which does not compile AVX2).
  The first check run failed for ggml's kernels: ggml's FP16 table was not filled, because the bench did not call `ggml_cpu_init`. Fixed before any timing.
- **First run kept** (`run1_threads_per_pass/`, with its README): threads created for every pass, and a loaded desktop at the start. Its 1-thread ratios are lower (3.68-5.70 / tq2_ggml).
- Predictions: D1 missed (6.68-7.29, against 1.1-1.6), D2 held (2.00-2.11), D3 missed (3.33-3.49, against 0.5-0.9), D4 half (mask_scalar 12.9-17.5 against 1.0-2.0 missed;
  tq1 / tq2 2.07-2.14 held), D5 held, D6 missed, D7 held.

**Limits.** These tensors are 0.6-4.6 MB, and each timing covers at least 4e8 weights, about 13 ms on the desktop's tq2_ggml: the weights stay in the caches, so memory bandwidth is not
what limits them, and a whole model could behave differently. The bench is the product alone, not inference: other work would dilute these ratios. mask_avx2_lut was not tuned further, and the dev
box has no SSE version of it. Two CPUs, four tensors, one input vector.

## 29. F16 and BF16 in the container; decode7 as the GPU default (2026-11-04)

Predictions F1-F7, R1-R7 (commit 7cb3d2c, after synthetic tests, before any real file), R8 (fe4661c), R9-R10 (e0d0b47). Code: commit c4a87ec, the
rule in the commit before e0d0b47. Measured.

**Format.** Types 6 (F16) and 7 (BF16); older containers are unchanged. Two 8-bit fields per value: q (BF16 exponent; F16 exponent and its three
low mantissa bits) coded with the usual index, m (sign and seven high mantissa bits) raw unless coding shrinks it. A tensor that would not shrink stays a
raw chunk. In `gguf_pack.py`, `gpu_kernels.py` and `llamacpp_gqz/gqz_stream.patch`. Scripts `results/sixteen/run_devbox.sh`, `run_cpp_mutants.sh`.

Sizes, % of the file (`results/sixteen/run_devbox.log`, `pack_*.json`; zstd -3 of 2B4T from section 24):

| file | before (F16 raw), B = 256 | B = 64 | B = 256 | zstd -3 |
|---|---|---|---|---|
| BitNet b1.58 2B4T, TQ2_0 + one F16 tensor (1,203,563,648 B) | 88.61% | 71.36% | **70.65%** | 76.32% |
| `model-bf16.gguf` of `mixed-precision-quantization`, ~~Llama-3.2-1B~~ Qwen3-0.6B (correction 2026-11-05), 197 BF16 tensors (1,198,182,176 B) | not written | 67.35% | **66.72%** | 77.93% |

- The container is now 5.67 and 11.21 points under zstd -3 at B = 256, with random access to each index block.
- 2B4T is above section 24's 70.4% estimate: that estimate used q's entropy, 2.6524 bits per value, and the Huffman code takes 2.6963 (F16 tensor total
  10.7317 bits per value with its index and table). On this one tensor a code of the whole 16-bit value would be about 0.15 bits smaller (*estimate*: 10.5852 entropy, no table or index); not tried, since it needs a table of up to 65,536 values per tensor and longer codes.
- **Exact:** all four containers restored with the original sha256 by `gguf_pack.py unpack`, by `llama-gqz-unpack` (three rounds each) and by the GPU decoder (section below). Logits of the `.gqz` (B = 256) and `.gguf` byte-identical on the dev box CPU, both files, one 512-token chunk. All five C++ mutants caught, 19 of 19 Python mutants caught, the three new GPU mutants caught on pocl and on the GPU.
- **Memory:** peak RSS of the `.gqz` in one pass / `.gguf` with `--load-mode none`: 1.012 (2B4T), 1.004 (BF16).
- **CPU speed:** `llama-gqz-unpack`, dev box, 4 threads, MB/s of GGUF bytes after the first round: 2B4T 136-139; BF16 330-337 at B = 256, 397-418 at B = 64 (`order_check.txt`, B alternating). B = 64 is faster than B = 256 on BF16 on every round; the cause is not located (`perf` is not allowed on this box without sudo).

**GPU default.** `gpu_decode.py --kernels 5`, now the default: decode7_16r at B <= 64; at larger B, decode7_32 when the stream's mean code is under 5 bits and decode7_64 otherwise. `results/gpu_restore/` (first run, rule on B alone) and `run2/` (B = 256, this rule); `table.txt` in each, from `gpu_restore_table.py`. GTX 1050 Ti, driver 560.94, whole restores, v3 and v5 alternating, medians of three rounds, time v5 / time v3. `--check-cpu` on v5's first round.

| container | B | decode kernels, v5 / v3 | all kernels, v5 / v3 | all kernels v5, GB/s of GGUF bytes |
|---|---|---|---|---|
| Q8_0 | 64 | 0.684 | 0.781 | 5.80 |
| Q8_0 | 256 | 0.871 | 0.918 | 4.61 |
| Q6_K | 64 | 0.625 | 0.722 | 5.52 |
| Q6_K | 256 | 0.847 | 0.877 | 4.35 |
| Q4_K_M | 64 | 0.637 | 0.796 | 3.03 |
| Q4_K_M | 256 | 0.760 | 0.828 | 2.89 |
| IQ4_XS | 64 | 0.564 | 0.694 | 4.14 |
| IQ4_XS | 256 | 0.759 | 0.812 | 3.42 |
| bitnet-large TQ2_0 | 64 | 0.647 | 0.873 | 3.05 |
| bitnet-large TQ2_0 | 256 | 0.636-0.781 (two runs) | 0.707-0.898 | 2.57 |
| BitNet 2B4T TQ2_0 + F16 | 64 | 0.635 | 0.872 | 4.62 |
| BitNet 2B4T TQ2_0 + F16 | 256 | 0.824 | 0.974 | 3.94 |
| BF16 | 64 | 0.608 | 0.805 | 8.12 |
| BF16 | 256 | 0.727 | 0.857 | 8.29 |

- **Failure kept:** the first rule used decode7_64 at every B > 64, and on BF16 at B = 256 it gave 1.087 over the restore. The stream bench at full clock (`bench_r8.json`, five rounds, 1684 MHz or more) then gave decode7_32 0.660-0.669, decode7_16r 0.902-0.909, decode7_64 0.868-0.870 of decode3 on streams of 2.7 bits per symbol, so the rule changed. The gap between 1.087 and 0.87 for the same kernel is not located.
- **Limit of these ratios:** whole restores do not control the clock. decode3's median on bitnet-large at B = 256 moved from 0.0439 s to 0.0539 s between the two runs while decode7_64's stayed 0.0343 s, hence the two ratios in the table. Treat differences under about 0.2 on small files as noise.
- The threshold of 5 bits is a choice: no stream between about 3.9 and 5.8 bits was compared. decode7_32 was never timed against decode7_64 on Q6_K (rule: decode7_64).
- **Kernels are a small part of a whole restore here:** wall time 1-6 s per file against 0.08-0.31 s of kernels; the rest is reading, Python, the copy back and writing the file. The decode kernels' gain does not show in wall time in this path.
- The 2B4T restore peaks at 2,715 MiB of GPU memory in a monitor sampled every 500 ms (`gpu_monitor.csv`), under the 4 GiB.
- 84 of 84 and 42 of 42 restores identical to the recorded sha256; `--check-cpu` equal on all 14 containers; 583 tests pass on the GPU; 50 of 52 mutants caught, the two survivors the known barrier ones.

Predictions: F1-F5, F7 held. F6 missed upward (136-139 MB/s against 55-110; 330-418 against 80-200). R1 missed narrowly (Q4_K_M 0.747 in the first run, under 0.75), R2, R3 held, R4 missed (4 of 10 within 0.05: repack takes more of the kernel time than I recalled), R5 half (1.087 above 1.00; decode3 on BF16 6.76 G symbols/s over 6, held), R6, R7, R8 held, R9 missed for BF16 (0.727, under 0.75), 2B4T (0.824, over 0.80) and bitnet-large (0.636, a change over 0.05), R10 held.

**On the Intel HD Graphics 500** (added 2026-11-04; predictions I4-I5, `results/gpu_restore_intel/`, OpenCL, NEO 24.35, bitnet-large only, the box has about 1 GB free): the tests of v3 and v5 pass on all eight types (71), 12 of 12 restores match the recorded sha256. Decode kernels v5 / v3: 0.607 at B = 64, 0.882 at B = 256; all kernels 0.728, 0.913. So the default holds there on this one file, with decode7's gain of the same order as on the GTX 1050 Ti. I4, I5 held. Short-code streams and decode7_32 were not timed on Intel.

Scope: two files with 16-bit tensors; one GPU; three rounds per container; one model family per BF16 file. Not done: a whole-value code, and any test on an F16 file that did not come from BF16 (its three low mantissa bits would not be zero, so q would be larger).

## 30. GQZ2 decoded by GPU kernels inside llama.cpp (2026-11-04)

Predictions L1-L7 (commit dc11ee3), L8-L13 (9dc1e1f), note on L13 (02b429b). `llamacpp_gqz/gqz_stream.patch`: `ggml/src/ggml-cuda/gqz-decode.cu` holds the kernels of `gpu_kernels.py` (`gen_cuda_kernels.py`; a test checks the patch against that source) and `src/llama-gqz.cpp` parses each tensor's fields. Streams, index fields and tables go to the device, decode7 runs under section 29's rule, repack writes straight into the tensor's device memory. A tensor in a host buffer is decoded on the device and copied back. If device memory runs out, that tensor goes to the CPU decoder. `LLAMA_GQZ_NOGPU=1` keeps the CPU path; `LLAMA_GQZ_GPU_CHECK=1` reads each tensor back and compares it with the CPU decoder. Scripts and logs `results/llamacpp_gqz_decode/`, first design in `run1_device_tensors_only/` with its README. Desktop, Ryzen 3 1300X, GTX 1050 Ti, driver 560.94, CUDA 12.6, B = 256, one 512-token chunk, -ngl 99, 4 threads, containers already in the page cache after round 1. Medians of five rounds (`table.txt`). Measured.

| file | decoding at load, CPU path, s | GPU path, s | CPU / GPU | elapsed `.gguf` no mmap, s | `.gqz` GPU, s | `.gqz` CPU, s | peak host RSS `.gqz` GPU / `.gguf` |
|---|---|---|---|---|---|---|---|
| Q8_0 | 4.830 | 0.793 | 6.09 | 2.55 | 3.22 | 7.44 | 1.143 |
| Q6_K | 5.702 | 0.751 | 7.59 | 2.33 | 3.03 | 7.99 | 1.089 |
| Q4_K_M | 5.831 | 0.837 | 6.97 | 2.26 | 3.05 | 8.12 | 1.095 |
| IQ4_XS | 5.205 | 0.706 | 7.37 | 2.33 | 2.84 | 7.45 | 1.076 |
| bitnet-large TQ2_0 | 2.310 | 0.400 | 5.78 | 4.37 | 4.64 | 6.49 | 1.002 |
| BitNet 2B4T TQ2_0 + F16 | 8.184 | 1.295 | 6.32 | 13.39 | 14.01 | 22.97 | 1.142 |
| BF16 | 3.188 | 0.610 | 5.23 | 2.60 | 2.77 | 5.34 | 1.066 |

- **A `.gqz` now loads and runs a chunk at 1.05-1.35x the elapsed time of the `.gguf`, against 1.49-3.59x on the CPU path** (medians; the ternary files are the low end, since their evaluation on the CPU dominates), from files of 66.7-97.2% of the size. Against the lowest `.gguf` round on the Llama-3.2-1B and BF16 files, 1.19-1.36x. Elapsed includes the evaluation, which is the same in every way.
- **Where the time goes**, Q8_0: 393 ms uploads, 343 ms kernels, about 20 ms copying the embedding back (with the check run's split; `run_load.log` per round). 2B4T: 307 ms uploads, 351 ms kernels, about 550 ms copying 1.2 GB back to host memory. The uploads are about half: the kernels are no longer the only limit.
- **Exact:** logits identical to the `.gguf` on all seven files, in both GPU and CPU paths; every coded tensor equal to the CPU decoder (114, 114, 114, 114, 169, 211, 198), none falling back.
- **Tests can fail:** with the check on, first code, tail flag (only bitnet-large has short last blocks), FP16 map, type dispatch (only Q4_K_M), copy back and scratch reuse are caught. The rule mutant survives with equal output, as it only changes speed. Forced "oom" on every tensor falls back to the CPU with identical logits. The padding mutant survives: the padding is a margin against reads past the allocation, which neither fault nor change the output here, so nothing here shows it is needed.
- **Failure kept:** the first design sent only tensors in device buffers to the GPU, with scratch memory allocated per tensor. `token_embd` stayed on the CPU (0.83 s of Q8_0's 1.86 s), and ggml's CUDA backend does not take TQ2_0, so the ternary files never used the path, against what I had assumed: elapsed 1.31-1.93x the `.gguf`.
- GPU memory peaks at 2,648 MiB of 4 GiB on the monitor sampled every 250 ms, in the run with all seven files.
- The `.gguf`'s own elapsed is bimodal on this machine (2.3 or 5.3 s on the 1B files, in any round, cause not located); medians hide it in the table and the rounds are in `table.txt`. Peak RSS with the check on is higher (up to 3.2 GB on 2B4T), because the check holds two copies.
- **Not tested:** a cold page cache (the first read of the file from disk is not in these medians), `-ngl 0` on a machine with a GPU (the path would still run, on device 0), more than one GPU, a real out-of-memory (forced only), other than CUDA. On a 16-bit or ternary tensor in host memory the path uses GPU memory only during load.
- Also 2026-11-04: `gguf_pack.py` at large B used about 131 M symbols per encoding step, and the pack of Q4_K_M at B = 1000 was stopped by the dev box's memory-pressure guard. The step is capped (`MAX_STEP`), same bytes (test and two mutants). That pack was not rerun, so no container at B = 1000 was written or tested on the GPU.

Predictions: L1 held. L2 held (1,028 ms, 0.21). L3 missed in the first design. L4 held in the first design and is mixed in the second: uploads exceed kernels on Q8_0, Q6_K, Q4_K_M, IQ4_XS, bitnet-large and BF16, not on 2B4T (307, 351). L5, L6 missed in the first design. L8-L13 held.

Scope: one GPU and CPU, seven files, one text chunk.

## 31. Weights decoded during inference inside llama.cpp (2026-11-05)

Plan `LLAMACPP_LIVE_PLAN.md`; predictions M1-M9 (commit 43ea097; note and M9 in the commit after 0c7b97b), N1-N7 (10e1e8d), P1-P4 (537289e). Patch `llamacpp_gqz/gqz_stream.patch`; logs `results/llamacpp_live/` (first GQZ2 run at the top, `run2/` second design and mutants, `run3/` idx8, `run4/` and `run5/` overflow). GTX 1050 Ti, driver 560.94, Ryzen 3 1300X, WSL2, one text (C1p, English). Qwen3-0.6B: `model-bf16.gguf`, an F16 file quantized from it, and `model-idx8.gguf` (0.6773 of BF16). All measured. Eval = from the log's "calculating perplexity" to "seconds per pass"; medians of rounds.

So far a `.gqz` saved disk and no VRAM. Now the layers stay coded in VRAM and are decoded when they run. All 28 layers overlap at the same addresses of one 30 MiB buffer, so no tensor pointer changes; before a node reads a layer that is not there, its kernels go onto the node's own stream. The output matrix (297 MiB) stays decoded, since keeping it coded needs more memory than it saves (M4).

| path, BF16 | eval, batch 1, 128 tokens, s | / `.gguf` | eval, batch 512, s | / `.gguf` | device memory while busy at batch 1 / `.gguf`, MiB | logits |
|---|---|---|---|---|---|---|
| `.gguf`, all decoded (`run3/`) | 2.538 | 1 | 0.674 | 1 | 1,581 | reference |
| GQZ2 per layer (`run2/`; its `.gguf` 2.458, 0.671) | 17.101 | 6.96 | 0.726 | 1.08 | 1,422 / 1,580 | equal, `cmp` |
| idx8 per layer (`run3/`) | 7.342 | 2.89 | 0.650 | 0.96 | 1,411 / 1,581 | equal, `cmp` |
| idx8 inside the product at batch 1, per layer above it (`run3/`) | 4.110 | 1.62 | 0.667 | 0.99 | 1,411 / 1,581 | batch 512 equal; batch 1 mean KLD below 0.000005, same top token 100%, Δp RMS 0.005% |

- **Decoding inside the product is what makes batch 1 usable here: 32 ms per token against 20 for all-decoded, 57 per layer with idx8 and 134 per layer with GQZ2.** `fused_mmvf_idx8` is the transformers runtime's kernel over F32, at 256 threads because 512 do not fit a Pascal GPU's shared memory. At a context of 512, one round each: slot 2.74x, fused 1.47x (`c512b1_*`), since evaluation grows with the context and decoding does not.
- **One pass over the layers, timed: GQZ2 121.3 ms, idx8 56.3 ms** (`bf16_b1_live1_timed.log`, `run3/b1_slot_timed.log`; 3,612 layer decodes, including those of the warm-up pass). GQZ2 first decodes into a scratch of 16-bit symbols and then packs; idx8's kernel writes BF16 directly.
- **The F16 path behaves as BF16**: file 66.73%, 6.72x at batch 1, 1.12x at batch 512, logits equal (`run2/`). F16 has no fused kernel: idx8 is BF16 only. *(Superseded: idx8 for F16 in section 35 (noted 2026-12-12, review before publication).)*
- **Memory saved: 158-170 MiB of 1,137 MiB of model on this model, while 239 was expected for idx8** (1,137 - 297 - 30 - 571). About 69 MiB not located. The output matrix keeps most of what could be saved: a model with a smaller share of it should save more (estimate, not measured).
- **At batch 512 the path costs little or nothing**: idx8's 0.96-0.99x is below the `.gguf` although it does more work; cause not located (`LLAMACPP_MARGINS.md`).
- Load: elapsed at batch 512 about 4.3-4.6 s for idx8 and 3.9 s for GQZ2, against 2.7 s: the embedding and output are decoded on the CPU, so no large device scratch is needed. The first design decoded them on the GPU and peaked at 2,397 MiB at batch 1, above the `.gguf`'s 1,487 (kept in the first logs).

**Overflow to the CPU** (`run5/table.txt`, five rounds; `run4/` two rounds, too noisy, kept). Time per token against the `.gguf`, extra ms, medians:

| `-ngl` (layers on the GPU) | `.gguf` eval s | idx8 per layer, extra ms | idx8 inside the product, extra ms | below the `.gguf`, MiB (slot, fused) |
|---|---|---|---|---|
| 99 (28) | 2.504 | 37.4 | 12.1 | 170, 170 |
| 21 (20) | 2.892 | 29.1 | 6.6 | 106, 132 |
| 14 (13) | 3.559 | 11.0 | 3.6 | 58, 76 |
| 7 (6) | 4.853 | 9.9 | 0.1 | 18, 18 |
| 0 (0) | 6.175 | -6.6 | -5.7 | 0, 0 |

The extra cost falls with the layers on the GPU, about in proportion for the slot path, and faster for the fused one. On the minima `-ngl` 0 is 5.231-5.245 s against 5.254 s, equal; the `.gguf`'s rounds there spread over 5.25-8.68 s, so its median is not a good reference. Logits equal at `-ngl` 14 and 0 (`run4/run_ngl.log`).

Mutants. GQZ2 (`run2/run_live2.log`, batch 512): residency marked without decoding, layer off by one, F16 repack for BF16, and decoding on the default stream change the logits; a stale slot aborts on the check; a read outside the graph not decoded fails `LLAMA_GQZ_GPU_CHECK`. Removing the look-ahead before fusion survives (logits equal), so nothing here shows that look-ahead is needed; the check stays. idx8 (`run3/run_idx8.log`, batch 1): sign flipped, activations at a wrong offset, output rows off by one raise PPL from 99.46 to above 3 x 10^7; two errors in the tables fail the check.

Failure kept: in the first run `LLAMA_GQZ_LIVE=2` did nothing, because a tied output matrix is named `token_embd.weight`, and its numbers looked normal; the logs of decode counts showed it. Fixed and measured in `run2/`. Also, a rebuild missed a changed source because `tar` restored an older timestamp; the linker caught it, and the desktop's files are now touched after each copy.

Not tested: a model that fits only because it stays coded, other models and texts (one model, one text), several GPUs or contexts, GPUs with CUDA graphs (Volta and newer; live tensors turn graphs off, which costs them speed these numbers do not show), real generation (`llama-perplexity` only), non-CUDA backends. A live tensor out of memory at load is an error; there is no fallback.

## 32. Real generation, prompt to output, and where the time goes (2026-11-05)

Predictions Q1-Q7, E1-E6, F1-F5, G1-G4, H1-H3, I1-I5. Tool `tools/gqz-prof` in `llamacpp_gqz/gqz_stream.patch` (tokenize, warm up, prompt, greedy generation); host timers in `llama_context::decode` and `ggml_backend_sched_compute_splits`; `GGML_CUDA_PROF=1` waits after each node. Logs `results/generation/` (`table.txt`, `round2/` to `round6/`, `defaults/`). Qwen3-0.6B in BF16, GTX 1050 Ti, Ryzen 3 1300X, WSL2. Measured. Times per generated token are medians of the median token of rounds 2-3 of three processes, 32-token prompt, 128 tokens, context 512, unless stated.

**Default now: all the weights coded in VRAM** (`LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1`, on the idx8 GGUF; variant 3, 4 blocks per SM): 27.54 ms per token against 21.60 for the `.gguf` all decoded, 1.27x (`defaults/run.log`), same 128 tokens, and in `llama-completion` at temperature 0 the same text at 27.69 against 22.76 ms, 1.22x. Device memory 252 MiB lower while busy (1,675 against 1,927 MiB; the model's 1,137 MiB against store 771 + slot 30 = 801 by the log, so 84 MiB not located). On three other prompts of the same text 1.15-1.36x, 128 of 128 tokens. A 512-token prompt, last logits, 396.6 against 351.6 ms, 1.13x (`round3/`), since a batch above one decodes each layer into the slot. Batch 1 logits: KLD below 0.000005, same top token 100%.

**What each kernel costs, per token, same runs:**

| kernel | ms | / `.gguf` | source |
|---|---|---|---|
| floor: `mmv_bf16`, no decoding, T 96, 48 blocks | 18.98 | 0.89 | `round6/` |
| llama.cpp's mul_mat_vec, all decoded | 21.28 | 1 | `round6/` |
| idx8 fused, variant 3, T 256, 24 blocks (first form 31.89, variant 4 32.74, `round4/`) | 26.80 | 1.26 | `round6/` |
| idx8 per layer (`round3/`, 2 tiles) | 57.46 | 2.60 | `round3/` |
| GQZ2 per layer, F16 alike | 123.30 | 5.75 | `table.txt` |

**Walking the path:**
- Tokenizing and turning tokens into text: 28 ms for 8,192 tokens; a few us per token. Argmax over 151,936 values: 0.12 ms. Graph build, inputs, batch and memory bookkeeping: 5-18 us each; the graph is reused. Threads 1, 2, 4: no effect at `-ngl 99`.
- **86% of a token is waiting for the GPU** (19.1 of 22.1 ms). Host copies of inputs 0.68 ms, launching 2.1 ms.
- Inside the GPU, with a wait after each node (adds 78%, so read shares, not times): MUL_MAT 71%, RMS_NORM 18%, attention 6.2%, SET_ROWS 4.2%. Most of the small nodes' time is the wait itself (an empty kernel 50-80 us with a wait, 3-10 us in a chain; about 370 kernels per token, so 1.5-3.7 ms, estimate).
- The output matrix alone is about 27% of a token (5.87 ms, estimate after taking off the wait). Coded, it adds nothing measurable at the best setting.
- Context: 22 ms per token up to context 512, 24.6 at 2,048, 31.5 at 8,192, on the `.gguf`; idx8 fused keeps a constant distance.
- Prompts: 0.71 ms per token at `-ub` 512, 1.90 at `-ub` 32; a 2,048-token prompt gains 0.91x at `-ub` 1,024. Conversion of BF16 to F32 is about 6% of a prompt (F32 file 0.937), and BF16 arithmetic on this GPU 1.31x slower, so llama.cpp's choice is right.
- `llama-perplexity` asks for every token's logits and is not a model of generation: 473 against 367 ms at 512 tokens, and the first pass costs 258 ms more (cause not located).

**idx8 below 1.0x at batch 512 (section 31) was noise.** With 15 processes in turn: idx8 per layer / `.gguf` 1.098 last logits, 1.073 all logits. Section 31 had five rounds of one pass each. Its `LLAMACPP_MARGINS.md` hypothesis is withdrawn.

**What did not work, kept:** tables once per block, as the cause of the 1/T I had inferred: 0.93 at best (F1). Variant 4: 1.03x, slower. Tiles in the per-layer decode: 0.98 (F2). F32: faster prompts for twice the memory, slower generation (1.19x).

**Blocks per launch are the strongest setting and not understood** (understood since: section 33). Same kernel, variant 3 at T 256: 52.67, 38.16, 27.10 ms at 6, 12, 24 blocks; the floor kernel at T 256: 25.49, 20.21, 21.55. It should not matter once tiles are static and blocks exceed the SMs. No hypothesis tested yet, and the best setting is tuned on this GPU only.

Mutants: fused kernels' sign, activation offset, rows, tile origin, carried symbols change tokens or logits; tiles stepped by one only costs time, 7.4x, since it recomputes the same rows.

Not tested: other models, GPUs, real sampling other than greedy and temperature 0, `-ngl` below 99 with variant 3, a model that only fits coded. This is not shown to be the maximum: the open items, with sizes, are in `LLAMACPP_MARGINS.md`.

## 33. Why blocks per launch matter, and llama.cpp's product (2026-11-05)

Predictions J1-J4, K1-K2, L1-L3, M10-M14. Data `results/generation/round7/` (`GQZ_BENCH=2`, `3`; stamps of `%globaltimer` in each block; floor kernel on host-filled weights), `round8/` (`GQZ_BENCH=4`, generation), `round9/`. GTX 1050 Ti, as section 32. Measured.

*Corrected 2026-11-06, section 38: 1,536 / T was the register limit for that kernel's 40 registers. The rule is min(32, floor(65,536 / (T x registers)), 96 KiB / shared).*

**What the GPU holds at once, per SM (6 SMs): min(1,536 / T, 96 KiB / shared) blocks.** 9,216 threads in all, at most. T of 32: 32 blocks per SM up to 3 KiB each, 12 at 8 KiB, 6 at 16, 3 at 32, 2 at 48. T of 256: 6, then 4 from 20 KiB. T of 512: 3. T of 1,024: 1.

**Throughput follows the threads in flight until the memory stops it.** Over 64 M weights: 4.1 GW/s at 192 threads, 14.9 at 768, 22.3 at 1,536, 36.4 at 4,608, then flat at 35-37 GW/s, about 73 GB/s. So few blocks starve the GPU, which is the 52.67 ms of section 32 at 1,536 threads; T alone means little.

- This explains the sweep of fused variant 3: it asks about 23.5 KiB per block at T of 256, so 4 per SM, 24 blocks, its best point. More threads do not help it (T of 512 at 12 and 24 blocks, capped at 18: 26.72, 26.94 ms), so it is limited by the work of decoding, not by the table in shared memory; the idea of a smaller table is dropped.
- Short matrices want the same threads, not fewer (34 us per launch at 1 M weights, T of 32, 192 blocks); my prediction was wrong.
- Smallest T is best, about 11% at 1 M, 3 M and 16 M weights against T of 256. T of 32 needs no barrier.

**llama.cpp's mul_mat_vec launches one block per row**, thousands, with the blocks it picks. `mmv_bf16` at the smallest T and SMs x 768 threads (half of what fits; at 6,144 and 9,216 generation jumps to 22.2 and 23.5 ms, which neither bench showed, cause not located) is now the default for a BF16 matrix by one vector, `LLAMA_BF16_MMV=0` to turn it off:

| `.gguf` BF16, per token, 5 processes in turn | ms | / off |
|---|---|---|
| llama.cpp's mul_mat_vec | 21.46 | 1 |
| `mmv_bf16` | 19.44 | 0.906 |
| the same on three other prompts | 18.98-19.44 | 0.87-0.89 |
| at `-ngl` 14 | 29.45 | 0.94 |
| idx8 per layer, off / on | 58.74 / 56.58 | 0.963 |
| all weights coded, fused variant 3 | 27.38 | 1.276 |

Tokens 128 of 128 on all; KLD below 0.000005, Δp RMS 0.004%; batch 512 logits byte-equal (the kernel does not run there). Mutants of sign, activation offset and rows change the tokens. So against the fastest all-decoded path, all weights coded is 27.38 / 19.44 = 1.41x: that is the real cost of decoding here, a smaller headline than 1.276, which compares with llama.cpp's own kernel.

Limits: the capacities and the rule are from one GPU. Other architectures have other shared memory and warp limits; `GQZ_BENCH=2` and `4` measure them. F16 has no such kernel yet. A wide comparison is not implied: on GPUs with tensor cores llama.cpp uses other paths.


## 34. Fewer instructions per symbol in the fused kernel (2026-11-05)

Predictions R1-R5, S1-S2. Data `results/generation/round10/` (`table.txt`, `run_r.log`, `phase.log`; model of lookups `sim_lookups.txt`, spans `exponent_range.txt`). GTX 1050 Ti, Qwen3-0.6B, all weights coded, greedy, five processes in turn. Measured, except the model of lookups, which is an estimate.

| per token | ms | / `.gguf` with `mmv_bf16` |
|---|---|---|
| `.gguf` with `mmv_bf16` | 18.85 | 1 |
| variant 3 in groups of 16 (now the default) | 26.18 | 1.39 |
| variant 3 in groups of 8 | 26.67 | 1.41 |
| variant 5: 5 symbols of 5 bits per entry, no store to shared memory | 27.77 | 1.47 |
| variant 3 in groups of 32, 18 blocks | 28.61 | 1.52 |
| variant 5, T of 512, 18 blocks | 32.71 | 1.74 |

Tokens 128 of 128 on all. `LLAMA_IDX8_CHECK=1` compares each weight, through products by basis vectors, with the decoder's: 595,984,384 weights over 197 tensors, 0 wrong on variants 3, 5, 16 and 32. Mutants of variant 5 give 221, 595,984,163 and 448,439,508 wrong; the 221 are exponent 0, 1-5 weights per tensor, which tokens would not reveal.

Variant 5 was the prediction (at most 0.95 of variant 3) and is 1.04x. Removing the stores and raising symbols per lookup did not pay for expanding 5-bit symbols to bytes and shifting 64 bits. Only the smaller change gained: 2%.

A launch before decoding (`phase.log`, 300 chained launches): 6-11 us with nothing to decode, against 47 us whole at 1 M weights and 116-142 us at 3 M. Whole / floor 1.41-1.48 per product. Decoding here stays near 1.39x, and I stop tuning it on this GPU: the remaining ideas are each estimated below 1 ms per token and none is above noise by itself. Not proven the limit. *Section 40 later took it from 1.39x to 1.192x (blocks that did not fit) (noted 2026-12-12, review before publication).*

## 35. idx8 for F16 (2026-11-05)

Predictions T1-T7, results below them in `PREDICTIONS.md`. Data `results/generation/round11/` (`table.txt`, `run_t.log`, `pack.log`, `sim_lookups_*.txt`). GTX 1050 Ti, Qwen3-0.6B, one English text, greedy, 128 tokens, five processes in turn, median of each process's last round.

Two files. `model-f16` is the BF16 model converted, so its 3 low mantissa bits are nearly all zero: this is a favourable case. `model-f16n` has those bits pseudorandom (`scripts/f16_low3.py`, mixed-precision-quantization), a proxy for an F16 converted from F32, used for speed and exactness only. No model really distributed in F16 from F32 was run.

| per token | ms | / own `.gguf` with `mmv_f16` |
|---|---|---|
| `model-f16`, llama.cpp's product | 21.13 | 1.135 |
| `model-f16`, `mmv_f16` (default) | 18.63 | 1 |
| `model-f16n`, `mmv_f16` | 18.62 | 1 |
| `model-f16`, all coded, fused | 26.32 | 1.413 |
| `model-f16n`, all coded, fused | 58.95 | 3.166 |
| `model-f16`, per layer | 72.19 | 3.876 |
| BF16 for reference: `mmv_bf16` / all coded / per layer | 18.71 / 26.04 / 55.27 | 1 / 1.392 / 2.955 (own) |

File and store, measured: idx8 file 811,494,752 bytes on `model-f16` and 1,034,436,928 on `model-f16n`, of 1,198,182,176; store in VRAM with all coded 771.04 and 983.65 MiB, of 1,136.75 MiB of those weights uncoded.

Exactness: `LLAMA_IDX8_CHECK=1` 595,984,384 weights over 197 tensors, 0 wrong on both, through a reorder on the host so the check does not share `f16_order` with the kernel. CPU decode byte-equal to the source on 197 of 197, both files. GPU per layer against CPU decode, 196 tensors, exit 0. Mutants on `model-f16n`: low bits dropped 521,474,371 wrong, a mantissa bit misplaced 590,809,415, sign lost 298,216,444. Tokens equal in all 45 runs. On `model-f16` against llama.cpp's product, at batch 1 over 128 tokens: KL below 0.000005, Δp RMS 0.005%, for `mmv_f16` and for all coded. KL was not run on `model-f16n`.

`mmv_f16` and `mmv_bf16` cost the same here: 18.63 against 18.71. F16 with zero low bits costs all coded the same as BF16, 1.011x; idx8 for F16 adds a reorder and no new table.

The cost on `model-f16n` is not located. *(Section 40: mostly blocks that did not fit, 3.17x to 1.192x (noted 2026-12-12, review before publication).)* Over its own `.gguf`, decoding adds 40.33 ms against 7.70 on `model-f16`: 5.24x. The model of lookups (`sim_lookups_*.txt`, estimate, `blk.0.ffn_up`) gives 1.65x the lookups per weight and 1.76x the warp iterations in groups of 16, and the stream is 2.14x longer (5.61 against 2.62 bits). So what T4 assumed, about twice the lookups, explains under half of it. Not tested: table and stream cache misses with symbols spread evenly over about 110 values, and groups running out of bytes in the window read at their start. This matters more than the `model-f16` line: an F16 from F32 weights is expected to look like `model-f16n` (hypothesis, not run). There 3.17x per token buys 153 MiB of 1,137.

Per layer, 1.306x BF16's (T7 missed): the decode part is 53.56 against 36.56 ms. Cause not located; this path launches one more kernel per tensor, the reorder (hypothesis, not timed).

A first run stopped when WSL ended the distribution, about 18:05Z; hypothesis and evidence in `round11/killed_run/why.txt`. Nothing from it is used. The waiter kept looking for a last line and reported nothing for 3 h 15 min; waiters now hold the run's own session.

## 36. llama.cpp's own product on quantized GGUFs: one warp per block on Pascal (2026-11-05)

Predictions Q1-Q12, results below them in `PREDICTIONS.md`. Data `results/generation/round12/` (sweep), `round13/` (without the log; tests of the logits), `round14/` (the new default). One GTX 1050 Ti, one English text, greedy, 128 tokens at batch 1, three processes in turn, median of each process's last round. Not a model of other GPUs: the change applies below Volta and was measured on this one.

Per token, 1 warp (32 threads per block) against llama.cpp's table (4 warps, 128 threads):

| file | table, ms | now, ms | now / table |
|---|---|---|---|
| Qwen2.5-1.5B Q6_K | 26.00 | 17.91 | 0.689 |
| Qwen2.5-1.5B IQ4_XS | 18.39 | 13.16 | 0.716 |
| Qwen2.5-1.5B Q4_K_M | 20.56 | 15.05 | 0.732 |
| gemma-2-2b Q4_K_M | 31.56 | 25.33 | 0.802 |
| Qwen2.5-1.5B Q8_0 | 23.27 | 19.29 | 0.829 |
| Llama-3.2-1B Q4_K_M | 13.97 | 11.63 | 0.833 |
| gemma-2-2b Q8_0 | 38.33 | 32.43 | 0.846 |
| Llama-3.2-1B Q8_0 | 17.40 | 15.44 | 0.887 |

The two columns come from two sessions (`round13`, `round14`), not in turn; within `round13` the same ratios are 0.696-0.894 (`round13/table.txt`), and the new default is 0.998-1.003 of that 1-warp library in turn (`round14/table.txt`). 2 warps is fastest on the two Q8_0 files at width 2048-2304, by 0.9-1.6%, and slower elsewhere; 8 warps is 1.32-3.33x (`round12/`). `MMVQ_PARAMETERS_PASCAL` sets 1 warp at one column on Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, the types in these files. Other types and 2-8 columns keep the table. `GQZ_MMVQ_NWARPS` in `mmvq.cu` sweeps it.

*Note 2026-11-11:* located on this GPU in sections 81-83 (work per block, not idle threads or the cross-warp sum).

Why it is faster is not located. The prediction's reason, idle threads in the block, was wrong: Q8_0 has two threads per K block, so a row of 64 fills 128. Not tested: the warp reduction and shared memory of each row, which 1 warp does not use.

**Tokens and logits change, and this is not an error of the sum, on the evidence below.** Warps change only how partial sums group, yet tokens differ on most files and KLD against the table is 0.0006-0.0018 at 510 positions.
- Same inputs, three builds, one product (the output matrix, the only one dumped), 2 Q8_0 and 2 other files: relative L2 at most 1.1e-7 between builds. On Q8_0, at most 8.3e-8 against the sum in double on the host (`mmvq_exact.py`), which shares no code with the kernel; a kernel mutant skipping one K block gives 0.24 and 0.13.
- The table with only the order of adding warps reversed, no other change, gives the same size of change: KLD 0.00063, 0.00183, 0.00183 against the table, and 1.7-2.7% relative L2 at the output of the last product, whose input it had changed (`round13/run_q2.log`). Against itself in another process, the table prints 0.00000.
- Against the same file on the CPU, an independent path, 1 warp gives 0.00065, 0.01200, 0.01199 and the table 0.00065, 0.01209, 0.01185. So 1 warp is neither nearer nor further, within what reversing the sum alone moves it (0.00066, 0.01234, 0.01220).

So a change of rounding size at one product grows to 1-3% by the last layer. The mechanism proposed, rounding of the activations to Q8_1 at the next layer, is a hypothesis: it was not isolated. This has a consequence beyond this change: on these quantized files equal tokens are not a test of a speed change, and a difference in tokens does not show an error. Three files were tested for KLD and 2 Q8_0 files against the exact sum.

Why the GPU and the CPU differ by 0.012 on Qwen2.5-1.5B Q6_K and Q4_K_M, against 0.00065 on Llama-3.2-1B Q8_0, was not looked at.

Errors in the record: `mmvq_exact.py` first had Q8_0 as type 7, so `run_q2.sh` skipped the exact part without saying so; corrected, and it prints SKIP now. The log of the sweep wrote a line at most launches; without it the ratios move by at most 0.008 (`round13/table.txt`).

## 37. llama.cpp's quantized product on Pascal, batches: 2-8 columns and `mmq` (2026-11-06)

Predictions R1-R23, each compared in `PREDICTIONS.md`. Data `results/generation/`: `round15/` (first sweep), `round16/` (second), `round17/` (confirming run), `round18/` (min term), `round19/` (final default). One GTX 1050 Ti, driver 560.94, build for arch 61, `llama-batched-bench` with `-npp 32 -ntg 64` or prompts at `-ub 512`, 3 rounds in turn, median. Rounds spread up to 13.6% in `round17`, 8.9% in `round19`; at one column, where no kernel changed, the ratio is 0.981-1.029. Differences under about 3% are not resolved.

**The default now, below Volta with DP4A, on Q8_0, Q6_K, Q4_K and IQ4_XS:**
- `mmvq` at 1 warp up to 8 columns; it takes up to 4 columns on Q8_0 and 3 on the others, and `mmq` the rest.
- `mmq` tiles without fallback: threads 128 up to J 32; on Q8_0, I 128 from J 40.
- On Q4_K at J 8, the min term with the sum of the quantized activations (below).

Other types and the fallback tiles keep the table. One exception: Q5_K shares the warp list of section 36, so it also gets 1 warp at 2-8 columns; it appears only as part of the IQ4_XS file and was not measured alone. Fallback tiles, used when rows are not a multiple of 128, were not measured.

Default / table, time per generated token or prompt (`round19/table.txt`, which says what comes from which run):

| columns | Llama-1B Q8_0 | Qwen-1.5B Q8_0 | Gemma-2B Q8_0 | Qwen Q6_K | Qwen IQ4_XS | Llama Q4_K_M | Qwen Q4_K_M | Gemma Q4_K_M |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.005 | 1.002 | 0.985 | 0.981 | 1.029 | 1.006 | 0.988 | 1.021 |
| 2 | 0.974 | 0.972 | 0.944 | 0.897 | 0.748 | 0.931 | 0.853 | 0.879 |
| 4 | 0.960 | 0.922 | 0.887 | 0.845 | 0.675 | 0.914 | 0.758 | 0.774 |
| 8 | 0.724 | 0.685 | 0.696 | 0.595 | 0.465 | 0.592 | 0.504 | 0.529 |
| 16 | 0.898 | 0.818 | 0.960 | 0.863 | 0.794 | 0.916 | 0.849 | 0.909 |
| 32 | 0.938 | 0.849 | 0.938 | 0.918 | 0.870 | 0.896 | 0.886 | 0.892 |
| 40 | 0.991 | 0.899 | 1.051 | 1.001 | 1.004 | 0.998 | 1.001 | 0.983 |
| 64 | 0.903 | 0.856 | 0.950 | 0.986 | 0.970 | 0.999 | 0.981 | 1.028 |
| prompt 512 | 0.830 | 0.838 | 0.829 | 0.987 | 1.006 | 1.005 | 1.008 | 0.945 |

Every other width is in the table file. The table at one column here already holds the 1 warp of section 36. Dequantizing and cuBLAS is 1.5-5.2x `mmq` (`round15/table.txt`), so that path stays closed.

Why fewer threads gain at small tiles, and why I 128 gains on Q8_0 and costs 1.34-1.82x on the k-quants on prompts, are not located. Threads 512 with I 128 are 8.9-9.4x on the k-quants on prompts, also not located (`round15`). The capacity rule of section 33 predicted the opposite of threads 128 and 512 here, and is not a model of `mmq`. T 128 with I 128, and occupancy 1 with either, were tried and are not better (`round16/table.txt`).

**The handover changes numbers: the two paths do not quantize activations alike.** First product, same weights, one output of each width, on Q8_0 each path is within 1.1e-7 of the sum in double for its own activations, and a mutant is 0.04-0.33 from it. Yet `mmq` differs from `mmvq` by 2.6-4.3e-4 on Q8_0 and 8e-5 on Q6_K and IQ4_XS. The cause on Q8_0 and Q6_K is not isolated: `mmvq` and `mmq` store the activation scale differently, a hypothesis. KLD against the CPU moves by at most 0.00016 on those files.

On Q4_K the difference is 5-7e-3, and this one is located: `mmvq` computes the min term from the quantized activations, as the CPU does; `mmq` from the sum of the unquantized ones (the top entry of `LLAMACPP_MARGINS.md`). The first pick took Q4_K from `mmvq` to `mmq` at 4-8 columns and so added that error there. With the quantized sum in `mmq` the difference falls to 9.5e-8 to 3.7e-5.

KLD against the CPU with the GPU hidden, 2 chunks of 512 tokens (`round19/run_w.log`):

| file | `-b` | table | default | quantized sum at all widths |
|---|---|---|---|---|
| Qwen Q4_K_M | 512 | 0.01514 | 0.01514 | 0.01209 |
| Qwen Q4_K_M | 8 | 0.01244 | 0.01260 | 0.01260 |
| Llama Q4_K_M | 512 | 0.00349 | 0.00349 | 0.00212 |
| Llama Q4_K_M | 8 | 0.00201 | 0.00190 | 0.00190 |
| Llama Q8_0 | 512 | 0.00062 | 0.00062 | 0.00062 |
| Llama Q8_0 | 8 | 0.00068 | 0.00069 | 0.00069 |
| Qwen Q6_K | 512 | 0.01193 | 0.01193 | 0.01193 |
| Qwen Q6_K | 8 | 0.01258 | 0.01274 | 0.01274 |

Without the quantized sum, at `-b 8` the first pick gave 0.01465 and 0.00314 on the Q4_K_M files against 0.01208 and 0.00203 for the table (`round18/run_v.log`). At J 8 the quantized sum costs 1.020-1.041x, leaving 0.504-0.914x of the table. At all widths it costs 1.00-1.17x (`round18`), and is left off: `GQZ_MMQ_MIN_QSUM` 1 turns it on, 0 turns it off.

On Q8_0 at 16, 32, 64 columns, and on Q6_K, Q4_K_M, IQ4_XS at 16, 64, the output is bit-identical to the table's. Threads, I and occupancy do not change the order of each sum. `stream_k` does (3.4e-8 on one file).

**`-ngl 0` is not the CPU at 32 rows or more.** `offload_op` sends those operations to the GPU. The first base of this work at `-b 512` was therefore the GPU, and the table printed KLD 0.00000 against it on 5 files, which is how it was noticed. `round19` hides the GPU with `CUDA_VISIBLE_DEVICES=`. Earlier CPU figures checked: section 36 and the `-ngl 0` timings of section 31 ran at `-b 1`; the act floor study in `mixed-precision-quantization` used a build without CUDA. With the GPU visible or hidden, the CPU base at `-b 8` gave the same KLD on Q8_0 and Q6_K, and moved it from 0.01208 to 0.01244 and from 0.00203 to 0.00201 on the Q4_K_M files, not located.

Tools: `GQZ_MMQ_T`, `_OCC`, `_I`, `_SK` in `mmq.cuh` and `GQZ_MMVQ_NWARPS_C` in `mmvq.cu` sweep at compile time; `LLAMA_MMVQ_MAX=n`, `LLAMA_MMQ_OFF`, `LLAMA_MMQ_LOG`, `LLAMA_MMQ_DUMP` with `LLAMA_MMQ_DUMP_NCOLS`, `LLAMA_MMVQ_DUMPC` with `LLAMA_MMVQ_DUMP_NCOLS` at run time; `results/generation/mm_exact.py` compares the dumps.

Errors in the record: threads 512 did not compile at J 8 (`round15/build_t512_first.log`), and a first run passed `--no-mmap`, which `llama-batched-bench` rejects. `GGML_LOG_INFO` lines do not show in that tool, so R1 had no log in the first sweep. The log prints once per (J, rows), which hid 512 columns.

Not done: other GPUs, types not in these files. The pick of I 128 at J 40 on Q8_0, 0.899-1.051x, is no clear gain and was kept.

## 38. What sections 36 and 37 left unexplained (2026-11-06)

Predictions S1-S13, compared one by one in `PREDICTIONS.md`. Data `results/generation/round20/` (compiled kernels), `round21/` (probes), `round22/` (second round); the tables here are in `round22/tables.txt`. One GTX 1050 Ti. `nvprof --metrics` fails under WSL2 (error 4211), so no hardware counter backs this. Each cause is from a static reading, a probe that isolates it, or an intervention, and a few are hypotheses and say so.

**Located: registers limit the blocks that run at once.** Blocks per SM = min(32, floor(65,536 / (T x registers)), 96 KiB / shared), on probes with each value live, registers read from the ELF. T of 256: 36 blocks in all at 37 registers, 18 at 70, 12 at 109, 6 from 141. T of 128: 42 at 70, 24 at 109, 18 at 141, 12 at 195. At T of 32 it steps by 4 blocks per SM, and stops at 32 per SM. The largest product measured is 65,024 per SM. This corrects section 33: its 1,536 / T was this limit, at the 40 registers its probe has. It also gives the compiler's caps: a kernel with launch bounds of T and occupancy n gets at most 65,536 / (T x n) registers (64 at threads 512 or occupancy 4 on threads 256; 128 at occupancy 2).

**Located: code past about 22-27 KiB is slow.** A loop of fixed work, growing code. Per operation in one warp: 3.4-3.7 ns up to 5.6 KiB, 5.1-5.2 ns from 8.3 to 21.6 KiB (1.39x), 6.4 at 26.9, 18 at 43 KiB and above (3.5x). The sizes of the two steps are bounded by those points; which caches they are is not known. Every kernel in the current default is at most 25 KiB.

**Located: the 9x of threads 512 with I 128 on k-quants is stack.** Its register cap of 64 forces 536-543 stack accesses at J 64, against 56 on Q8_0 (1.14x). Occupancy 1 raises the cap to 128: 19 and 129 stack accesses, and 1.24x and 1.41x on prompts.

**Supported, on one side only: why I 128 costs on k-quants and gains on Q8_0.** Code. On k-quants at J 64 I 128 is 35-39 KiB, on Q8_0 17 KiB. Removing its stack by occupancy 1 does not help (1.32x and 1.83x, code 33-37 KiB). Threads 128 with I 128, no stack, 60-70 KiB: 1.96-2.07x, and on Q8_0 at 31 KiB 0.96-0.98x against a model of about 0.72.

**Supported, after the fact: why threads 128 gain up to J 32.** Halving the warps does not double the instructions per warp, so total warp instructions fall. Warps x instructions gives 0.76-0.87 of the table on 12 cells, measured 0.82-0.94, always 0.015-0.134 above; time outside `mmq` would lift it the same way, not measured. The test that should have checked this ahead of the fact did not: threads 64 reached 158-220 registers, and were 1.01-1.97x. Above J 32 threads 128 on Q8_0 passes 128 registers, which by the rule lowers it from 16 to 12 warps per SM. That is a hypothesis: capping its registers with occupancy 4 grew its code to 27-36 KiB and took it to 1.28-1.72x, so the test did not separate the two.

**Hypothesis: where `mmvq` hands over.** On k-quants and IQ4_XS, where `mmq` passes at 4 columns, the code of `mmvq` at 1 warp goes from 4.5-4.9 KiB at 2 columns to 6.6-7.1 at 4, across the step at 5.6-8.3 KiB. On Q8_0 it does not fit as well: `mmq` passes at 4-5 columns, at 4.4-5.1 KiB, below the step. Not tested by an intervention.

**Hypothesis: 1 warp at one column.** Static instructions barely change with warps (384, 390, 396 on Q8_0). Time per token rises with warps: 1 to 4 costs 0.64-2.66 ms per warp on 8 files; 4 to 8 costs 1.44-3.27 on Q8_0 and 5.10-13.00 on the others. A cost per warp fits the first; the jump at 8 is not explained. Not located.

**Located: `mmq` against `mmvq` at the same weights.** The two sums in double, each with its own activations, reproduce the kernels' difference to 4 digits, so it is in the activations. `mmvq`'s scale is `mmq`'s rounded to half, to the bit. On Q6_K and IQ4_XS no value differs and this is the whole 8.5e-5. On Q8_0, 2.4-7.8e-4 of values round differently, and those carry the rest: with the scale matched the difference stays 2.5-3.8e-4. Why values round differently on Q8_0 and not on Q6_K is not located; the code computes `roundf(x / d)` in one and `roundf(x * d_inv)` in the other.

**Partly located: rounding grows through the layers.** A change of 1e-7 at the first layer's output, on 4 files, against the same process unperturbed (identical to the bit). On quantized files the next layer moves 1.4e-5 to 1.3e-4, near sqrt(1e-7 / 127) = 2.8e-5, which is what 8-bit rounding of activations does; on BF16 7.3e-7. By the last layer quantized files reach 1.2-3.2e-2 and BF16 2.0e-3, and 1e-5 and 1e-3 give about the same. So activations' quantization is a first step of about 100-1,000x, as section 36 proposed, but growth continues without it, and the final level is not set by the size of the change. The BF16 result is the first evidence that this model amplifies on its own; KLD there stays small (section 31).

**Narrowed, not located: GPU against CPU on k-quants.** On Q8_0 the difference at the last layer is 1.5-1.7e-2; on Llama-3.2-1B Q8_0, the file with both runs, a change of 1e-7 alone gives 1.4e-2, so it needs no other cause there. On Qwen2.5-1.5B Q6_K and Q4_K_M it is 3.4-4.2e-2, and already 2.8-3.6e-2 at the first layer, against 4.8-6.8e-3 on Q8_0. So it starts inside the first layer. Llama-3.2-1B Q4_K_M: 6.6e-3 to 2.1e-2 at the first layer. The first hypothesis, one activation scale per 256 values on the CPU against 32 on the GPU, is withdrawn: forcing 256 on the GPU moves KLD from 0.012 to 0.015. An operation-level comparison inside the first layer was not done.

**Located, not a GPU cost: slow elapsed rounds.** 3 of 40, 3.6-3.7 s against 2.2 s, with the same clock. The extra 1.4-1.6 s falls in device start before the model loads, in 2 rounds, and after the last log line in 1. Decoding is not slower. The 5.3 s of earlier runs did not appear here.

**Not shown:** which operations `-ngl 0` sends to the GPU at `-b 8` (`GGML_SCHED_DEBUG=2` printed no assignments here).

**Failures kept:** S7's cause, S10's speed gain, S9's clock, S6's limit on BF16, S4's test.

~~**A lead, untested:** the fused idx8 kernels are 9.3-10.6 KiB at 48-56 registers, past the 5.6-8.3 KiB step, and `mmv_bf16` is 5.3 KiB at 40. That step is 1.39x and the fused kernel costs 1.39x (section 34). The match may be chance. The kernels also decode, so the test is to shrink the fused kernel under the step, with a known cost for what decoding adds.~~
*Corrected 2026-11-06, section 39: the step belongs to a loop's size in the probe, and the fused kernel's loop over groups is 1,656 bytes. The match was chance as far as these tests show. Its sizes are also wrong by the unit: 9,280-10,560 bytes are 9.1-10.3 KiB and 5,312 bytes 5.2 KiB, divided by 1,000 there.*

No default changed in this section. Tools: `GQZ_BENCH=6` (registers), `GQZ_BENCH=7` (code), `LLAMA_GQZ_LAYERS` and `LLAMA_GQZ_PERTURB` in `llama-gqz-prof`, `GQZ_Q8_1_SCALE_256` in `quantize.cu`, `results/generation/mm_scales.py`, `layers_compare.py`, `round20/kernel_resources.py`, `kernel_frames.py`.

## 39. The fused kernel's code size, and a check before renting (2026-11-06)

One GTX 1050 Ti, driver 560.94, CUDA 12.6, `model-bf16.gguf` and `model-idx8.gguf` (Qwen3-0.6B). Predictions S14-S15 in commit c7cea1b. Scripts `results/generation/run_z.sh`, `run_z2.sh`; data in `results/generation/round23/`. Measured unless labelled.

**The lead of section 38 does not hold.** It compared the size of a whole kernel with a step measured on a probe that is one loop.

- Static, `run_z.log`: `fused_mmvf_idx8_v3g16` is 9,728 bytes on sm_61. Its loop over groups of 16 weights is 1,656 bytes, with the slow lookup inside, its loop over one thread's block 3,352, and all it runs per pass 5,192. All are under the step at 5.6-8.3 KiB. `mmv_bf16` is 5,312 bytes, with a loop of 312 and 2,728 per tile. S14 held.
- `mmv_bf16` with 800 multiply-adds behind a branch never taken (`GQZ_MMV_PAD`, 0 by default) is 14,016 bytes; its inner loop stays 312 bytes and the tile's loop becomes 11,360. Same tokens. Time padded / not padded, median_token_ms of the last round per process, `s15_table.txt`:

| processes | minima | medians |
|---|---|---|
| first 5 pairs | 1.063 | 1.086 |
| next 15 pairs | 1.069 | 1.029 |

S15 missed in its first half: at most 1.03x was predicted and the 5 pairs written into it give 1.086x. Its other outcome, 1.2x or more, did not occur. Padded was slower in 12 of the 15 pairs, at the same clock. So code that never runs, placed inside the tile's loop, costs about 1.03-1.09x here, why not located, and this cannot give the fused kernel's 1.39x. Moving the fused kernel's rare paths out of its loops is not tried; at most this size of gain would be expected (estimate from this probe).

**One binary, same clock, two levels.** `mmv_bf16` unpadded gives 18.6-18.7 ms or 19.6-20.4 ms per token from one process to the next, and one at 22.08, at 1,683-1,695 MHz (`s15_table.txt`). Fully coded, in `run_z.log`, 25.9-29.0 ms. Within a process the 3 rounds agree to a median of 1.016x, largest 1.18x, the process at 22.08 (`run_z2.log`). Earlier runs on the same file were tighter, 18.68-18.78 over 5 processes (`round11/run_t.log`, `bf16_mmv`), so this is not always present. Not located. Hypothesis, withdrawn in section 41: the placement of memory per process. A difference under about 1.10x needs many processes in turn, and rounds within a process do not sample this.

**A clean build reproduces the working one.** llama.cpp 8f97d82da plus `llamacpp_gqz/gqz_stream.patch` in an empty tree, built for sm_61, 80, 86, 89 and 90 with CUDA 12.6: exit 0, 3,579 s on 4 cores for `llama-gqz-prof` and `llama-perplexity`. On the GTX 1050 Ti, 3 processes each, the same tokens as the working build on BF16, on all weights coded and on Llama-3.2-1B Q8_0 (`run_z.log`), at 18.6-18.8 against 18.2-18.7, 25.9-26.1 against 26.0-29.0, and 15.4-16.7 against 16.8-18.2 ms per token. This shows the code compiles for those architectures and the patch is complete on Pascal. It runs on none of the others yet.

Per architecture, static (`sass_clean_*.txt`, `run_z.log`): the fused kernel is 11,384-11,896 bytes on sm_80-90 with a loop over groups of 2,440-2,552 bytes; `mmv_bf16` 5,496-5,752 bytes. Their cost on those GPUs is unmeasured, and the probe's step is known only for Pascal.

**What is left to check on a rented GPU, not here.**

- sm_100 and later (RTX 5090, RTX PRO 6000, B200) need a newer CUDA than the 12.6 used here; a build for them is not tried.
- Thread and block counts in the patch were tuned on one GTX 1050 Ti (sections 32-37). The tables for `mmvq` and `mmq` above Pascal are llama.cpp's own. Each needs a sweep on that architecture.
- Run scripts hold this machine's folders; `C1p.txt` and `model-bf16.gguf` are not in this repo as files. Quantized models have revisions and SHA-256 in `results/model_sha256.txt`.
- Hardware counters in a RunPod container may be closed by the host (`bf16-exponent-compression/RENT_A_GPU.md`, section 4); no Pascal is offered (`runpod_gpus_2026-11-06.tsv`, prices of that day).

No default changed.

## 40. Blocks that do not fit, and the fused kernel's table (2026-11-06)

One GTX 1050 Ti, driver 560.94, Qwen3-0.6B, all weights coded, greedy, 128 tokens, median over processes in turn of each process's last round. Predictions W1-W6 (second series), X1-X6, Z1-Z3, Y1-Y5, results below them in `PREDICTIONS.md`. Data `results/generation/round24/` to `round28/`, scripts `run_aa.sh` to `run_ae.sh`. Measured.

**Default below Volta now: table of 11 bits, occupancy 6, blocks by the rule.** `round28/table.txt`, 8 processes in turn:

| per token | before: 12 bits, 24 blocks | now | now / before | now / same file's `.gguf` |
|---|---|---|---|---|
| `model-bf16` | 26.21 ms | 22.37 ms | 0.853 | 1.192 |
| `model-f16` | 26.38 ms | 22.47 ms | 0.852 | 1.198 |
| `model-f16n` | 58.62 ms | 36.60 ms | 0.624 | 1.957 |

Same tokens on all. `LLAMA_IDX8_CHECK=1` 0 wrong of 595,984,384 weights on the 3 files, in the build for sm_61 and in one for sm_61, 80, 86, 89, 90; a mutant reading one table bit fewer gives 452,414,750 wrong. KLD against llama.cpp -0.00000 on `model-bf16` and `model-f16` at batch 1 (`round28/run_ae.log`). Above Pascal nothing changes: sm_80-90 keep 2^12 entries (read from immediates, `round26/run_ac.log`) and 4 blocks per SM, and run on no GPU here.

**Located: a block launched past what fits costs far more than its share.** Tiles are assigned to blocks in advance (`tile += gridDim.x`), so a block that waits holds its tiles back and the launch ends late. This is the reading that fits; I did not instrument a launch. `model-f16n` has more slow tables, 25,088-26,624 bytes of shared memory on 169 of 197 tensors at 12 bits (`round25/shape_*.txt`), so 3 per SM fit and 24 blocks is 6 too many:

| `model-f16n`, 12 bits, blocks | 12 | 18 | 24 | 30 |
|---|---|---|---|---|
| ms per token | 59.51 | 45.04 | 58.93 | 51.13 |

On `model-bf16` at 12 bits, where 4 per SM fit, 30 blocks cost 1.276x against 24. So most of what section 35 could not locate in 3.17x was this: 58.93 falls to 45.04 with no change of kernel, and the model of lookups was not wrong about lookups, it had nothing on blocks. It remains 1.96x, where symbols of 5.6 bits against 2.6 are the obvious cost, not tested separately.

**Table size.** 12 to 11 bits takes 8 KiB per block off shared memory. Against 12 bits at 24 blocks on `model-bf16` (`round24/table.txt`, at 48 registers): 11 bits at 30 blocks 0.945, at 24 blocks 1.021; 10 bits at 30 blocks 0.967; 9 bits at 30 blocks 1.020; 13 bits at 12 blocks 1.420. So 11 bits costs lookups and gains through blocks. 14 bits does not fit the 48 KiB per block of this GPU.

**Registers.** `__launch_bounds__(256, 6)` gives 40 registers and no stack, so 6 blocks of 256 threads per SM: 22.32 ms against 25.38 at 48 registers with the rule. Occupancy 7 falls to 32 registers with 21 stack accesses: 25.41 ms at 42 blocks (`round27`). Registers come in steps here, 48, 40, 32. Unexplained: on `model-bf16` at 48 registers, the rule's 42 blocks on the 24 tensors at T of 192 was slower than 30 on all, 25.38 against 24.69 ms; at 40 registers 42 is the better of the two.

**What this reading closes in other paths, from the code only.** Decoding per layer launches one tile per block, so no block holds tiles back. `mmv_bf16` launches 4,608 threads, 24 blocks per SM at T of 32, under its limit of 32 there, and fewer at larger T.

The misses are in `PREDICTIONS.md`: I expected no gain from the table alone, and the first reading of 3.17x, that this was not its main cause, was wrong within the same run. No GPU other than this one is covered.

## 41. Input copies, and what is left of the fused kernel (2026-11-06)

One GTX 1050 Ti. Predictions AG1-AG3, AH1-AH2 and AF1-AF2 in `PREDICTIONS.md`. Data `results/generation/round29/`, `round30/`, `round31/`. Measured.

**Inputs queued, by default on CUDA.** At batch 1 llama.cpp copies 7 inputs per token, up to 4,096 bytes, each with two waits on an idle GPU: 41-115 us each with them, 1-26 us queued. Per token, 8 processes in turn: 0.991x on `model-bf16.gguf`, 0.987x on Llama-3.2-1B Q8_0, 0.993x all coded. Layers `cmp`-equal at 32 and 512 tokens of prompt, against a perturbed run that differs; same KLD; same tokens on 8 quantized files. It rests on CUDA's documented behaviour for pageable copies, checked here on one driver under WSL2. `LLAMA_GQZ_INPUT_ASYNC=0` restores the waits.

**What is left of the fused kernel is per weight.** `LLAMA_IDX8_PHASE` on `blk.1.`: whole minus `mmv_bf16` is about 6.4 us per million weights with an intercept near 0. So more work on tables or launches here cannot pay much.

**Rare paths.** `__builtin_expect` does not change the code. A `__noinline__` slow lookup takes the loop over groups from 1,664 to 1,472 bytes, at 1.002x. Neither is in the patch.

**The two levels of section 39 are not per process.** Over 10 processes the last rounds are 18.66-18.79 ms, and 2 single earlier rounds are 20.27 and 20.41 with the rest of their process at 18.7. That goes against memory placement per process, hypothesis withdrawn. Not located.

## 42. Q5_K on Pascal (2026-11-06)

One GTX 1050 Ti, Qwen3-0.6B quantized here to Q5_K_M and Q5_K_S from `model-f32.gguf` (SHA-256 prefixes in `round33/run_aj.log`), one model. Predictions AJ1, AK1-AK3 in `PREDICTIONS.md`. Data `results/generation/round33/` to `round35/`. Measured.

Section 37 gave Q5_K one warp from a shared list, not measured alone. Now measured, and given its own handover and threads:

- **One warp, one column:** 0.715x and 0.709x, 8.56 against 11.97 ms per token, 6 processes in turn. 2 to 8 columns 0.786-0.929x.
- **`mmq` from 5 columns, threads 128 up to J 32,** against that (`round35/table.txt`, 5 processes in turn): 5 columns 0.999-1.009x, 6 columns 0.928-0.942x, 8 columns 0.755-0.788x, 16 columns 0.901-0.921x, 32 columns 0.971-0.984x. 4 columns stays on `mmvq`, 1.005-1.013x. At 4 columns `mmq` is 1.07-1.08x.

Tokens differ between one warp and the others, stable within each, as on other quantized files (section 36). Nothing here tests the values: the arithmetic of `mmq` and `mmvq` is llama.cpp's, and section 37 measured how far apart they are on other types, not on Q5_K.

**Tried, no gain, not in the patch:** row scales read once in the k-quant `mmq` kernels. Code at J 64 moves by at most 64 bytes, as the compiler already holds them; time 0.991-1.011x (`round32/`). The layer comparison of that test did not run, because of an error in my script, and I did not repeat it since the change was dropped.

Types left at llama.cpp's table on Pascal, not measured: Q2_K, Q3_K, Q4_0, Q5_0 and others not named here.

## 43. The path on an Intel GPU (2026-11-07)

Celeron J3455 with HD Graphics 500 (Gen9, 12 EUs, 750 MHz), NEO 24.35, a machine shared with other services, one unit. llama.cpp 8f97d82da plus our patch, OpenCL backend, built elsewhere for SSE 4.2 with the OpenCL headers of the CUDA toolkit. Qwen3-0.6B, greedy, median over processes in turn of each process's last round. Predictions IN1-IN10, IO1-IO3, IP1-IP3, IQ1-IQ4 in `PREDICTIONS.md`; data and scripts in `results/intel/`. Measured unless labelled.

`results/intel/out_iq/table.txt`, 5 processes in turn:

| per token, one token at a time | ms | / llama.cpp's kernels | peak RSS, MiB |
|---|---|---|---|
| llama.cpp's kernels, `model-f16.gguf` | 250.59 | 1 | 2,040 |
| new kernels, same file (now the default on Intel) | 179.40 | 0.716 | 2,042 |
| all weights coded (`LLAMA_IDX8_CL=1`, `model-f16-idx8.gguf`) | 505.63 | 2.018 | 1,710 |

Same tokens on all three, and on 4 CPU threads, at 811-824 ms (`out_in1/run_in1.log`). KLD against llama.cpp's kernels -0.00000 for both at batch 1, at this printing. All weights through products by basis vectors, on the final kernel: 595,984,384 weights over 197 tensors, 0 wrong, 206 zero signs, 0 flushed; a mutant gives 160,465,351 of 161,873,920 wrong on 3 tensors.

**llama.cpp at this commit does not start on this GPU.** `kernels/mul_mm_q4_k_f32_l4_lm.cl` has an address space error under OpenCL 3.0, and the backend stops at load. The Q5_K kernel next to it has the line right. Fixed in our patch. This is the one compile failure we found over 183 kernels with the backend's options; 34 more need defines the backend passes, and were not compiled with them.

**Attention was 45% of GPU time here, against 6% on the GTX 1050 Ti** (`in3/kernels.txt`). Each head ended with 6 barriers on local memory per output vector. A sub-group reduction per component takes it from 110 to 40.5 ms per token. Keeping Q in registers, tried on top, takes it back to 88 ms.

**The product looks bound by memory.** Block reads, in SIMD16 since this GPU has none in SIMD32, take it from 134 to 129 ms. 1.19 GB of weights in 127 ms is 9.4 GB/s. A hypothesis: we did not measure this machine's bandwidth.

**The coded path is bound by reads per lane and lookups.** `gqz_fused_idx8`, SIMD16, one block of 64 weights per lane, tables in global memory, and a table of each block's first bit, 4 bytes per 64 weights, in place of a prefix sum over the sub-group. From 619 ms:

| change | ms, against the one before |
|---|---|
| sign and mantissa by 2 aligned reads, not `vload8` of bytes | 545, 0.88x |
| 32-bit bit buffers, not 64-bit | 605, 0.977x, taken alone |
| vector by 2 aligned `float4` | about 1.00x, taken alone |
| all three | 530, 0.855x of 619 |
| one 64-bit read, or one `float8` read | no gain |
| groups of 16 weights, not 8 | 506, 0.95x |

I expected the 64-bit buffers to be the cost, 0.85x or better, and they are not. The kernel is 92.6% of GPU time on the coded path before these changes.

**What this path is for here.** It costs 2.8x in time and saves 331 MiB of 2,042 on a machine with 3.4 GB of RAM, so memory, not speed. Plain F16 stays the choice when memory allows. Coded and CUDA differ in why: on the GTX 1050 Ti decoding adds 1.19x; here 2.8x. Hypothesis: the plain product is already bound by memory, and decoding is not.

**Limits.**
- ~~F16 only: `ggml-opencl` has no BF16 product.~~ *Corrected 2026-11-07: it takes BF16 files by converting weights to F16 at load, which changes them; section 44.* Shapes of 16, 32 or 48 blocks per row, as this model has.
- A batch of columns is one launch per column: a prompt of 128 tokens takes 45.39 s against 5.45 s, 8.32x. Nothing is decoded once for several columns, as `LLAMA_GQZ_LIVE=1` does on CUDA.
- The peak RSS includes the embedding decoded on the host, about 297 MiB (estimate: 155,582,464 weights of 2 bytes), not separated further.
- Q5_K_M runs at 0.844x with the attention change, 387 against 459 ms, 2 processes. Its total is 2.16x F16's; its product is untouched and not looked at.
- Containers (GQZ2) and the other quantized kernels on this GPU are not ported or measured. Times from other sessions on this machine are not comparable with these.

The same tree on CUDA after this work, on the GTX 1050 Ti: `results/intel/check_cuda.log`.

## 44. BF16 on the Intel GPU (2026-11-07)

Same machine as section 43, `model-bf16.gguf` and `model-idx8.gguf`, 5 processes in turn. Predictions BF1-BF4 in `PREDICTIONS.md`; data `results/intel/out_bf/`. Measured.

| per token | ms | / converted to F16 | peak RSS, MiB |
|---|---|---|---|
| plain, converted to F16 at load, llama.cpp's way (default) | 178.56 | 1 | 2,028 |
| plain, kept as BF16 (`GQZ_CL_BF16=1`) | 181.63 | 1.017 | 2,042 |
| all weights coded (`LLAMA_IDX8_CL=1`) | 512.55 | 2.870 | 1,710 |

Same tokens on all, and as the F16 file. All weights through basis vectors on the coded path: 595,984,384 over 197 tensors, 0 wrong, compared with BF16's values; a mutant gives all wrong on 3 tensors. On the plain kernels a mutant gives tokens all 0. KLD at batch 1 against this file on 4 CPU threads: 0.00006 on all three, 0.00000 for the CPU against itself.

**Converting to F16 costs nothing measurable on this model.** It changes 98,340 of 595,984,384 weights, 0.0165%, none above 7.6e-6 in magnitude, 377 to zero (`bf16_to_f16_loss.py`). BF16's mantissa fits F16's wherever the exponent fits. A model with more very small weights could differ; none was tried. So keeping BF16 is an option and off by default, and it adds a way to fail: an operation other than the product on those weights aborts, with a message.

**What this does give is the coded path for BF16 files,** at the same cost as F16 and with 331 MiB less than plain. It decodes to BF16's exact values, and F16's only where they are the same.

A prompt of 128 tokens: 5.40 s converted, 5.60 s kept as BF16, 46.15 s coded, one launch per column.

## 45. Ideas from Strata on the GTX 1050 Ti (2026-11-07)

One GTX 1050 Ti, Qwen3-0.6B. Predictions AM1-AM5, AN1-AN2 in `PREDICTIONS.md`; data `results/generation/round36/`, `round37/`. Sources and licences: `ATTRIBUTION.md`; Strata's own numbers are on other Pascal GPUs and were not reproduced. Ideas, written again here, no code copied. Measured.

**Now the default below Volta: a row's sum by shuffles in the fused kernels,** when a row fits a warp, with no partial sums in shared memory and no barrier per tile. `round37/table.txt`, 8 processes in turn:

| per token, all weights coded | before | now | now / before | now / same file's `.gguf` |
|---|---|---|---|---|
| `model-bf16` | 22.23 ms | 21.27 ms | 0.957 | 1.145 |
| `model-f16` | 22.38 ms | 21.51 ms | 0.961 | 1.161 |
| `model-f16n` | 36.54 ms | 33.71 ms | 0.923 | 1.820 |

Same tokens. 0 wrong of 595,984,384 weights on all 3 files; a mutant that stops the reduction a step early gives 253,951,905 wrong. KLD against llama.cpp -0.00000 on 2 files at batch 1. Less shared memory also takes 97 tensors of `model-f16n` from 30 to 36 blocks by the rule of section 40. Code grows from 9,792 to 11,072 bytes, against section 39's view that this size alone costs little. In the build for 5 architectures only sm_61's kernel changes: sm_80-90 have the instruction counts of section 39.

**Tried, slower, out of the patch** (`round36/table.txt`, 6 processes in turn):

| change | result |
|---|---|
| shuffles in `mmv_bf16`, `mmv_f16` | 1.040x, 1.050x |
| fused table from global memory, 11 bits | 1.196x |
| the same, 12 bits | 1.202x |
| the same, 12 bits, with shuffles | 1.191x on BF16, 1.138x on `model-f16n` |

Tables in global memory gave no change on a P100 according to Strata, and cost 1.2x here, with this kernel on this GPU.

**cuBLAS's choice of kernel with FP16 operands, on a P40 with cuBLAS 12.4, does not show here** over 14 prompt sizes of 128 to 4,000 tokens with cuBLAS 12.6: F16 / F32 falls from 1.153x to 1.007-1.015x, with no two levels. Strata sampled 76 sizes, so one between ours is not excluded. In the same table all three files take 0.77-0.79 ms per token at 896 tokens and 0.65-0.68 at 1,024. Not located.

Not tried: their dequantization with one thread per 8 values, and the interleaved product by shape (`LLAMACPP_MARGINS.md`).

## 46. Dequantizing on the cuBLAS path (2026-11-07)

One GTX 1050 Ti, Qwen2.5-1.5B, `LLAMA_MMQ_OFF=1`, `-ub 512`, a wait around each part (`GQZ_CUBLAS_TIME`), 3 processes in turn. Predictions AP1-AP2. Data `results/generation/round38/`.

| file, prompt of 512 | `mmq` ms | cuBLAS ms | / `mmq` | dequantizing's share | / `mmq` without it, estimate |
|---|---|---|---|---|---|
| Q6_K | 509.1 | 789.2 | 1.550 | 10.4% | 1.389 |
| Q4_K_M | 482.9 | 822.3 | 1.703 | 14.5% | 1.455 |
| IQ4_XS | 451.0 | 854.1 | 1.894 | 19.0% | 1.533 |
| Q8_0 | 382.9 | 811.3 | 2.119 | 13.4% | 1.835 |

At 128 tokens the shares are 25.6-40.1% and the estimates 1.63-2.15x. So on this GPU the cuBLAS path loses in the product, not in dequantizing, and a faster dequantization, as Strata has on a P40 (`ATTRIBUTION.md`), would not change the choice of `mmq`. Not ported. Here Q6_K dequantizes 3.8 G values of 2 bytes in about 221 ms, 34 GB/s (estimate from those totals), against their 10 GB/s before their change, another kernel on another GPU.

## 47. Keeping the GPU awake; attention's share of prompts (2026-11-07)

One GTX 1050 Ti (driver 560.94, WSL2), repo commit 9d87f7b. Predictions AQ1-AQ4. Data in `results/generation/round39/` (`run_aq.sh`, `run_aq4.sh`, `run_aq.log`, `run_aq4.log`, `clock.csv`). The idea comes from Miner Llama (`ATTRIBUTION.md`); the code is ours: `LLAMA_GQZ_KEEPALIVE=1` starts a thread that launches a one-thread kernel spinning 50 ms on `%globaltimer`, again and again, on a stream of the lowest priority, and reports the clock it saw.

**Keep-alive.** Generation of 128 tokens, median ms per token in the first timed round (round 0) of the first process of each; the run was stopped there, as each keep-alive process took 20-45 minutes.

| file | off | on | on / off |
|---|---|---|---|
| `model-bf16.gguf` (Qwen3-0.6B) | 18.382 | 8,740.918 | 475.5 |
| Llama-3.2-1B Q8_0 | 15.173 | 7,553.321 | 497.8 |
| Gemma-2-2B Q4_K_M | 27.082 | 9,860.244 | 364.1 |

Gemma "on" finished only round 0. Same tokens on and off for the two finished files. With it on, the SM clock read by the kernel was 1,682-1,683 MHz in every sample; `nvidia-smi` read 1,708 MHz in 7,565 of its 7,634 one-second samples over the whole run. So the clock stays up, but the model's kernels wait behind the spinning one. Hypothesis, not tested: under WSL2 (WDDM) kernels of two streams of one process do not run at once here, and stream priority does not reorder launches already queued; a 50 ms kernel then delays each node. A shorter spin or a pause between launches was not tried. Off by default.

Without keep-alive (round 0): all coded `model-idx8.gguf` 21.047 ms, Llama-3.1-8B Q4_K_M with 10 layers on the GPU 117.791 ms; the same as the previous rounds.

**Prompt of 512 tokens, share of node time** (`LLAMA_PROF=1 GGML_CUDA_PROF=1`, a wait after each node, so read shares only; round 1, `prof_*.err`, `PROF prompt1 node` lines):

| file | MUL_MAT | FLASH_ATTN_EXT | RMS_NORM | ADD | GLU | others |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q6_K | 80.7% | 9.7% | 1.3% | 3.6% | 3.1% | 1.5% |
| Qwen2.5-1.5B Q4_K_M | 79.6% | 10.4% | 1.4% | 3.6% | 3.4% | 1.5% |
| Qwen3-0.6B BF16 | 65.6% | 20.0% | 8.7% | 2.4% | 2.1% | 1.1% |

Attention is under the 30% we set as the threshold for writing a kernel, so none was written. On the BF16 file normalization (Qwen3 normalizes Q and K per head) is 8.7%.

## 48. Attention's share of longer prompts (2026-11-08)

One GTX 1050 Ti (driver 560.94, WSL2), repo commit 55e1f4c, `run_ar.sh`, `-c 4096 -ub 512`, same profiler as section 47 (a wait after each node, so read shares only), round 1 of 2. SM clock under load 1,556-1,708 MHz (`clock.csv`, 1 s samples, most at 1,607-1,620), lower than the 1,708 MHz of short runs; it moves absolute times by up to 9%, shares less. Predictions AR1-AR4. Data in `results/generation/round40/`.

| file | prompt | node ms | attention ms | attention | MUL_MAT |
|---|---|---|---|---|---|
| Qwen2.5-1.5B Q6_K | 512 | 533.4 | 53.1 | 10.0% | 80.5% |
| | 1,024 | 1,108.5 | 149.8 | 13.5% | 77.4% |
| | 2,048 | 2,501.2 | 488.7 | 19.5% | 72.1% |
| | 4,000 | 5,458.5 | 1,547.2 | 28.3% | 64.0% |
| Qwen2.5-1.5B Q4_K_M | 512 | 537.2 | 56.0 | 10.4% | 79.5% |
| | 1,024 | 1,084.3 | 148.0 | 13.6% | 75.6% |
| | 2,048 | 2,375.2 | 483.1 | 20.3% | 71.1% |
| | 4,000 | 5,311.7 | 1,554.1 | 29.3% | 62.5% |
| Qwen3-0.6B BF16 | 512 | 368.2 | 73.7 | 20.0% | 65.9% |
| | 1,024 | 878.0 | 237.5 | 27.0% | 60.2% |
| | 2,048 | 1,921.2 | 677.4 | 35.3% | 53.0% |
| | 4,000 | 4,523.0 | 2,155.4 | 47.7% | 43.2% |

From 512 to 2,048 tokens attention time grows 8.6-9.2x, not the 16x of the work (keys times queries). So attention per unit of work is about 1.7x faster at 2,048 than at 512 (estimate from these two ratios): a fixed cost per launch or tile weighs more on short key ranges. Our projection from 512 tokens held efficiency constant and so overstated every share.

Estimate, not measured: an attention kernel twice as fast as the current one would cut a 2,048-token prompt by 9.8-10.2% on the quantized files and 17.7% on BF16; at 4,000 tokens by 14.2-14.7% and 23.9%. Its first target would be that fixed cost at short ranges, which section 47's 512-token shares already contain.

Review of the kernel (2026-11-08, from reading the code at llama.cpp 8f97d82da and fitting the table above; estimates, nothing new run). On cc 6.1 prompts go to `flash_attn_tile` with the FP32 configuration (`fast_fp16_available` excludes cc 610): head 128, 32 queries per block, 256 threads, 64 keys per step. Qwen2.5 (6 query heads per KV head) takes 2 of them per block; Qwen3 (2 per KV head, at or under 4) takes none past 16 queries. The tile path is launched without stream-k, so the key range is split across at least `max_blocks_per_sm` blocks (`parallel_blocks`) plus a combining pass. Keys stop per tile at `KV_max`, rounded to 256 (`FATTN_KQ_STRIDE`).

A fit of attention time = a·n + b·n² over the four lengths (least squares; misses the 512 point by 1-17%): a = 70-74 us per token on the Qwen2.5 files and 114 on BF16; b = 78-80 ns per token² and 106. The part that grows with n² runs at 1.08-1.10 TFLOP/s of useful work (n²/2 query-key pairs, 4·128 operations per pair per head), about 43% of the card's FP32 peak at 1,620 MHz (768 lanes × 2). The part linear in n is 64-79% of attention time at 512 tokens, 48-51% at 1,024, 30-34% at 2,048 and 18-21% at 4,000. Candidates for it, not separated: keys computed past the causal limit up to the 256 rounding (about 112 per query on average by our count, which would explain about a quarter of a), each block's fixed work against only a few 64-key steps at short ranges, and the split with its combining pass. A test that would separate them: force `parallel_blocks` to 1 and the rounding to 64, each alone, at 512 and 2,048 tokens.

## 49. Scanning the causal mask on 512-token batches (2026-11-08)

One GTX 1050 Ti (driver 560.94, WSL2), repo commit bde2cf4, `run_as.sh`. Predictions AS1-AS4. Data in `results/generation/round41/`. Change in `fattn-common.cuh` (`gqz_stream.patch`): upstream computes `KV_max`, the last key block a query tile can see, only for batches of 1,024 queries or more, so with `-ub 512` every query of a prompt reads every key of the cache and the mask throws away the ones past it. On GPUs before Volta we scan from 64 queries, in steps of 64 keys instead of 256, and the scan stops at the mask's last row (the mask has no padding rows; upstream's scan can read past it when the batch is not a multiple of the tile). `GQZ_FA_SCAN_MIN`, `GQZ_FA_STRIDE` and `GQZ_FA_PB_MAX` override; "up" below is `GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256`.

Exactness, one 2,048-token chunk in batches of 512, new against "up" (`kl_*_new.log`): mean KLD 0.000000 on the three files, |KLD| at most 0.000053, same top token 100%. Not bit-identical: the base file stores log-probabilities rounded, and the split of keys between blocks changes with the scan, which changes the order of sums. A mutant that stops one 64-key step early gives NaN on all three files (the first query sees no key).

Prompt time without the profiler, median of 6 rounds (2 processes of 3), ms, and ratios to "up". SM clock 1,493-1,708 MHz, median 1,556 (`clock.csv`).

| file | prompt | up ms | scan, steps of 256 | new (steps of 64) | new + `GQZ_FA_PB_MAX=1` | up + `GQZ_FA_PB_MAX=1` |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q6_K | 512 | 536.6 | 0.971 | 0.953 | 0.936 | 0.973 |
| | 2,048 | 2,362.6 | 0.979 | 0.966 | 0.952 | 0.987 |
| | 4,000 | 5,248.4 | 0.976 | 0.963 | 0.958 | 0.990 |
| Qwen2.5-1.5B Q4_K_M | 512 | 498.9 | 0.966 | 0.964 | 0.954 | 0.993 |
| | 2,048 | 2,245.1 | 0.970 | 0.954 | 0.948 | 0.991 |
| | 4,000 | 5,023.0 | 0.975 | 0.961 | 0.953 | 0.985 |
| Qwen3-0.6B BF16 | 512 | 368.4 | 0.974 | 0.914 | 0.898 | 0.978 |
| | 2,048 | 1,834.7 | 0.943 | 0.917 | 0.907 | 0.974 |
| | 4,000 | 4,504.8 | 0.960 | 0.939 | 0.928 | 0.990 |

The scan in steps of 64 takes 3.4-8.6% off a prompt. Not splitting the key range across blocks takes another 0.6-1.9% in all nine cases; prompts here have 192-256 output tiles for 12 blocks at once, so the split adds a combining pass and no occupancy. It is not a default yet: at batch 1 the split is what fills the GPU (section 50).

## 50. One block per output tile on large attention grids (2026-11-08)

Same GPU, repo commit 86df5da, `run_at.sh`, `run_at2.sh`, `run_at3.sh`. Predictions AT1-AT3. Data in `results/generation/round42/`. Change: before Volta, when the grid has at least 4 waves of output tiles, the key range is not split (`parallel_blocks` 1, no combining pass); `GQZ_FA_PB_MAX=-1` restores section 49's choice ("s49"). At batch 1 the grids here have 6-8 tiles for 12 blocks at once, so generation takes the same path as before.

Prompt time, median of 6 rounds, ms. SM clock 1,493-1,708 MHz, median 1,582.

| file | prompt | s49 | new | new / s49 |
|---|---|---|---|---|
| Qwen2.5-1.5B Q6_K | 512 | 506.3 | 496.3 | 0.980 |
| | 2,048 | 2,279.5 | 2,228.2 | 0.978 |
| | 4,000 | 5,038.9 | 4,927.5 | 0.978 |
| Qwen2.5-1.5B Q4_K_M | 512 | 497.8 | 472.4 | 0.949 |
| | 2,048 | 2,098.2 | 2,113.2 | 1.007 |
| | 4,000 | 4,783.1 | 4,747.9 | 0.993 |
| Qwen3-0.6B BF16 | 512 | 336.7 | 329.0 | 0.977 |
| | 2,048 | 1,693.4 | 1,654.7 | 0.977 |
| | 4,000 | 4,178.7 | 4,160.0 | 0.996 |

Generation (128 tokens after 32): same tokens; medians 1.004-1.015x s49, on the same code path, with s49 always run first in each pair; we read this as drift, not tested.

Exactness. Against upstream's behaviour, BF16 stays exact (mean KLD 0.000000, same top 100%), but the Qwen2.5 files do not: mean KLD 0.001574 (Q6_K) and 0.006407 (Q4_K_M), same top 98.0% and 96.1%. Upstream's own single-block path gives the same (`GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=1`: 0.001574), and splits of 2 and 3 agree with upstream to 0.000047 (`run_at2.log`). Against a CPU reference (no CUDA device visible, `run_at3.log`) on Q6_K, one block gives mean KLD 0.010860 ± 0.000301 and the split 0.010956 ± 0.000300, so neither is further from the CPU. A split adds partial sums in a different order; on files whose activations are quantized for the product, that rounding moves later quantization steps (section 36), which BF16 does not have. Kept as default.

Prompt time from upstream's behaviour to sections 49 and 50 together, estimate from multiplying the two medians: 0.915-0.961x on the quantized files at 512, 2,048 and 4,000 tokens, 0.893-0.935x on BF16.

## 51. Long prompt, long context, prompt on a long context (2026-11-08)

One GTX 1050 Ti (driver 560.94, WSL2), repo commit 7dfec26, sections 49-50 in, `run_au.sh`, `-ub 512`. Predictions AU1-AU5. Data in `results/generation/round43/`. `llama-gqz-prof -depth N` puts N tokens of the text in the memory, untimed, before the timed prompt. A: a 4,096-token prompt. B: 128 tokens generated after 4,064 + 32 tokens; B0: the same after 32. C: a 512-token prompt on 4,096 tokens already there; C0: the same from empty. Times without the profiler, median of 6 rounds (2 processes of 3); shares with it (a wait after each node), round 1.

| | Q6_K | Q4_K_M | BF16 |
|---|---|---|---|
| A, prompt ms | 5,100.6 | 4,814.2 | 4,174.4 |
| A, attention share | 25.5% | 26.4% | 44.4% |
| B, ms per token | 20.677 | 17.886 | 23.440 |
| B0, ms per token | 18.118 | 15.319 | 18.837 |
| B / B0 | 1.141 | 1.168 | 1.244 |
| C, prompt ms | 799.0 | 777.8 | 796.3 |
| C0, prompt ms | 498.5 | 465.0 | 326.1 |
| C / C0 | 1.603 | 1.673 | 2.442 |
| C, attention share | 41.0% | 42.5% | 61.7% |
| C with upstream's behaviour / ours | 1.047 | 1.049 | 1.045 |

`llama-bench -d 4096 -fa 1` (`bench_*.md`) agrees with C within 1.9% on the three files and with B within 0.4% on the quantized files; on BF16 its generation at depth 4,096 has a spread of ±11.25 tokens/s, and its mean is 14% slower than B.

Where the time goes (estimates from these numbers):
- Prompts on a long context are bound by the attention kernel's arithmetic. In C it does 512 × 4,352 query-key pairs at 1.15 TFLOP/s (Q6_K) and 1.04 (BF16) of useful work (attention time from the profiled share), the same rate as section 48's fit: 47% and 42% of the FP32 peak at this run's median clock, 1,594 MHz (`clock.csv`; 768 lanes × 2). The configuration for this case on cc 6.1 (`fattn-tile.cuh`, FP32 table, 32 columns: 256 threads, 2 blocks per SM, 64 keys per step, 64 per load) is the only one tried.
- Generation on a long context is bound by reading the KV cache. B - B0 is 2.559 ms per token on Q6_K, 2.567 on Q4_K_M and 4.603 on BF16, for 4,064 more positions: 116.5 MB of K and V on Qwen2.5 (28 KiB per position), 466.1 MB on Qwen3 (112 KiB). Read once, that is 45.5 GB/s on Qwen2.5 and 101 GB/s on Qwen3, against the card's 112 GB/s. Qwen2.5 has 6 query heads per KV head; the tile kernel groups them by 2 (`ncols2`, which must divide 6 and be a power of 2), so it reads each KV head 3 times: 137 GB/s counted that way, above the card's rate, so part comes from L2. Hypothesis, not measured.
- The profiler's shares for generation are not used: with a wait after each of about 700 nodes per token, small nodes (norm, rope) weigh 9-16% there.

## 52. Parameters of the tile attention kernel for prompts (2026-11-08)

Same GPU, repo commit 502f87d, `run_av.sh`, SM clock median 1,582 MHz (`clock.csv`). Predictions AV1-AV4. Data in `results/generation/round44/`. The FP32 entry for head 128 and 32 columns (prompts on cc 6.1) as (threads, blocks per SM in `__launch_bounds__`, keys per step, keys per load); C and C0 as in section 51; median of 6 rounds, ratio to the base (256, 2, 64, 64).

| variant | Q6_K C | Q6_K C0 | Q4_K_M C | Q4_K_M C0 | BF16 C | BF16 C0 |
|---|---|---|---|---|---|---|
| base, ms | 819.6 | 477.7 | 762.7 | 462.9 | 772.3 | 317.6 |
| v2 (256, 2, 32, 128) | 1.094 | 1.041 | 1.104 | 0.996 | 1.095 | 1.004 |
| v4 (128, 4, 64, 64) | 1.493 | 1.070 | 1.541 | 1.045 | 1.713 | 1.087 |
| v5 (256, 3, 64, 32) | 0.981 | 1.028 | 1.038 | 0.998 | 1.032 | 1.022 |
| v6 (512, 1, 64, 64) | 1.145 | 1.044 | 1.213 | 1.020 | 1.280 | 1.041 |

v1 (256, 2, 128, 64), v3 (256, 2, 64, 128) and v7 (128, 3, 64, 128) build but do not launch: `cudaOccupancyMaxActiveBlocksPerMultiprocessor` returns 0 (`GGML_ASSERT(max_blocks_per_sm > 0)`), as their shared memory passes the 48 KiB a block can have. No variant is faster than the base in more than one of the six cases; the base stays. The kernel's 42-47% of peak (section 51) is not a matter of these four numbers; what is left is the kernel's structure, not measured here.

## 53. Groups of 6 query heads for one-query attention (2026-11-08)

Same GPU, repo commit b2b73d3, `run_aw.sh`, `run_aw2.sh`, SM clock median 1,645 MHz (`clock.csv`). Predictions AW1-AW4. Data in `results/generation/round45/`. Change (`fattn-tile.cuh`): with one query and exactly 6 query heads per KV head (Qwen2.5-1.5B), one block takes the 6 heads of a KV head (6 warps, one column each; new FP32 and FP16 table entry for 6 columns: 192 threads, 4 blocks per SM, 64, 64), instead of 3 blocks of 2 heads that each read the KV head (section 51). Before Volta by default; `GQZ_FA_G6=0` restores the groups of 2 ("g0").

Exactness, perplexity in batches of 1 token over 1,024 tokens (the only case that takes the path): new against g0, mean KLD 0.001791 (Q6_K) and 0.001740 (Q4_K_M), same top 96.3% and 97.5%: the rounding of section 50 again. Against a CPU reference, new 0.012235 ± 0.000426 and g0 0.012233 ± 0.000442 on Q6_K, 0.011541 ± 0.000391 and 0.011503 ± 0.000374 on Q4_K_M: no further from the CPU. A mutant that reads the other KV head in this path gives mean KLD 6.73 and 6.85. BF16 (2 heads per KV head, not taken): KLD 0.000001 against g0, the mutant the same.

Generation, `llama-gqz-prof`, median ms per token of 6 rounds; B = 128 tokens after 4,064 + 32, B0 = after 32 (section 51):

| file | B g0 | B new | ratio | B0 g0 | B0 new | ratio |
|---|---|---|---|---|---|---|
| Q6_K | 20.300 | 19.546 | 0.963 | 18.210 | 17.919 | 0.984 |
| Q4_K_M | 17.373 | 16.492 | 0.949 | 14.918 | 14.933 | 1.001 |
| BF16 | 22.910 | 22.867 | 0.998 | 18.541 | 18.559 | 1.001 |

`llama-bench -d 4096 -n 128`, 10 samples each in JSON (`run_aw2.log`): medians 49.23 to 52.02 tokens/s on Q6_K (time 0.946x), 57.23 to 60.88 on Q4_K_M (0.940x). Samples near 23 tokens/s appear on both paths (3 of 40), so the ±13-16 tokens/s of the first `llama-bench` run (`bench_*.md`) is not the new path.

In B the 4,064 extra positions cost 1.63 ms (Q6_K) and 1.56 ms (Q4_K_M) per token with groups of 6, against 2.09 and 2.46 with g0 (B - B0 of this table; section 51 had 2.56 for both). Read once, 116.5 MB in 1.56-1.63 ms is 71-75 GB/s, against 112 for the card: some margin left (estimate). The tokens differ between g0 and new on the quantized files at 4,064 positions and on Q6_K at 32, as the KLD above expects.

## 54. A new FP32 attention kernel for prompts on Pascal: not faster (2026-11-08)

One GTX 1050 Ti, standalone microbenchmark (`results/generation/fa_pascal/`, `fa_bench_v1.cu` to `fa_bench_v4.cu`, logs `run_ax*.log`, `build*.log`), repo commit 303b09c for v1, nvcc 12.6 `-O3 -arch=sm_61`, SM clock 1,708 MHz read once after the runs (weaker than a log during them). Predictions AX1-AX2. Each version is checked against a plain FP32 kernel on random data (512 queries; F16 K and V; head 128; causal by position) and timed with CUDA events, median of 20. The bar, set before the run: 1.4 TFLOP/s of useful work, 1.25x the tile kernel's best in case C (1.04-1.15, section 51).

| version | change | 512 on 4,096, heads 12/2 | 16/8 | 512 from empty, 16/8 | registers, shared |
|---|---|---|---|---|---|
| v1 | 64 queries × 16 keys per step, 128 threads, Q transposed in FP32 in shared memory, K and V converted once per step, tiles 4×2 (scores) and 4×16 (output) | 0.607 | 0.593 | 0.499 | 127, 44 KiB |
| v2 | padding of K (17) and P (68) against bank conflicts | 0.650 | 0.621 | 0.545 | 128, 44.75 KiB |
| v3 | 16-byte loads of K and V, the next step prefetched into registers | 0.972 | 0.963 | 0.786 | 145, 44.75 KiB |
| v4 | 32 keys per step, tiles 4×4, K swizzled instead of padded, P passed by warp shuffles | 0.611 | 0.615 | 0.555 | 176, 48 KiB |

TFLOP/s of useful work (query-key pairs inside the causal mask, 4·128 operations per pair per head). Max absolute error against the reference 3.0e-7 to 4.8e-7 for every version (largest output 0.135-1.000); the mutant (one key step fewer) gives 8.9e-3 to 1.6e-1.

The best, v3, is 0.85-0.93x the tile kernel's rate in llama.cpp (not the same harness: there the rate comes from profiled node times and includes the mask). Two blocks of 4 warps per SM is what 44-48 KiB of shared memory allows (the 48 KiB per block of cc 6.1 caps the tiles: section 52's v1, v3, v7 did not launch); with 8 warps per SM, the 4 barriers per step and the latency of shared loads are not hidden. v3's prefetch gave 1.5x; v4's larger score tiles were lost to the shuffles that replace the shared P (128 per thread per step, each waiting on the previous). What was not tried: Q in F16 in shared memory to free 16 KiB (a conversion per operand on a GPU whose F16 rate is 1/64), and double buffering, which does not fit beside Q in 48 KiB. Stopped at the bar; not taken to llama.cpp.

## 55. Qwen2.5-1.5B-Instruct in BF16, plain and all weights coded (2026-11-08)

One GTX 1050 Ti (driver 560.94), repo commit 143210c, `results/generation/run_ay2.sh`, SM clock median 1,594 MHz under load (range 1,506-1,695, `clock.csv`, local time UTC+1). Predictions AY1-AY6. Data in `results/generation/round46/gen52/`. Model: Qwen/Qwen2.5-1.5B-Instruct at revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 (ATTRIBUTION.md), BF16 GGUF 3,093,668,992 bytes, idx8 GGUF 2,085,294,720 bytes (SHA-256 in `run_ay2.log`). Plain = BF16 file; coded = idx8 file with `LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1`.

Size and exactness (measured): idx8 / BF16 = 67.41%. `llama-idx8-check` on the CPU: 197 tensors equal, 0 differ (1,543,569,408 weights). `LLAMA_IDX8_CHECK` on the GPU: 197 tensors, 0 wrong. KLD of coded against plain, batches of 1 token over 512 tokens: mean 0.000002, max 0.000066, same top 100.000%. Generated tokens equal in every case (hashes in `run_ay2.log`).

GPU memory for weights (measured, `*.err`): plain 2,944.68 MiB; coded 2,076.86 MiB (store 1,987.06 + shared decode slot 89.25 + 0.55). Difference 867.82 MiB (0.847 GiB). *Corrected 2026-11-09 (section 72): the store figure counts the bytes used, not the device memory taken. The store's allocator of the time left the tail of a 16 MiB block unused whenever a request did not fit, and reserved 3,223.28 MiB for these 1,987.06 MiB; with the slot, coded took about 368 MiB more device memory than plain, not 867.82 less. With the allocator of section 72 it reserves 1,999.24 MiB (coded 2,089.04 MiB, 855.64 less than plain). The timings here are not affected: peak memory stayed under the 4,096 MiB (3,824 MiB in section 72's rerun of the old allocator).* The token embedding (445.12 MiB) stays in host memory on both paths. KV cache 119.00 MiB at 4,352 positions, compute buffer 313.02 MiB on both.

`llama-gqz-prof`, median of 6 rounds (2 processes × 3); B0 = 128 tokens after 32, B = after 4,064 + 32 (context 4,352), C0 = prompt of 512 from empty, C = prompt of 512 after 4,096 (section 51):

| case | plain | coded | coded / plain |
|---|---|---|---|
| B0 generation, ms per token | 42.515 | 54.520 | 1.282 |
| B generation | 41.201 | 56.146 | 1.363 |
| C0 generation (after 512) | 42.469 | 57.939 | 1.364 |
| prompt of 32 (B0), ms | 160.324 | 274.132 | 1.710 |
| C0 prompt of 512, ms | 777.074 | 900.120 | 1.158 |
| C prompt of 512 on 4,096, ms | 1,083.613 | 1,229.340 | 1.134 |

Plain B0 has two levels across processes (42.1-43.3 in 4 rounds, 39.5 in 2), so plain B / B0 = 0.969 says less than the spread; coded B / B0 = 1.030. Plain BF16 `ffn_down` (rows of 8,960) goes through llama.cpp's own BF16 path since the fix below; the other matrices use our `mmv_bf16`.

Against Qwen3-0.6B (section 38: all coded 1.41x at batch 1): 1.28-1.36x here. Prompts cost more coded than predicted: each prompt still decodes every layer once (1,987.06 MiB of idx8 store), +123.05 ms (C0) and +145.73 ms (C) over 512 tokens.

Failures on the way (2026-11-08), kept in `round46/`:
- First try (`gen51_try1`, commit a92f900): `mmv_bf16` asked for 1,120 threads per block on `ffn_down` (the lcm rule over rows of 8,960), above CUDA's 1,024; the guard only covered the non-default thread count, and Qwen3-0.6B never reached it. Fix in `idx8-live.cu`: return to llama.cpp's path when T > 1,024 (patch at commit 2500f1f). The script also lacked a build step (added).
- The first try was not stopped before the second started (`gen51_mixed`, commit 2500f1f): both ran on one GPU and wrote the same files, giving 1.9-2.5 s per coded token. Those timings are not used. `run_ay2.sh` refuses to start beside another run.
- Two starts of `run_ay2.sh` died during the GPU check: the WSL distribution restarts when no session is attached (its systemd stopped starting at 14:02 UTC), and `nohup setsid` did not keep it alive. The run that counts was held inside an open ssh session (`run_ay2.log` records each start).

## 56. MoE and larger-than-GPU models with the current patch (2026-11-08)

One GTX 1050 Ti (4 GiB), host 23 GiB in WSL, repo commit 5ece091, `results/generation/run_az.sh`. Predictions AZ1-AZ4. Data in `results/generation/round47/gen53/` (log `run_az.log`, `llama-bench` JSON per line in `bench_*.jsonl`). Models (ATTRIBUTION.md): ibm-granite/granite-3.1-1b-a400m-instruct (MoE, 32 experts, 8 per token), Qwen/Qwen3-1.7B (dense), allenai/OLMoE-1B-7B-0125-Instruct (MoE, 64 experts, 8 per token). The patch had no MoE kernel yet: a coded expert tensor (`MUL_MAT_ID`) is decoded whole, every expert, with its layer.

Exactness (measured): idx8 / BF16 = 67.40% (granite), 67.48% (Qwen3-1.7B), 67.21% (OLMoE). CPU check: 169, 198 and 114 tensors equal, 0 differ. GPU check (`LLAMA_IDX8_CHECK`): granite 97 tensors, Qwen3-1.7B 197, 0 wrong; it covers only the tensors of the fused product, so granite's 72 expert tensors were not checked on the GPU (section 57 adds them). KLD of coded against plain, batches of 1 over 512 tokens: granite mean 0.000082, max 0.004236, same top 99.216%; Qwen3-1.7B mean 0.000000, max 0.000058, same top 100%; OLMoE (experts in host memory, decoded at load) mean -0.000001, max 0.000042, same top 100%. Granite's coded and plain tokens are equal over 64 generated (`tok_*`); why its KLD is above the others' was not located (hypothesis: different summation order in the expert products of a layer decoded into the slot against llama.cpp's own path, amplified by routing).

`llama-bench -p 512 -n 128 -d 0,4096 -r 3 -fa 1`, tokens per second (mean ± sd of 3):

| model, configuration | prompt 512, d0 | gen 128, d0 | prompt 512, d4096 | gen 128, d4096 |
|---|---|---|---|---|
| granite plain, run 1 / 2 | 974.6 / 965.8 | 46.2 / 36.6±11.2 | 685.5 / 681.6 | 34.6±10.1 / 42.0 |
| granite coded, run 1 / 2 | 794.2 / 809.0 | 7.30 / 6.90 | 553.7 / 598.1 | 7.22 / 6.81 |
| Qwen3-1.7B plain, -ngl 99 | 602.0 | 20.06 | 112.3±34.4 | 0.83 |
| Qwen3-1.7B plain, -ngl 26 | 584.8 | 15.72±3.56 | 371.4 | 12.47 |
| Qwen3-1.7B plain, -ngl 22 | 546.1 | 14.18 | 364.1 | 8.93 |
| Qwen3-1.7B plain, -ngl 18 | 492.6 | 13.12 | 347.0 | 7.17 |
| Qwen3-1.7B coded, -ngl 99, run 1 / 2 | 540.5 / 548.0 | 16.51±3.45 / 16.38±3.40 | 366.7 / 367.6 | 15.41±3.03 / 15.26±3.03 |
| OLMoE plain, experts in host (`-ot exps=CPU`) | 153.4±51.8 | 11.73 | 146.5±49.6 | 9.85 |
| OLMoE coded file, no live (decoded at load), same | 184.9 | 10.31 | 177.8 | 10.07 |
| OLMoE coded, live, same | 151.3±54.0 | 8.72 | 177.2 | 9.73 |
| OLMoE coded, live, -ngl 6 | 45.7 | 2.58 | 44.2 | 2.18 |
| OLMoE plain, -ngl 4 | 157.9±57.6 | 13.46 | 175.3 | 4.90 |

- granite: coded generation is 6.1x plain (`llama-gqz-prof`: 130.1-134.7 against 21.4-21.6 ms per token): every token decodes every expert of every layer. Prompts 1.19-1.24x.
- Qwen3-1.7B: plain with every layer on the GPU does not fail at load; at depth 4,096 it falls to 0.83 tokens/s. Hypothesis, not checked: the WSL driver places what does not fit in shared host memory. With every layer on the GPU coded runs at 15.3-15.4 tokens/s at depth 4,096, against 12.47 for the best plain layer count tried (26): coded time 0.81x. At depth 0 plain fits and is faster (20.06 against 16.4-16.5). Generation standard deviations of ±3 tokens/s are wide at depth 0 on both paths.
- OLMoE: with the experts in host memory the coded file without live decoding is plain BF16 after load (10.31 against 11.73 tokens/s at d0, 10.07 against 9.85 at d4096, within the spread). Live decoding with only 6 of 16 layers on the GPU runs (no error) but at 2.58 tokens/s: each GPU layer decodes all 64 experts per token.

## 57. Fused product for coded experts (MUL_MAT_ID), one token (2026-11-08)

Same GPU, repo commit 7de26f8, `results/generation/run_ba.sh`, SM clock median 1,683 MHz (`clock.csv`, local time UTC+1). Predictions BA1-BA3. Data in `results/generation/round47/gen54/`. Change (`idx8-kernels.inc`, `idx8-live.cu`, `ggml-cuda.cu`): `fused_mmvf_idx8_v3g16`'s body is now one template, `v3g16_body<MOE>`, shared by the dense kernel and a new `fused_moe_idx8_v3g16`. In the new one `blockIdx.y` is one slot of the token's experts: it reads the expert from `ids` on the GPU, starts at ids[y] × (blocks per expert) and moves x and out by y. Expert tensors (3-D, BF16, each expert a multiple of 32 blocks of 64 weights) are registered for it under `LLAMA_GQZ_LIVE` with `LLAMA_IDX8_FUSED`; `LLAMA_IDX8_MOE=0` turns it off. One token through `MUL_MAT_ID` then takes this kernel and decodes no layer. The idea of picking the experts on the GPU in one launch is idx8-kernels' `FusedMoE` (ATTRIBUTION.md).

Exactness (measured): `LLAMA_IDX8_CHECK` now covers the expert tensors through the MoE kernel (all experts in one launch, one column at a time): granite 169 tensors, 72 of them experts, 1,333,791,744 weights, 0 wrong. Mutant (expert ignored, every slot reads expert 0; build `mm_libs/moe_mut`): 1,169,191,097 wrong. Generated tokens equal to plain in every run. KLD against plain (batches of 1, 512 tokens): mean 0.000068, max 0.003428, same top 100.000%; with the MoE kernel off 0.000082 / 0.004236 / 99.216% (section 56's figure again).

`llama-gqz-prof -np 32 -n 64 -c 512 -r 3`, 2 processes, median of 6 (ms):

| granite | plain | coded, MoE kernel | coded, MoE kernel off |
|---|---|---|---|
| generation, per token | 21.097 | 16.380 | 128.871 |
| prompt of 32 | 240.723 | 348.856 | 345.413 |

Coded / plain 0.776x in generation; coded with the kernel off / on 7.87x. Layer decodes per process: 96 with the kernel (prompts only) against 4,704 without. `llama-bench` (tokens/s, run 1 / run 2): generation at depth 0 plain 47.36 / 47.26, coded 61.76 / 60.79 (time 0.772x); prompt of 512 plain 977.7 / 974.8, coded 816.3 / 811.9 (time 1.199x); at depth 4,096 generation has wide spreads in one run on each path (±12.9 and ±18.8), the other runs give plain 42.91 and coded 55.23. Qwen2.5-1.5B coded B0, same kernel after the refactor: 53.469 ms per token, 0.981x section 55's 54.520; same tokens.

Why coded beats plain here (read from the code, not profiled): for BF16 experts at one token on this GPU, llama.cpp's `ggml_cuda_mul_mat_id` takes neither `mul_mat_vec_f` (AMD only in that branch) nor `mul_mat_q` (quantized only); when `mul_mat_f` does not apply either, it reaches the sorted path, which copies `ids` to the host, synchronizes the stream, gathers the rows, and converts the activations to BF16 before the product (`type_src1_sorted`). Hypothesis: that conversion is also why the plain-coded KLD is not 0 on granite while it is about 0 on the dense models. A like-for-like floor (our `mmv_bf16` arithmetic over plain BF16 experts picked from `ids`) was not measured; it is the next comparison (LLAMACPP_MARGINS.md).

## 58. A floor for the experts; OLMoE with the MoE kernel and some layers on the GPU (2026-11-08)

Same GPU, repo commit fe959d9, `results/generation/run_bb.sh`, SM clock median 1,708 MHz (1,303-1,708, `clock.csv`). Predictions BB1-BB2. Data in `results/generation/round47/gen55/`. New: `mmv_bf16_moe` (`LLAMA_BF16_MMV_MOE=1`, default off), `mmv_bf16`'s arithmetic over plain BF16 experts picked from `ids` on the GPU, one token.

granite, `llama-gqz-prof -np 32 -n 64 -c 512 -r 3`, 2 processes, ms per generated token: llama.cpp's path 21.328-21.811 (median 21.534); floor 14.666-14.799 in one process and 15.849-15.914 in the other (median 15.324); coded 16.333-16.472 (median 16.411). Coded / floor 1.071 on the medians (1.03-1.12 against either process's floor). Same tokens on all three. KLD (batches of 1, 512 tokens): coded against the floor mean 0.000066, max 0.007772, same top 100%; floor against llama.cpp's path mean 0.000118, max 0.010501, same top 100%. The fused kernel and the floor do not sum a row in the same order (the fused kernel's rows of 16 blocks sum by shuffles, section 45; `mmv_bf16` sums its parts in sequence), so their logits differ by rounding; the larger KLD than on dense models is consistent with the router amplifying such differences (hypothesis, not isolated).

OLMoE, `llama-bench -p 512 -n 128 -d 0,4096 -r 3`, one process per layer count, tokens/s (mean ± sd):

| configuration | prompt 512, d0 | gen 128, d0 | prompt 512, d4096 | gen 128, d4096 |
|---|---|---|---|---|
| plain -ngl 3 | 181.9 | 10.70 | 144.1±44.1 | 4.98 |
| floor -ngl 3 | 178.6 | 10.74 | 169.0 | 4.74 |
| plain -ngl 4 | 184.4 | 12.70±2.35 | 174.8 | 4.16 |
| floor -ngl 4 | 186.5 | 12.13±1.93 | 174.5 | 5.44 |
| plain -ngl 5 | 156.2±54.5 | 14.88 | 128.9±37.7 | 6.56 |
| floor -ngl 5 | 184.6 | 12.73±1.57 | 152.0 | 5.49 |
| coded -ngl 5 | 185.3 | 12.23±1.61 | 171.6 | 6.44 |
| coded -ngl 6 | 46.3 | 3.95 | 43.8 | 2.96 |
| coded -ngl 7 | 45.4 | 3.26 | 44.5 | 2.62 |

*Note 2026-11-09 (section 72): the store's allocator of the time reserved 1.2-1.6x the bytes it used (Qwen2.5 and Qwen3-1.7B), so the layer counts below and in section 59 were limited by that waste as well as by the sizes estimated here; not rerun with the new allocator.* Coded does not fit more layers than plain: from 6 layers it falls to 3-4 tokens/s. Estimated from the shapes, not measured (`llama-bench` prints no buffer sizes): an OLMoE layer is 838 MB in BF16 (64 experts × 3 × 1,024 × 2,048 plus attention), about 563 MB coded; `LLAMA_GQZ_LIVE=2` also keeps one layer's decoded slot (838 MB) for prompts, so 6 coded layers need about 4.2 GB. Plain at 5 layers (4.2 GB by the same estimate) still runs at 14.88 tokens/s at depth 0; the WSL driver's placement of what exceeds the GPU was not observed (section 56). With all layers' experts on the host side most of the time is there: the floor does not change plain's rates beyond the spread.

## 59. Coded experts with no slot; prompts decode one used expert at a time (2026-11-08)

Same GPU, repo commit 999e401, `results/generation/run_bc.sh`, SM clock median 1,695 MHz (1,303-1,708, `clock.csv`). Predictions BC1-BC4. Data in `results/generation/round47/gen56/`. Change: under `LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1` with the MoE kernel on, the loader keeps 3-D BF16 expert tensors out of the live slot (group `GQZ_EXPERTS_GROUP`). One token goes through `fused_moe_idx8_v3g16` (section 57). Several tokens take llama.cpp's sorted `MUL_MAT_ID` path, which runs expert by expert; before each expert's product, `decode_idx8_v4s3_range` decodes that expert's blocks only into a buffer of one expert. llama.cpp's GLU fusion and fast `MUL_MAT_ID` paths are skipped for these tensors.

Slot (measured, loader log): granite 6.00 MiB, 72 expert tensors kept coded with no slot; OLMoE 32.00 MiB (section 58 estimated the slot it had at 838 MB). Exactness: `LLAMA_IDX8_CHECK` granite 169 tensors (72 experts) 0 wrong; OLMoE with `-ngl 2` (one layer and the output matrix on the GPU) 8 tensors, 3 of them experts, 522,452,992 weights, 0 wrong. KLD of coded against plain over 512 tokens: in one batch of 512 (the per-expert decode, then llama.cpp's own product) mean -0.000000, max 0.000040, same top 100%; in batches of 1 (the MoE kernel) 0.000068 / 0.003428 / 100%, as in section 57. OLMoE with 6 GPU layers, batches of 1: 0.000016 / 0.002601 / 100%. Granite's generated tokens equal plain's.

granite, `llama-gqz-prof -np 32 -n 64 -r 3`, 2 processes: generation plain median 21.868 ms (21.033-24.659), coded 16.517 (16.303-17.860); prompt of 32 plain 248-294, coded 340-383 ms. `llama-bench`: plain 970.7 / 46.29 / 682.2 / 35.81±11.24 tokens/s (prompt 512 d0, gen d0, prompt d4096, gen d4096); coded 810.2 / 60.42 / 601.5 / 54.37.

OLMoE coded, `llama-bench`, tokens/s:

| -ngl | prompt 512, d0 | gen 128, d0 | prompt 512, d4096 | gen 128, d4096 |
|---|---|---|---|---|
| 6 | 202.3 | 14.27±2.12 | 151.6±49.4 | 5.88 |
| 7 | 160.9 | 14.24±2.23 | 71.5 | 3.02 |
| 8 | 41.2 | 3.00 | 41.7 | 2.52 |

With no slot, 6 and 7 layers no longer fall to 3-4 tokens/s at depth 0 (section 58: 3.95 and 3.26), and the prompt at 6 layers is the fastest of all OLMoE runs (202.3). Generation does not pass plain's best (14.88 at `-ngl 5`, section 58): 14.27 is 0.96x. At depth 4,096 the fall comes at 7 layers. Memory used reached 3,990 MiB of 4,096 (`clock.csv`). Hypothesis, not tested: the two extra layers on the GPU save less than expected because the 10-11 layers left in host memory set the time.

## 60. Files that mix quantizations, against llama.cpp without our patch (2026-11-08)

Same GPU. Reference: llama.cpp 8f97d82da built for sm_61 without the patch (mixed-precision-quantization's `work/llama.cpp/build-cuda`, no changed files). `results/generation/run_bd.sh` (repo commit c96a15a; its reference build lacked `llama-bench` and `llama-quantize`, exit 127, so the comparisons and the MoE files were redone) and `run_bd2.sh` (7829b0a), SM clock median 1,670 MHz (1,493-1,708). Predictions BD1-BD5. Data in `results/generation/round48/gen57/` and `gen58/`, analysis `results/generation/bd_types.py`. MoE files quantized here from section 56's BF16 with the reference `llama-quantize` (granite Q4_K_M and Q8_0, OLMoE Q4_K_M; SHA-256 in `run_bd2.log`).

`llama-bench -p 512 -n 128 -r 3 -fa 1`, 2 rounds alternated with the reference, median of the 6 samples; time ours / reference (each file holds 2-4 types):

| file | types | generation | prompt 512 |
|---|---|---|---|
| Qwen2.5-1.5B Q4_K_M | Q4_K, Q6_K | 0.706 | 0.950 |
| Qwen2.5-1.5B IQ4_XS | IQ4_XS, Q6_K, Q5_K | 0.711 | 0.945 |
| Llama-3.2-1B Q4_K_M | Q4_K, Q6_K | 0.824 | 0.905 |
| gemma-2-2b Q4_K_M | Q4_K, Q6_K | 0.784 | 0.941 |
| gemma-2-2b IQ4_XS | IQ4_XS, Q6_K | 0.833 | 0.938 |
| Qwen3-0.6B-Base `k_Q6_K_k-bf16` | Q8_0, Q6_K, Q5_K | 0.721 | 0.854 |
| Qwen3-0.6B-Base `k_Q4_K_M_k-exact` | Q4_K, Q5_K, Q6_K, Q8_0 | 0.698 | 0.856 |
| granite MoE Q4_K_M | Q4_K, Q6_K | 0.700 | 0.931 |
| granite MoE Q8_0 | Q8_0 | 0.797 | 0.779 |
| OLMoE Q4_K_M, 10 of 16 layers on the GPU | Q4_K, Q6_K | 0.986 | 0.981 |

Single slow samples (one of three at 18-34 tokens/s) appear on both builds; the medians are not moved by them. Quantized experts go through mmvq with ids at one token, where our Pascal settings (section 36) apply: granite's generation gains as much as the dense files'. With most layers in host memory (OLMoE) the GPU part is too small to show.

Types inside a file (`llama-gqz-prof` node profile, one wait after each node): the time per byte by type (`bd_types.py`, BD2) ranges up to 4.5x between types of one file, but that measure mixes type and size: every product of a small matrix costs 55-100 µs under the profile's waits whatever its type (0.2-2.6 MB), while the output matrices (165-484 MB) run at 75-93 GB/s. Compared at the same shape, types are close: Qwen2.5 8960×1536 Q4_K 47.9 GB/s against Q6_K 54.0; gemma 9216×2304 Q4_K 54.5 against Q6_K 59.3; Qwen3-0.6B 3072×1024 79.8 (Q4_K), 81.3 (Q5_K), 83.6 (Q6_K), 93.0 µs (Q8_0) per call. No type was found on a slow path inside a mixed file.

Mixed files with BF16 tensors coded to idx8 (session L's `l_T1_k-bf16_emb`, Q8_0 and 17 BF16 tensors; session K's `k_Q8_0_k-bf16`, Q8_0, Q6_K and 3 BF16): files 666,972,160 → 647,918,976 and 639,217,664 → 634,431,552 bytes; CPU check 17 and 3 tensors equal, GPU check 0 wrong. Generation (`llama-gqz-prof`, median of 6) uncoded 10.304 and 10.147 ms, coded 10.562 and 10.161 ms (1.025x and 1.001x). KLD of coded against uncoded 0.001111 and 0.001277, same top 98.8% and 97.6%, although every weight is equal. Against a CPU reference of the uncoded file (`CUDA_VISIBLE_DEVICES=`, `-ngl 0`): uncoded on the GPU 0.001272 and 0.001684, coded on the GPU 0.001193 and 0.001655. The coded file is as close to the CPU as the uncoded one; the difference between them is rounding (the fused kernel and `mmv_bf16` sum a row in different orders) amplified by the Q8_0 products' quantized activations, as in sections 36 and 50.

## 61. OLMoE with layers in host memory: no penalty on the coded side, a gain inside the spread (2026-11-08)

Same GPU, repo commit b4fa3dc, `results/generation/run_be.sh`. Predictions BE1-BE3. Data in `results/generation/round48/gen59/`. Question: why coded with more GPU layers did not pass plain's best in sections 58-59 (0.96x).

Where host tensors live (loader log, all layers on the CPU): plain with mmap `CPU_Mapped`, plain without mmap `CPU`, coded (decoded at load, mmap off) `CPU`, all 13,201.51 MiB; no pinned (`CUDA_Host`) buffer appears, so the pinned-memory lead does not hold. The plain runs without mmap failed: this `llama-bench` takes no `-mmp` (exit 1, "invalid parameter"); BE1 was not measured.

Generation samples (tokens/s, `llama-bench -n 128 -r 3`), experts in host memory (`-ot exps=CPU`), 2 rounds: plain mapped 8.71-11.88 (median 11.27), coded 8.81-12.67 (11.42), coded with `GGML_CUDA_NO_PINNED=1` 8.78-11.56 (11.01). Section 56's coded / plain 1.14x is not reproduced: it sat inside this spread. With layers on the GPU (one run of 3 samples each): plain `-ngl 5` 14.34, 10.88, 14.37 (median 14.34); coded live `-ngl 5` 14.29 (median), `-ngl 6` 14.23 (no pinned) and 14.48, `-ngl 7` 15.15 (12.15-16.06). Every configuration has about one slow sample in three (9-12 tokens/s) besides the others; on the medians coded with 7 layers is 1.057x faster than plain with 5, on the fastest samples 1.12x. Prompts: coded `-ngl 6` 197-206 tokens/s against plain's 187.

Reading: no penalty was found on the coded side; the extra GPU layers coded allows give 1-6% on the medians here, the same size as section 58's 0.96x in the other direction, and smaller than the run-to-run spread. With 9-11 of 16 layers in host memory the host CPU (Ryzen 3 1300X, 4 cores) sets the time. Hypothesis, not tested: the slow samples come from the host (Windows and WSL scheduling), not the GPU; more samples per point would be needed to resolve differences under 10%.

## 62. autotune, first runs on the GTX 1050 Ti (2026-11-08)

`autotune/autotune.py` (README there): from the patch's environment switches, it picks the placement and the settings for one model on one GPU, confirms them against the defaults, checks the weights and the KLD against a CPU reference, and writes a report with alerts. Repo commit 195f01b, `results/generation/run_bf.sh`. Predictions BF1-BF4. Data (reports, every command's output, raw samples) in `results/generation/round49/gen60/`.

Runs and wall time: Qwen2.5-1.5B BF16 with its idx8 file 1,451 s; Qwen3-1.7B BF16 with its idx8 file 1,485 s; Qwen2.5-1.5B Q4_K_M (with the reference build) 206 s.

What it chose (confirmed, 2 rounds alternated against the defaults, median of 6 samples):
- Qwen2.5-1.5B BF16, plain and coded: the defaults. Coded: variant 16 (18.51 tokens/s) against 3 (12.25), 4 (9.95), 32 (9.86); T 256 against 128 (9.95). GPU check 197 tensors, 0 wrong; plain and coded generate the same tokens; KLD against the CPU 0.000059 for both.
- Qwen3-1.7B BF16 plain: the placement ladder took 26 GPU layers, with or without pinned host memory within 1.5% of each other (21-26 layers tried, 15.05-18.01 tokens/s). Then `LLAMA_BF16_MMV=0` (llama.cpp's own BF16 product instead of our `mmv_bf16`): generation 23.58 against 17.97 tokens/s while tuning; confirmed time 0.751x at depth 0 and 0.785x at 4,096. With every layer on the GPU (Qwen2.5 above) our `mmv_bf16` stays faster (25.47 against 23.69). Why ours loses when two layers and the output stay in host memory was not located (LLAMACPP_MARGINS.md). Coded (every layer on the GPU): the defaults; 0 wrong; same tokens as plain. With the tuned plain, plain at 26 layers and coded with every layer are now equal at depth 4,096 (16.88 and 16.92 tokens/s), where section 56 had coded 0.81x plain's time with plain's defaults.
- Qwen2.5-1.5B Q4_K_M: the defaults; ours 67.20 against the reference's 48.03 tokens/s in generation (0.715x time, section 60: 0.706x) and 1,104 against 1,061 on a prompt of 512.

Alerts raised, read by hand: the two values of 512 threads (`LLAMA_IDX8_T`, `LLAMA_IDX8_DECODE_T`) abort on this GPU (exit -6, more shared memory than a Pascal block has), as expected; and `llama-bench` samples spread 25-81%, from one slow sample in about three (section 61), so the confirmation uses medians of 6.

## 63. Why `mmv_bf16` loses on long rows: the memory layout (2026-11-08)

Standalone microbenchmark `results/generation/mmv_layout/mmv_layout.cu` (nvcc 12.6, `-O3 -arch=sm_61`), same GTX 1050 Ti, 200 timed launches after 10; logs `run.log`, `run_mutant.log`. Predictions BH1-BH3. Lead from section 62's node profile (`round49/gen61/`): on Qwen3-1.7B with every layer on the GPU, llama.cpp's BF16 product took 54.2 ms per token against our `mmv_bf16`'s 75.9; per node, the output matrix (151,936×2,048) 5.7 against 8.3 ms, `ffn_out` (6,144→2,048) 288 against 450 µs.

Three ways to read the same BF16 weights (F32 vector, F32 accumulation): (a) `mmv_bf16`'s scheme, a thread per block of 64 consecutive weights, so a warp's 8-byte loads are 128 bytes apart; (b) the same scheme over weights interleaved in 8-byte units across each group of 32 blocks, so a warp's load reads 256 contiguous bytes; (c) a warp per row, lanes striding the row (llama.cpp's shape). GB/s of weights read:

| in × out | (a) | (b) | (c) | (b)/(a) | (c)/(a) | (b)/(c) |
|---|---|---|---|---|---|---|
| 2,048 × 6,144 | 55.6 | 90.7 | 99.9 | 1.633 | 1.798 | 0.908 |
| 6,144 × 2,048 | 54.8 | 91.3 | 98.8 | 1.666 | 1.802 | 0.925 |
| 2,048 × 151,936 | 69.6 | 97.8 | 102.1 | 1.405 | 1.466 | 0.958 |
| 1,024 × 3,072 | 70.2 | 94.3 | 96.1 | 1.344 | 1.370 | 0.981 |
| 1,536 × 8,960 | 72.9 | 96.3 | 101.3 | 1.320 | 1.389 | 0.951 |

Max relative error against a double-precision host product 0.9e-7 to 3.9e-7 for all; the mutant (a skips block 0) gives 1.95e-3 to 7.41e-2. In the mutant run, (a) on the first shape read 69.0 GB/s against 55.6 in the first run, so (a)'s first number carries some run-to-run spread; the others agree within 1-9%.

The access pattern is the loss: interleaving alone recovers 91-98% of the row-per-warp rate, on every shape including 1,024-wide rows. The fused idx8 kernel has (a)'s pattern for its sign and mantissa bytes (one byte per weight, three quarters of what it reads), so the same interleave, done once at load, is the next lead for the coded path; the plain path cannot reorder llama.cpp's own weights, so there llama.cpp's product (`LLAMA_BF16_MMV=0`) or a row-per-warp `mmv_bf16` is the choice.

## 64. RTX A6000 (Ampere, sm_86) on RunPod: defaults, coded path, autotune (2026-11-08)

First rented GPU of the session (budget 10 EUR, author's authorisation of 2026-11-08). RunPod secure cloud, RTX A6000 48 GB, driver 595.91.07, 128 host cores, template `runpod-torch-v280` (CUDA 12.8.93), $0.59/h, 28 minutes from creation to deletion (about $0.28). The RTX A5000, RTX 2000 Ada and RTX 4090 had no stock or no machine with the requested settings at 20:28-20:58 UTC; a first RTX 4090 pod was created without a published ssh port and deleted after 15 minutes ($0.18; `results/pods/r4090_s/`). Scripts `results/pods/pod_session.sh`, `watch_pod.sh`, `pod_run.sh`; data in `results/pods/a6000_s/` (`out/run.log`, one autotune directory per model; the KLD base files were not kept). Predictions BG (judged after all GPUs).

Both builds succeeded (reference 339 s, patched 354 s). Files made on the pod: Qwen2.5-1.5B BF16 3,093,668,992 bytes (SHA-256 `967fe186…`, not the desktop's `cdb5e168…`: the converter ran with other Python packages; same size), idx8 2,085,294,688; granite BF16 identical to the desktop's (`f9c04e95…`), idx8 1,801,451,552; Q4_K_M quantized with the reference `llama-quantize`.

Autotune, tokens/s (medians; confirmation 2 rounds alternated):

| model | defaults gen d0 | chosen | tuned gen d0 | reference llama.cpp gen | coded gen d0 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B BF16 | 140.47 | `LLAMA_BF16_MMV=0` | 184.17 (0.763x time) | 184.79 | 99.16 (defaults kept) |
| granite BF16 (MoE) | 398.96 | `LLAMA_BF16_MMV=0` | 424.16 (0.941x) | 417.68 | 216.39 (defaults kept) |
| Qwen2.5-1.5B Q4_K_M | 354.22 | `GQZ_FA_STRIDE=128`, `GQZ_FA_PB_MAX=-1` | 347.97 (1.018x) | 365.23 | - |

- Our `mmv_bf16`, on by default on every GPU, costs 24% of plain BF16 generation here; llama.cpp's own product matches the reference build. `LLAMA_BF16_MMV_MOE=1` is also slower here (377.85 against 427.65 tokens/s while tuning). On this GPU the patch should leave plain BF16 to llama.cpp.
- Coded against plain (tuned plain): Qwen2.5 99.16 / 184.17 tokens/s, 1.86x the time; granite 216.39 / 424.16, 1.96x. With 768 GB/s of memory bandwidth the decode, not the bytes, sets the coded time. On the coded side the defaults (variant 16, 256 threads) were kept; variant 3 came close (92.67 against 98.54). `LLAMA_IDX8_TILES` of 2-4 slows prompts (granite 6,598 → 3,496 tokens/s).
- Exactness: GPU check 197 (Qwen2.5) and 169 (granite, experts through the MoE kernel) tensors, 0 wrong; plain and coded generate the same tokens; KLD against the CPU: Qwen2.5 0.00006 plain and coded, granite 0.00023-0.00026 plain and 0.000386 coded.
- Q4_K_M: our build with its defaults is 0.97x the reference's generation rate and 0.95x on a prompt of 512 (one reference run of 3 samples; prompt samples spread 13-25%). Our quantized-path changes apply below Volta only.

Two weaknesses of autotune shown by this run (fixed in section 66): (1) noise above `MIN_GAIN`: on Q4_K_M, `GQZ_FA_G6` unset and `GQZ_FA_G6=0` are the same setting on this GPU and measured 329.07 and 346.24 tokens/s (5%); (2) the confirmation kept the Q4_K_M settings because a prompt at depth 0 gained 5.7%, although generation lost 1.8-2.8% and the prompt at depth 4,096 lost 1.7%.

## 65. Interleaved sign/mantissa bytes in the coded kernels (2026-11-08)

Same GTX 1050 Ti, repo commit eb48bb9, `results/generation/run_bi.sh`. Predictions BI1-BI3. Data in `results/generation/round49/gen62/`. Change (`LLAMA_IDX8_SM_IL=1`): at load, each tensor's sign/mantissa bytes are interleaved in 8-byte units across each group of 32 blocks (`sm_il` in `idx8-kernels.inc`), the layout section 63 measured on plain weights; the fused kernels (dense and experts) and the decode kernels for prompts read that layout (`_il` kernels). Variant 16, BF16 only.

Exactness: `LLAMA_IDX8_CHECK` with IL, Qwen2.5-1.5B 197 tensors and granite 169 tensors (72 experts), 0 wrong; a mutant (the fused kernel reads the next block's bytes, build `mm_libs/il_mut`) gives 1,537,305,693 and 1,328,382,448 wrong. KLD of IL against no IL over 512 tokens: Qwen2.5 0.000000 (batches of 1) and 0.000001 (512), granite 0.000002 and -0.000000; same top 100%; generated tokens equal.

Generation, `llama-gqz-prof -np 32 -n 64 -r 3`, 2 processes, ms per token (no IL → IL): Qwen2.5-1.5B 54.441-54.672 → 51.646-51.792 (medians 54.528 → 51.713, 0.948x); Qwen3-1.7B 54.933-55.205 → 51.398-51.481 (55.108 → 51.432, 0.933x); granite 16.359-16.509 → 15.829-15.958 (16.483 → 15.911, 0.965x). Prompts of 512 (`llama-bench`): Qwen2.5 581.8-582.6 tokens/s either way, granite 807.8-811.2 either way.

The gain is smaller than section 63's 1.32-1.67x on plain weights because on this GPU the coded kernel's time is mostly the exponent decode, which IL does not touch. Decision: IL becomes the default below Volta (measured here); on other GPUs it stays off until autotune measures it there (section 66).

## 66. RTX 2000 Ada (Ada, sm_89) on RunPod, and autotune v2 (2026-11-08)

RunPod secure cloud, RTX 2000 Ada 16 GB, driver 595.91.07, $0.24/h, 79 minutes (about $0.32): the two builds took 1,699 and 1,745 s (the container's 48 listed cores ran at a load of 2-6), the models and autotune 22 minutes. The watcher would have deleted the pod during the second build (its log was not counted as progress); it was replaced by hand with a 60-minute limit, and `watch_pod.sh` now counts every file in the pod's output folder. Data in `results/pods/ada2000_s2/`. This pod ran autotune v2 and the patch with the new defaults (repo b61a388).

Autotune v2 (`autotune/autotune.py`): after a switch's values it measures the default again and asks a value for the larger of 2% and twice the difference between the two measures of the default; a confirmation is kept only if some test gains 2% and none loses more than 2%. `autotune/test_autotune.py` checks the rules with a fake bench and fails on a mutant that ignores the noise.

Results (tokens/s, medians):

| model | plain gen d0 (defaults) | reference gen | coded gen d0, defaults → `LLAMA_IDX8_SM_IL=1` | confirmed coded settings |
|---|---|---|---|---|
| Qwen2.5-1.5B BF16 | 64.74 | 64.64 | 45.93 → 50.01 (0.918x time) | IL kept (prompts 1.011-1.018x) |
| granite BF16 (MoE) | 200.00 | 199.22 | 151.09 → 163.51 (0.924x) | rejected: prompt at depth 4,096 1.020x |
| Qwen2.5-1.5B Q4_K_M | 168.65 | 167.90 | - | defaults |

- The new plain default (`mmv_bf16` only below Volta, section 65) matches the reference here; `LLAMA_BF16_MMV=1` measured slower (62.29 against 64.84; granite 198.79 against 199.98), `LLAMA_BF16_MMV_MOE=1` too (190.50 against 200.14).
- The interleaved sign/mantissa bytes (section 65) gain 8-9% in coded generation on this GPU, more than on the GTX 1050 Ti, and cost 1-2% on prompts. Coded / plain generation time with IL: 1.29x (Qwen2.5) and 1.22x (granite); on the A6000, with 3.4 times this GPU's memory bandwidth (768 against 224 GB/s, NVIDIA's figures), it was 1.86-1.96x without IL.
- Exactness: GPU check 197 and 169 tensors, 0 wrong; same tokens plain and coded; KLD against the CPU 0.000059 (Qwen2.5) and 0.00023-0.00045 (granite).
- Noise: the repeated defaults differed by 0.0-1.2% in generation on this pod and by 3.1-6.1% on granite's coded prompts, where v2 raised the gain needed to 6.3-12.2% and chose nothing.

## 67. RTX 5090 (Blackwell, sm_120) on RunPod (2026-11-08)

RunPod community cloud, RTX 5090 32 GB, driver 595.99.02, 64 host cores, $0.69/h, 24 minutes (about $0.28; builds 341 and 351 s). Same scripts, patch and autotune v2 as section 66. Data in `results/pods/r5090_c/`.

| model | plain gen d0 (defaults) | reference gen | coded gen d0, defaults → `LLAMA_IDX8_SM_IL=1` | confirmed coded settings |
|---|---|---|---|---|
| Qwen2.5-1.5B BF16 | 404.56 | 401.74 | 178.03 → 186.80 (0.953x time) | IL kept (prompts 1.002-1.011x) |
| granite BF16 (MoE) | 878.31 | 864.51 | 352.63 → 369.29 (0.955x) | IL kept (prompts 1.008-1.019x) |
| Qwen2.5-1.5B Q4_K_M | 647.05 | 638.96 | - | defaults |

- Plain with the new defaults matches the reference (1.007x and 1.016x its rate); `LLAMA_BF16_MMV=1` would cost 17% (339.72 against 407.20; granite 782.83 against 878.27).
- IL again gains in coded generation (4.5-4.7%), as on the GTX 1050 Ti and the RTX 2000 Ada, and costs at most 2% on prompts.
- Coded / plain generation time with IL: 2.17x (Qwen2.5) and 2.38x (granite). Across the four GPUs so far, the faster the memory the larger this ratio (GTX 1050 Ti 1.28x, RTX 2000 Ada 1.22-1.29x, RTX A6000 1.86-1.96x without IL, RTX 5090 2.17-2.38x): the exponent decode, not the bytes read, sets the coded time on fast memory. No existing switch moves it; it is the next lead for those GPUs (LLAMACPP_MARGINS.md).
- Exactness: GPU check 197 and 169 tensors, 0 wrong; same tokens; KLD against the CPU 0.000059-0.00006 (Qwen2.5) and 0.00023-0.00042 (granite).
- Noise: repeated defaults within 0.0-1.8% here.

## 68. RTX A5000 (Ampere, sm_86) on RunPod; the interleave becomes the default (2026-11-09)

RunPod secure cloud, RTX A5000 24 GB, driver 595.91.07, 96 host cores, $0.27/h, 43 minutes (about $0.19; builds 698 and 679 s). Same scripts as sections 66-67. Data in `results/pods/a5000_s3/`. An A100 (PCIe and SXM, community) had no stock with the requested settings at 23:16 UTC.

| model | plain gen d0 (defaults) | reference gen | coded gen d0, defaults → `LLAMA_IDX8_SM_IL=1` | confirmed coded settings |
|---|---|---|---|---|
| Qwen2.5-1.5B BF16 | 178.48 | 177.33 | 88.93 → 96.68 (0.920x time) | IL kept (prompts 1.008-1.012x) |
| granite BF16 (MoE) | 410.87 | 406.66 | 212.98 → 224.47 (0.949x) | rejected: prompt at depth 4,096 1.021x |
| Qwen2.5-1.5B Q4_K_M | 355.79 | 351.10 | - | defaults |

Plain matches the reference; `LLAMA_BF16_MMV=1` would cost 25% (132.63 against 177.45). Coded / plain generation time with IL: 1.85x (Qwen2.5) and 1.83x (granite), close to the A6000's. GPU checks 0 wrong; same tokens.

The interleave (section 65) has now lowered coded generation time on every GPU measured: GTX 1050 Ti 0.933-0.965x (Pascal), RTX A5000 0.920-0.949x (Ampere), RTX 2000 Ada 0.918-0.924x (Ada), RTX 5090 0.953-0.955x (Blackwell); prompts move by at most about 2% (0.986-1.021x across these runs). Decision (repo commit after this section): `LLAMA_IDX8_SM_IL` on by default on every GPU; `=0` turns it off.

## 69. Does autotune reach the manual conclusions? v1 and v2 on models analysed by hand (2026-11-09)

Asked by the author: run autotune on models already analysed by hand and check its conclusions. GTX 1050 Ti. v1: `results/generation/run_bj.sh` (repo 7b80e3e), data `round49/gen63/`; v2 with the new defaults (sections 65-66): `run_bk.sh` (f8c8f1c), data `round49/gen64/`. Predictions BJ and BK, written from the manual sections before the runs.

| model | manual conclusion (section) | v1 | v2 |
|---|---|---|---|
| granite plain | expert floor `LLAMA_BF16_MMV_MOE=1`: 0.712x time (58) | chosen, confirmed 0.683x | chosen, confirmed 0.681x |
| granite coded | defaults (57-59) | defaults | defaults |
| Qwen3-0.6B plain and coded | defaults: `mmv_bf16` faster on 1,024-wide rows (38); variant 16, 256 threads (33-45) | defaults (`mmv_bf16` 54.17 against 47.68; variant 16 45.56 against 37.97) | - |
| Qwen3-1.7B plain, 26 layers | `mmv_bf16` slower on 2,048-wide rows (62-63) | (section 62: turned it off, 0.751x) | the new default has it off; `=1` 18.20 against 24.59 tokens/s |
| Qwen3-1.7B coded | interleave faster (65) | - | default (now on) 19.82 = `=1` 19.83; `=0` 18.54 |
| OLMoE, layers in host memory | 4-6 plain and 5-7 coded GPU layers; differences inside the spread (58-61) | plain 5, coded 7, spills flagged at 6 and 8; but four coded switches kept on a confirmed 4.8% gain | plain 5, coded 7, spills flagged; nothing kept |

Where v1 went wrong, and why v2 does not: on OLMoE coded, generation samples spread 33-41%, and v1 kept `LLAMA_IDX8_T=128` (slower on every other model) and three prompt switches on a 4.8% confirmed gain. v2 measured the default twice: for `LLAMA_IDX8_T` the two measures differed by 38.3% (one slow sample), so a value needed 76.6%; one prompt switch passed the 2% floor by 0.03% and the confirmation, which found under 2%, kept the defaults.

Checks on every run: GPU check 0 wrong (granite 169 tensors, Qwen3-1.7B 197, OLMoE's GPU layers 43); plain and coded tokens equal; KLD against the CPU with no alert (granite 0.00028 plain and 0.00044 coded; Qwen3-1.7B 0.000042 and 0.00006; OLMoE 0.000062 and 0.000094).

Reading: on these six cases autotune v2 reaches the manual conclusions, including the two where the defaults were not the best (the expert floor, `mmv_bf16` on long rows), and it no longer takes noise for a gain where the manual work found none. Limits: one GPU here (sections 64-68 add four others, where it found the `mmv_bf16` and interleave defaults to change); it searches existing switches only (README).

## 70. H100 NVL (Hopper, sm_90) on RunPod; the five rented GPUs together (2026-11-09)

RunPod secure cloud (no community H100 or A100 with the requested settings at 00:01 UTC), H100 NVL 94 GB, driver 595.91.07, 144 host cores, $3.19/h, 34 minutes (the balance fell by $1.67 over the session; builds 511 and 501 s). Patch with the interleave on by default (section 68). Data in `results/pods/h100nvl_s/`.

| model | plain gen d0 | reference gen | coded gen d0 (IL on) | IL off | coded / plain time |
|---|---|---|---|---|---|
| Qwen2.5-1.5B BF16 | 406.20 | 400.41 | 138.90 | 130.11 | 2.92x |
| granite BF16 (MoE) | 660.25 | 637.83 | 257.85 | 256.75 | 2.56x |
| Qwen2.5-1.5B Q4_K_M | 560.83 | 552.65 | - | - | - |

Plain matches or passes the reference; `LLAMA_BF16_MMV=1` would cost 42% (239.50 against 412.91), `LLAMA_BF16_MMV_MOE=1` 25%. The interleave gains 6.3% on Qwen2.5 and 0.4% on granite here. GPU checks 0 wrong; same tokens.

Not explained: granite coded prompts of 512 at depth 0 ran 1,100-3,602 tokens/s, rising within each round of 3 samples, while those at depth 4,096 (run after) held 6,784-6,907; on the other GPUs the two were within 2%. A warm-up in the per-expert prompt path (section 59: a host synchronisation and a buffer per call) is the hypothesis, not tested. *(Section 73 tested it: not lazy module loading; noted 2026-12-12, review before publication.)*

All five rented GPUs, coded / plain generation time on Qwen2.5-1.5B BF16 with each GPU's defaults (interleave on where measured with it): GTX 1050 Ti (local) 0.948x of section 55's 1.28x, so about 1.22x; RTX 2000 Ada 1.29x; RTX A5000 1.85x; RTX A6000 1.86x (without the interleave); RTX 5090 2.17x; H100 NVL 2.92x. The more memory bandwidth, the larger the coded cost: ~~the exponent decode sets the coded time there~~ (LLAMACPP_MARGINS.md). *Section 73 (H100 SXM): x3 removes the same share of the decode as on the GTX 1050 Ti and coded stays 2.02x plain, so the exponent decode is not the only cost that grows with bandwidth; not located (noted 2026-12-12, review before publication).*

Session cost: balance $10.38 at the start, $7.41 after this pod ($2.97 for six pods; one ran nothing: the first RTX 4090, created without a published ssh port, $0.18).

## 71. The exponent decode is half of the coded time (2026-11-09)

GTX 1050 Ti, repo commit 78d3d06, `results/generation/run_bl.sh`. Predictions BL1-BL2. Data in `results/generation/round49/gen65/`. A measurement build (`mm_libs/nodecode`, wrong output by design): in `v3g16_body` the exponent decode loop is replaced by a constant exponent and no exponent word is read; the sign/mantissa loads (interleaved), products and sums are unchanged. Its time is the floor a free decode would reach.

`llama-gqz-prof -np 32 -n 64 -r 3`, 2 processes, ms per generated token (ranges): Qwen2.5-1.5B plain BF16 39.344-39.555, coded 51.296-51.549, no decode 24.966-25.095; granite coded 15.746-15.935, no decode 9.317-9.432.

No decode / coded: 0.487x (Qwen2.5) and 0.590x (granite); no decode / plain: 0.635x (Qwen2.5). On this GPU the exponent decode is about half of the coded time, and the rest of the coded kernel is faster than plain BF16 (it reads 1 byte per weight where plain reads 2, plus the exponent stream). Sections 64-70 show the coded cost growing with memory bandwidth, so the decode share is larger still on those GPUs (not measured there).


## 72. A fixed 3-bit exponent code in VRAM (x3), and the store's wasted device memory (2026-11-09)

GTX 1050 Ti (driver 560.94). `results/generation/run_bm.sh` (repo commit 8181eb3; the first launch, c3542be, stopped at once: its guard matched its own command line) and `run_bm7.sh` (dae13c4). Predictions BM1-BM7. Data in `results/generation/round50/gen66/` and `gen67/`; the diagnosis between the two runs (`ub_test.log`, `prof_q3_17_*`, `mem_*_ngl14.csv`) is in `gen66/`. Models: Qwen2.5-1.5B (section 55), granite (section 56), Qwen3-1.7B (section 56), their BF16 and idx8 GGUFs.

**The form.** `LLAMA_IDX8_X3=1` (default off): at load the host decodes each BF16 idx8 tensor (`llama_idx8_decode`, all threads) and builds, per tensor, a 3-bit code per weight indexing its 7 most frequent exponents; code 7 takes the next byte of an escape array, located by one u32 offset per 32 blocks of 64 weights plus a count within the warp. The 3 bits are stored as 6 u32 words per block, laid out so that the codes of 8 weights become a `__byte_perm` selector in 5 operations: one `__byte_perm` over the 7-exponent table gives 4 exponents. The sign/mantissa bytes are the interleaved ones of section 65. The idx8 stream is not uploaded; the file on disk is unchanged. Kernels: product by one vector (dense and experts) and a decode to BF16 (slot and one expert), `idx8-kernels.inc`; builder `x3_build` in `idx8-live.cu`. *Prior work, noted 2026-12-13: the same form is NWC's layout 2 and close to ZipServ's TCA-TBE, both read before this section (`ATTRIBUTION.md`); this section did not say so.*

**Exact.** GPU check against the host decode, every weight through the product kernel and through the decode kernel: Qwen2.5 1,543,569,408 weights, granite 1,333,791,744, Qwen3-1.7B 1,720,451,072, 0 wrong in both kernels. The mutant (escapes not patched in) gives 47,934,402 wrong in both, the number of escapes. Same tokens as plain and idx8 on all three models; KLD of x3 against idx8 on Qwen2.5 and granite, batches of 1 and 512: mean at most 0.000002, max 0.000050, same top 100%.

**Size in VRAM** (bytes used, `X3_SIZE`): x3 / BF16 0.704004 (Qwen2.5), 0.702162 (granite), 0.702032 (Qwen3-1.7B); idx8 0.673281, 0.673322, 0.674307. The codes are 0.1875, the escapes 0.012-0.016, the offsets 0.001.

**Generation** (`llama-gqz-prof -np 32 -n 64 -c 512 -r 3`, ms per token, rounds 1-2 of 2 processes, `run_bm.log`):

| model | plain BF16 | idx8 coded | x3 coded | x3 / plain | x3 / idx8 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 41.350-42.178 | 55.065-56.265 | 39.763-40.697 | 0.963 | 0.723 |
| granite (MoE) | 20.960-22.276 | 15.844-17.372 | 12.182-12.989 | 0.58 | 0.773 |
| Qwen3-1.7B, after the allocator fix (`run_bm7.log`, rounds 0-2) | 34.372-37.827 | 51.200-54.731 | 39.167-41.077 | 1.075 | 0.744 |

Ratios on the means of the cells. On this GPU x3 generates Qwen2.5 slightly faster than plain BF16 and Qwen3-1.7B slightly slower: the decode costs about as much as reading 0.59 fewer bytes per weight saves.

**Prompts of 512** (`llama-bench -fa 1 -r 3`, tokens/s, two runs): Qwen2.5 idx8 584.79 and 535.65, x3 548.59 and 596.03, within the spread between runs; granite idx8 742.94 and 764.87, x3 783.80 and 815.36 (time 0.943x on the means).

**Load** (`load_ms`): x3 15.7-16.2 s on Qwen2.5 against 4.7-4.8 s for idx8 (3.3-3.5x), granite 12.9-13.2 against 2.7-2.8 (4.7-4.9x), Qwen3-1.7B 18.5-19.5 against 5.4-5.7. With the builder on the host's 4 threads (`run_bm8.sh`, repo commit 1dc44e7, `gen68/`; still 0 wrong on Qwen2.5 and granite, same tokens): Qwen2.5 12.4-13.2 s against idx8 4.7-4.8 (2.6-2.8x), granite 9.5-9.9 against 2.9-3.1. The builder was not most of the extra time; the rest (host decode, the larger upload) was not located.

**Qwen3-1.7B first ran at 433 ms per token with x3** (idx8 54). Located in three steps (`gen66/`): a compute buffer of 78 instead of 313 MiB (`-ub 128`) did not change it (442 ms), so it was not that buffer; the node profile put the time in every product (3-12x idx8's); with 14 layers on the GPU x3 was faster than idx8 (Kcur 105 against 120 us per call, ffn_out 385 against 484), so the kernel was not slow on this model. Memory used reached 3,938 MiB of 4,096 with x3 against 3,638 with idx8: device memory spilled to host memory under WSL (the driver does not fail the allocation).

**The cause was the store's allocator**, for idx8 too. It placed every request in blocks of 16 MiB and opened a new block when a request did not fit, leaving the rest of the old one unused. Requests of 4 MiB or more now get their own allocation (`LLAMA_GQZ_STORE_BLOCKS=1` keeps the old rule); the load reports used and reserved bytes. `run_bm7.log`, used / reserved MiB, peak `nvidia-smi` memory:

| model, form | used | reserved, old | reserved, new | peak, old | peak, new |
|---|---|---|---|---|---|
| Qwen2.5 idx8 | 1,987.06 | 3,223.28 | 1,999.24 | 3,824 | 2,816 |
| Qwen2.5 x3 | 2,072.68 | 3,218.02 | 2,085.05 | 3,818 | 2,850 |
| Qwen3-1.7B idx8 | 2,217.58 | 2,986.58 | 2,331.50 | 3,638 | 2,990 |
| Qwen3-1.7B x3 | 2,303.72 | 3,656.03 | 2,345.59 | 3,938 | 3,124 |

With the new rule Qwen3-1.7B x3 runs at 39.2-41.1 ms per token, same tokens; the other cases keep their speed (idx8 51-57 ms either way). Section 55's memory figure counted bytes used and is corrected there; section 58's layer counts were limited by this waste too (note there).

Predictions: BM1 held (0 wrong, same tokens). BM2 held (0.702-0.704). BM3 held (0.963). BM4 held (0.773). BM5 half: granite 0.943x held; Qwen2.5 within the spread between runs, neither shown. BM6 missed: load 3.3-4.9x idx8's, not under 2x. BM7 held: reserved down 1,310.44 MiB on Qwen3-1.7B x3, 39.2-41.1 ms per token, faster than idx8 (51.2-54.7), same tokens.

Not tested: x3 on any other GPU (the exponent decode is the larger share of the coded time on faster memory, section 70, so the gain should be larger there; a prediction, not a measurement; *section 73 measured x3 / idx8 0.718 on an H100 SXM, the same as here, BN2 missed, noted 2026-12-12, review before publication*), F16 files (x3 is off for them), prompts at depth, OLMoE.


## 73. x3 on an H100 SXM, and the granite prompt warm-up (2026-11-09)

RunPod secure cloud, H100 80GB HBM3 (SXM, sm_90), driver 595.91.07, 160 host threads, $3.99/h, 13 minutes, balance $7.23 -> $6.40 ($0.84). The H100 NVL of section 70 had no stock (`results/pods/h100nvl_x3/session.log`). `results/pods/pod_run_x3.sh` as the bundle's `pod_run.sh`, patch at repo commit e5932a0 (before the threaded builder of BM8). Predictions BN1-BN6. Data in `results/pods/h100sxm_x3/`.

**Exact.** GPU check, product and decode kernels: Qwen2.5 1,543,569,408 weights, granite 1,333,791,744, 0 wrong. Same tokens as plain and idx8.

**Generation** (`llama-gqz-prof -np 32 -n 64`, ms per token, rounds 0-2 of 2 processes):

| model | plain BF16 | idx8 coded | x3 coded | x3 / plain | x3 / idx8 |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 2.446-2.460 | 6.915-6.973 | 4.948-4.992 | 2.02 | 0.718 |
| granite | 1.428-1.439 | 3.611-3.651 | 2.633-2.639 | 1.84 | 0.727 |

`llama-bench` generation of 128 agrees: Qwen2.5 plain 437.49 and 438.56 tokens/s, idx8 148.69 and 148.77, x3 210.82 and 209.62; granite plain 717.54 and 719.49, idx8 279.68 and 280.59, x3 381.66 and 384.54. Prompts of 512 at depth 0, Qwen2.5: idx8 33,568.53 and 33,472.24, x3 32,813.70 and 32,509.73 tokens/s (plain 53,599.26 and 53,734.98, its first sample of each run near 34,000).

On this GPU x3 removes about the same share of the coded time as on the GTX 1050 Ti (0.72x against 0.72-0.77x), so coded stays 2x plain. The exponent decode is therefore not the only cost that grows with memory bandwidth; on the H100 the kernel's other work (sign/mantissa loads, the code words, the products) is itself about 2x plain BF16's product. Not located further.

**The granite prompt warm-up is not lazy module loading.** `llama-bench -p 512 -n 0 -r 10`, tokens/s per sample (`run.log`):
- idx8: 1,778 2,862 4,002 4,928 5,711 5,889 6,424 7,220 7,175 6,910 (second run alike);
- idx8 with `CUDA_MODULE_LOADING=EAGER`: 1,792 2,991 4,112 5,191 5,821 6,230 6,430 7,354 7,312 7,110 (second run alike);
- x3: 1,952 3,299 4,753 6,240 7,318 8,046 8,799 10,085 10,142 9,656;
- plain: 25,021 then 36,278-36,808.

Eager loading changes nothing, so section 70's hypothesis is refuted. The rate climbs for about 8 prompts and then holds, on the coded paths only, which share the per-expert prompt path of section 59 (one expert decoded into a pool buffer, then llama.cpp's product with a token count that differs per expert). Next hypothesis, not tested: a cost paid once per new product shape, which stops when the token counts per expert seen so far cover those of a new prompt (cuBLAS heuristics per shape, or the pool growing). It was seen on the H100 NVL and SXM and not on the RTX A5000, RTX 5090 or RTX 2000 Ada (section 70).

Predictions: BN1 held. BN2 missed: x3 / idx8 0.718 (predicted 0.35-0.60), x3 / plain 2.02 (predicted 1.1-1.8). BN3 held (0.727). BN4: the warm-up is there without eager loading (first under half of the last, held), and eager loading does not remove it; by its own clause the lazy-loading hypothesis is refuted. BN5 held. BN6 held ($0.84).


## 74. mixed-precision-quantization's files on an RTX A5000 (2026-11-09)

RunPod secure cloud, RTX A5000 (sm_86), driver 595.91.07, $0.27/h, 48 minutes (two builds of about 16 minutes each), balance $6.31 -> $6.10 ($0.22). `results/pods/pod_run_mix.sh` as the bundle's `pod_run.sh`, patch at repo commit 5cedc73 (x3 default). Predictions BP1-BP5. Data in `results/pods/a5000_mix/`. Files: Qwen3-0.6B from mixed-precision-quantization's `work/` (sessions K, L, N, QAT runs 3-4) and llama.cpp's from `work/llamacpp_m3/`; SHA-256 in the bundle's `sha256.txt`, checked on the pod. KLD against `model-bf16.gguf` on the same GPU, our build, `llama-perplexity -c 512 -b 512`, 16 chunks of C1p.txt (one text; mixed-precision-quantization's own comparisons use other sets and positions).

| size class | file | bytes | mean KLD | same top % | KLD / llama.cpp's |
|---|---|---|---|---|---|
| above Q8_0 | l_T1_k-bf16_emb (session L) | 666,972,160 | 0.001798 | 97.745 | 0.721 of Q8_0 |
| Q8_0 | k_Q8_0_k-bf16 (session K) | 639,217,664 | 0.002161 | 97.108 | 0.866 |
| Q8_0 | m_l_Q8_0_k-bf16_emb | 639,217,664 | 0.002160 | 97.108 | 0.866 |
| Q8_0 | q_m_l_Q8_0_k-bf16_emb-qat | 639,217,664 | 0.002040 | 97.672 | 0.818 |
| Q8_0 | llama.cpp Q8_0 | 639,446,816 | 0.002494 | 96.765 | 1 |
| Q6_K | m_l_Q6_K-def_k-only_emb | 495,098,880 | 0.008020 | 94.926 | 0.905 |
| Q6_K | q_m_l_Q6_K-def_k-only_emb-qat | 495,098,880 | 0.005799 | 95.833 | 0.654 |
| Q6_K | llama.cpp Q6_K-imat-defemb | 495,107,072 | 0.008865 | 95.098 | 1 |
| Q4_K_M | k_Q4_K_M_k-exact (session K) | 434,376,704 | 0.043994 | 88.750 | 0.813 |
| Q4_K_M | m_l_Q4_K_M-def_k-only_emb | 396,701,696 | 0.037052 | 89.877 | 0.684 |
| Q4_K_M | q_m_l_Q4_K_M-def_k-only_emb-qat | 396,701,696 | 0.025712 | 91.495 | 0.475 |
| Q4_K_M | llama.cpp Q4_K_M-imat-defemb | 396,704,768 | 0.054138 | 88.137 | 1 |
| about 4 bpw | n_4.00_k-only_emb (session N) | 304,201,728 | 0.166038 | 77.966 | 0.474 of Q3_K_S |
| about 4 bpw | llama.cpp Q3_K_S-imat-defemb | 323,075,072 | 0.350195 | 68.995 | 1 |

k_Q4_K_M_k-exact is 37,674,936 bytes larger than llama.cpp's Q4_K_M; the others are within 8,192 bytes of their class or smaller.

**The reference build gives the same mean KLD and same-top share as ours on every file**, to all printed digits, and the coded files (x3) the same as uncoded: on this GPU no kernel of ours changes a quantized product, and coded BF16 tensors decode to the same values.

**Exact.** GPU check of the coded files, product and decode kernels: l_T1 17 BF16 tensors (29,360,128 weights), the three Q8_0-size files 3 tensors each (7,340,032), model-bf16 197 tensors (595,984,384), 0 wrong.

**Speed** (`llama-bench -p 512 -n 128 -r 3 -fa 1`, two runs). Quantized files, ours / reference generation rate 1.004-1.020 on all 15 files: our build is not slower. Files with BF16 tensors coded, generation tokens/s (uncoded ours, x3, idx8 with `LLAMA_IDX8_X3=0`): l_T1 461.56 and 459.36, 383.37 and 374.74, 359.39 and 360.26; k_Q8_0_k-bf16 465.27 and 466.40, 389.31 and 360.20, 368.09 and 343.46; m_l_Q8_0_k-bf16_emb 463.40 and 463.89, 336.00 and 347.75, 345.10 and 368.58; QAT twin 466.13 and 461.79, 386.18 and 377.52, 327.56 and 375.48; model-bf16 325.67 and 323.67, 281.98 and 276.33, 185.94 and 186.08. Coded / uncoded time: 1.20-1.38x on the mixed files although only 3-17 of their tensors are coded (1.2-4.4% of the weights), and 1.16-1.17x (x3) and 1.74-1.75x (idx8) on model-bf16. Hypothesis, not tested: live tensors turn CUDA graphs off (section 32), and on a 0.6B model at 460 tokens/s the launch overhead that graphs remove is a large part of the token time, whatever share of the weights is coded.

**Failed in the run:** `k_Q4_K_M_k-exact` was put in the coded list from its name, but it has no BF16 tensor: `idx8_gguf.py` exported 0 tensors and df11pack stopped (exit 1); its check, coded KLD and coded benches are absent. Its uncoded measurements above are valid.

Predictions: BP1 held on the five coded files (the sixth had nothing to code). BP2 held: every file of ours below llama.cpp's of its class, each QAT file below its untuned twin. BP3 held (equal). BP4 half: quantized files 1.004-1.020 held; mixed coded / uncoded 1.20-1.38x, above 1.00-1.30 on one file (m_l_Q8_0_k-bf16_emb); model-bf16 x3 1.16-1.17x, below the predicted 1.2-2.0 (better). BP5 held ($0.22).


## 75. x3 as the default; OLMoE with the new store allocator (2026-11-09)

GTX 1050 Ti, repo commit bf9f897, `results/generation/run_bo.sh`, SM clock median 1,695 MHz (`clock.csv`). Predictions BO1-BO4. Data in `results/generation/round50/gen69/`. The author chose x3 as the default (2026-11-09): `LLAMA_IDX8_X3` is on whenever `LLAMA_IDX8_FUSED` is, `=0` gives idx8; autotune tries `=0`.

**Default.** Qwen2.5 coded with no `LLAMA_IDX8_X3` set builds 197 x3 tensors and generates at 39.217-41.833 ms per token; with `=0`, 0 x3 tensors and 55.947-59.258 ms (2 processes, rounds 0-2). Same tokens. OLMoE x3 GPU check with `-ngl 2`: 8 tensors, 522,452,992 weights, 0 wrong in both kernels.

**OLMoE** (`llama-bench -p 512 -n 128 -d 0,4096 -r 3 -fa 1`, tokens/s; store used / reserved MiB from the load log):

| configuration | store | prompt d0 | gen d0 | prompt d4096 | gen d4096 |
|---|---|---|---|---|---|
| plain -ngl 5 | - | 171.66 | 13.48±1.19 | 133.74 | 5.59 |
| plain -ngl 6 | - | 120.14 | 8.14 | 103.37 | 6.52 |
| x3 -ngl 6 | 2,941.11 / 2,951.09 | 179.25 | 13.96 | 175.62 | 6.33 |
| idx8 -ngl 6 | 2,819.90 / 2,835.14 | 192.51 | 14.54±1.19 | 154.11±33.48 | 7.33 |
| x3 -ngl 7 | 3,502.09 / 3,527.09 | 146.98 | 15.23±1.30 | 60.94 | 4.88 |
| idx8 -ngl 7 | 3,357.42 / 3,360.11 | 67.84 | 14.35±1.60 | 147.15 | 6.15 |

From 8 layers both fall to 38-41 tokens/s in prompts and 3.4-6.0 in generation (`run_bo.log`). The new allocator reserves within 1% of what it uses, but one OLMoE layer coded is about 560 MiB (x3) or 540 (idx8) of store, so 7 layers fill the 4 GiB with the output matrix, KV cache and buffers: the limit of sections 58-59 was the layers' size, not the allocator's waste. The best coded generation at depth 0, x3 at 7 layers (15.23±1.30), is above plain's best of this run (13.48±1.19 at 5 layers) and section 58's 14.88, within the spreads.

Predictions: BO1 held. BO2 held. BO3 missed: the fall comes at 8 layers for both forms (x3 at depth 4,096 already at 7), not 9 or more. BO4 half: 15.23 is above plain's best but under the predicted 15.5-20, and x3 is above idx8 at 7 layers but not at 6.


## 76. Review of tandem.cpp, and llama.cpp's own expert cache on OLMoE (2026-11-09)

The author asked (2026-11-09) for a review of tandem.cpp, as with the forks of section 45: what it claims, whether the claims hold, and what could be useful here. Read, not run: [ewhacc/tandem.cpp](https://github.com/ewhacc/tandem.cpp) at commit e1acb88 (2026-11-03), MIT (ATTRIBUTION.md), a patch (`tandem.patch`, 8,731 lines over 35 files) on llama.cpp f5222f25c (2026-10-28). Independent measurements read: ITLAB's two posts of 2026-11-07 and 2026-11-08 (ATTRIBUTION.md). Nothing of tandem.cpp was built or run here.

**What it is.** A patch for MoE models whose experts do not fit the GPU, single user, decode first. The experts stay in host memory; the free GPU memory holds a cache of recently used experts. Its own README states the base: llama.cpp already has that cache (`llama-moe-cache.h` exists before the patch; it is also in our base 8f97d82da, `--moe-cache-mib` with `-cmoe`). tandem.cpp adds: the CPU computing a measured share of the missed experts while the GPU runs the cached ones (Strata's split rule, credited in its README), a lookahead prefetch from the next layer's router, a "doorbell" handing the selected experts to a host thread, pinned copies of the experts, and a set of defaults switched on at start. About 2,600 of the added lines are the cache; much of the rest is specific to Qwen3.8 (gated delta net, hyper-connections, per-layer embeddings, MTP).

**The claims.** Headline: Qwen3.8-Flash-Next IQ3_S with MTP, i5-12400F and RTX 4090, 97.3 against llama.cpp's 29.8 tokens/s (3.3x); 1.4-2.1x on other MoE models. Reading them against their own tables and the independent posts:
- The 3.3x is against llama.cpp's default placement (`-fit on`: dense layers on the GPU, then whole layers' experts as they fit), not against llama.cpp's expert cache, which existed at the same base. The README's own Strata column (103.6 exact) is above tandem.cpp.
- ITLAB, on an RX 9070 XT 16 GB with a port of tandem.cpp: tandem.cpp 45.45 tokens/s (5 runs, 34.96-53.43) against llama.cpp b12191's expert cache 32.56 (3 runs, 31.89-33.51), pinned memory on both: about 1.4x, not 3.3x, few runs, spreads that overlap at the low end; pinning helped both engines more than any other setting (about 30% and 36%). Since 2026-11-07 llama.cpp itself computes a share of missed experts on the CPU (PR #30966, `--moe-cache-cpu-share`); ITLAB found no clear gain from it with pinned memory.
- The README says the results are the author's own; ITLAB reports the author saying in a video that they did not run all tests themselves, and that the AMD path was not ready. Not checked further.
- Reported as a loss in its own table: DeepSeek-V4.1 from SSD 0.87x llama.cpp.
So most of the 3.3x is the expert cache and MTP, both available in llama.cpp; tandem.cpp's own additions are worth about 1.4x in the one independent measurement found, on one AMD machine.

**What could serve here** (read from the patch; hypotheses, none tested):
1. `GGML_CUDA_Q8_CACHE`: llama.cpp quantizes the same activation to q8_1 once per product that reads it (Q, K, V; gate, up); tandem.cpp keeps up to 4 copies per graph evaluation, keyed on tensor, address and shape. It touches only quantized files; a few kernel launches fewer per layer. Cheap to try on the GTX 1050 Ti on the Q4_K_M and Q8_0 files.
2. `GGML_CUDA_MMVF_MAX=8` and `GGML_CUDA_MOE_DEDUP`: vector kernels up to 8 columns for float weights, and an MoE kernel that reads each expert once for all the tokens that chose it. For us the analogue is a fused coded kernel for 2-8 columns: decode once, multiply by several vectors. That would make speculative decoding (MTP, drafts) and small batches pay the decode once; today a batch above one decodes each layer into the slot.
3. The expert cache with coded experts: the cache holds about 1.4x more experts if they stay coded (x3 is 0.70 of BF16). Needs the cache to upload coded experts and the MoE kernel to read them from cache slots.
4. CUDA graphs per batch shape (`GGML_CUDA_GRAPH_KEY_SHAPE`): our coded path turns graphs off (section 32), which section 74 suspects costs 1.2-1.4x on small models off Pascal. Not applicable on Pascal, which has no graphs here.
Not useful here: the Qwen3.8-specific fusions, the server defaults, the SSD path.

**llama.cpp's own cache on OLMoE** (prediction BQ; first attempt failed, see below). GTX 1050 Ti, 4 Ryzen 3 cores, `llama-batched-bench -c 1024 -npp 512 -ntg 128 -npl 1 -fa on`, `run_bq2.sh`, data `results/generation/round50/gen71/`.

| configuration | GPU memory peak | prompt 512, tokens/s | generation 128, tokens/s |
|---|---|---|---|
| plain BF16 -ngl 5 | 3,900-3,901 MiB | 159.89, 167.49 | 13.70, 13.98 |
| x3 coded -ngl 7 | 3,952-3,953 | 156.15, 134.21 | 12.73, 12.47 |
| BF16, experts in host memory, cache 1,024 MiB | 2,458-2,459 | 173.35, 192.61 | 3.52, 3.55 |
| same, cache 2,048 MiB | 3,479 | 198.34, 189.19 | 5.72, 5.83 |
| same, cache 2,560 MiB | 3,866-3,867 | 105.89, 173.94 | 7.13, 7.15 |
| Q4_K_M -ngl 10 | 2,758-2,760 | 630.46, 640.61 | 42.22, 41.72 |
| Q4_K_M, experts in host memory, cache 2,048 MiB | 2,812-2,813 | 590.66, 636.74 | 44.92, 47.14 |

Two runs each; BF16 cache runs with `-lm none` (22 GiB available). On this machine the cache loses in BF16 generation, 0.25-0.52x the rate of plain at 5 layers, and gains 1.07-1.13x on Q4_K_M, whose experts are a quarter of the bytes. Prompts gain 1.1-1.2x at 1,024-2,048 MiB. Our base has no CPU share of the misses, so every miss is an upload over PCIe from this 4-core desktop under WSL; the uploads were not timed. x3 at 7 layers measures 12.47-12.73 here against 15.23±1.30 with `llama-bench` in section 75: different tools and prompts, not reconciled.

**First attempt failed:** `run_bq.sh` gave the cache flags to `llama-gqz-prof`, which has its own argument parser and exits on `-cmoe` (`round50/gen70/`); the rerun used `llama-batched-bench`. BQ4 (same tokens) was dropped with the change of tool.

Predictions: BQ1 missed: 5.72-5.83 tokens/s at 2,048 MiB, under the predicted 8-16 (and under plain, as predicted). BQ2 held: 2,560 MiB generates 2.0x the rate of 1,024. BQ3 held: Q4_K_M with the cache 1.07-1.13x its rate at -ngl 10. BQ4 not tested.

For the expert-cache idea of the review (item 3): on this GPU and CPU the cache only pays when experts are small; coded experts are 0.70 of BF16, still 2.6x Q4_K_M's bytes. Measured on one machine with no CPU share; tandem.cpp's and llama.cpp's newer CPU path were not tried.

## 77. Reusing the q8_1 activations across products: no measurable gain (2026-11-09)

GTX 1050 Ti, repo commit fd4fae7, `results/generation/run_br.sh`. Predictions BR1-BR3. Data in `results/generation/round50/gen72/` (SHA-256 of the files in `sha256.txt`). From the tandem.cpp review (section 76, idea 1; tandem.cpp's `GGML_CUDA_Q8_CACHE`, written again here, ATTRIBUTION.md): `LLAMA_Q8_REUSE=1` (default off) keeps up to 4 q8_1 copies of `mmvq` inputs per graph evaluation, keyed on base tensor, address, shape and strides; off with `GGML_CUDA_GRAPH_OPT=1`, where products may run on other streams.

Same tokens on and off on all five files; the mutant (any copy of the evaluation reused whatever its key) changes them on all five. `llama-gqz-prof -np 32 -n 64 -r 3`, ms per generated token, rounds 0-2 of 2 processes, off / on: Qwen2.5-1.5B Q4_K_M 15.411-15.535 / 15.246-15.508; Q8_0 19.612-19.973 / 19.489-19.975; granite Q4_K_M 6.902-7.186 / 6.887-7.197; granite Q8_0 8.054-8.172 / 8.033-8.280; Qwen3-0.6B Q5_K_M 8.766-8.977 / 8.869-8.918. The ranges overlap on every file: no gain is resolved at this spread (about 1-3%). Kept off by default.

Predictions: BR1 held. BR2: the prediction (0.97-1.00x) is not contradicted, but no gain is shown. BR3 held.

## 78. x3 product by 2-8 vectors with one decode (2026-11-09)

GTX 1050 Ti, repo commit c9629a0, `results/generation/run_bs.sh`. Predictions BS1-BS4. Data in `results/generation/round50/gen73/`. From the tandem.cpp review (section 76, idea 2). `LLAMA_IDX8_X3_COLS=1`: a MUL_MAT over an x3 tensor with 2-8 columns runs `fused_mmvf_x3_c<N>`, which decodes each block of 64 weights once and multiplies it by every column, instead of decoding the layer into the slot and calling llama.cpp's BF16 product. Qwen2.5-1.5B (x3 is the default form, section 75).

**Exact.** Every weight through the kernel with 8 and with 3 columns (column j the basis vector c + j), against the host decode: 197 tensors, 1,543,569,408 weights, 0 wrong in both. The mutant (every column reads column 0) gives 1,349,437,074 and 1,028,131,376 wrong. KLD of columns on against off, `llama-perplexity` with batches of 4 tokens, 4 chunks of 512: mean 0.000000, max 0.000055, same top 100.000%.

**Speed** (`llama-batched-bench -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 -fa on`; total generation tokens/s over all sequences, run 1 / run 2):

| parallel sequences | plain BF16 | x3, columns off | x3, columns on | on / off | on / plain |
|---|---|---|---|---|---|
| 1 | 24.73 / 24.66 | 26.07 / 26.09 | 26.11 / 26.01 | 1.00 | 1.06 |
| 2 | 33.64 / 33.60 | 12.81 / 12.79 | 31.71 / 31.81 | 2.48 | 0.94 |
| 4 | 41.43 / 41.41 | 20.90 / 20.89 | 38.26 / 38.28 | 1.83 | 0.92 |
| 8 | 37.98 / 38.03 | 26.01 / 26.03 | 37.04 / 37.01 | 1.42 | 0.97 |

Ratios on the means of the two runs. With columns off, a step of more than one token decodes every layer into the slot, so 2 sequences generate half the rate of 1. With the kernel, coded stays within 0.92-0.97x plain BF16 at 2-8 sequences, and passes it at 1 (1.06x). Prompts (128 tokens, batches above 8) are unchanged: they take the slot path either way (333-382 against 430-437 tokens/s for plain). One GPU, one model.

Predictions: BS1 held (0 wrong; mutant caught). BS2 held (mean below 0.0001, same top 100%). BS3 half: 1.83x at 4 sequences, under the predicted 2x (2.48x at 2); within 0.7-1.3x plain held (0.92). BS4 held (1.00).

**Default since 2026-11-09** (repo commit 12f7d69, `run_bt.sh`, `round50/gen74/`): `LLAMA_IDX8_X3_COLS` is on unless set to 0; autotune tries 0. With nothing set: 25.87, 32.23 and 38.70 tokens/s at 1, 2 and 4 sequences; with `=0`: 26.01, 12.91, 20.94, as in the table above.

## 79. x3 and the columns kernel on an RTX 4090 (2026-11-09)

RunPod secure cloud, RTX 4090 (sm_89), driver 595.91.07, $0.89/h, 36 minutes, balance $6.09 -> $5.59 ($0.50). No RTX A5000, A6000, A4500 or 3090 could be created (`results/pods/*_cols*/session.log`). `results/pods/pod_run_cols.sh` as the bundle's `pod_run.sh`, patch at repo commit dd49f49. Predictions BU1-BU5. Data in `results/pods/r4090_cols/`. Qwen2.5-1.5B, `llama-batched-bench -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 -fa on`, total generation tokens/s, run 1 / run 2.

Exact: GPU check 197 tensors, 1,543,569,408 weights, 0 wrong with one column, 8 and 3 columns.

| sequences | plain BF16 | x3, columns on | x3, columns off | idx8 |
|---|---|---|---|---|
| 1 | 242.44 / 243.41 | 230.87 / 231.19 | 229.64 / 226.24 | 157.30 / 155.39 |
| 2 | 422.51 / 420.35 | 367.80 / 368.46 | 183.55 / 180.49 | 167.02 / 168.44 |
| 4 | 786.32 / 794.48 | 346.39 / 346.54 | 362.47 / 358.02 | 332.20 / 335.66 |
| 8 | 1,494.24 / 1,499.88 | 365.26 / 365.23 | 705.18 / 706.08 | 652.83 / 654.33 |

- One sequence: x3 / plain time 1.05x, x3 / idx8 0.68x. On this GPU x3 at batch 1 is close to plain BF16 (idx8 1.55x).
- The columns kernel doubles the rate at 2 sequences (2.02x columns off) and loses at 4 (0.96x) and 8 (0.52x). Its generation time grows nearly in proportion to the columns (0.348, 0.739, 1.402 s for 64 steps at 2, 4, 8), so on this GPU it does not share the decode as on the GTX 1050 Ti (section 78). Not located; the kernel reads each column's activations from global memory once per block of 64 weights and keeps one accumulator per column (hypothesis: load issue or registers, not the decode).
- With more sequences plain BF16 scales almost linearly (1,494 tokens/s at 8) and every coded path stays near 700: at 8 sequences the slot path is 0.47x plain.

**Default changed:** `LLAMA_IDX8_X3_COLS` is now the largest column count the kernel takes, default 8 below Volta (section 78) and 2 on newer GPUs (this run), 0 off. *(Superseded by section 80: default 8 on every GPU; noted 2026-12-12, review before publication.)* Two GPUs measured; other Volta-or-newer GPUs take 2 untested. Removed from autotune's switches: autotune measures one sequence, where the kernel does not run.

Predictions: BU1 held. BU2 missed on the good side: 1.05x, under 1.15-1.45. BU3 missed: 0.96x columns off at 4 sequences, on / plain 2.29x. BU4 missed: on / plain 4.1x at 8. BU5 missed: $0.50 against under $0.40 (a 4090 at $0.89/h in place of an A5000 at $0.27).

## 80. One warp per row for the x3 product by 2-8 vectors (2026-11-09)

Section 79 left open why `fused_mmvf_x3_c*` takes time in proportion to the columns on the RTX 4090 (5.6e11 weight-columns/s at 2, 4 and 8, estimated from its times). Reading the kernel: each lane holds one block of 64 weights and reads that block's 64 activations of each column as float4 at a 256-byte stride between lanes, so every load touches 32 cache lines, once per column (hypothesis, not profiled: nvprof does not run under WSL2 and no profiler was used on the pod). New kernel `fused_mmvf_x3_r1..r8` (`idx8-kernels.inc`): one warp per output row; lane l takes weights 2l and 2l+1 of each block, so a warp reads 256 contiguous bytes of each column per block; the escapes before a lane come from two ballots per block and a per-row offset (`esc_row`, 4 bytes per row, built at load); no shared memory, no warp scan. Switch `LLAMA_IDX8_X3_ROWS` (as run here: 1 for 2-8 columns, 2 also for one column, 0 off). Predictions BV1-BV8.

**GTX 1050 Ti** (`run_bv.sh`, repo commit f6305a4, data `results/generation/round50/gen75/`). Qwen2.5-1.5B coded, `llama-batched-bench -c 4096 -npp 128 -ntg 64 -npl 1,2,4,8 -fa on`; generation time of 64 steps in s, run 1 / run 2.

Exact with `=2`: 197 tensors, 1,543,569,408 weights, 0 wrong with one column, 8 and 3 columns. Mutants: every column reads column 0: 0 wrong with one column (as it must), 1,349,437,074 wrong at 8 columns and 1,028,131,376 at 3; escape count without the odd weights: 30,453,558 wrong at 1, 8 and 3 columns.

| sequences | plain BF16 | x3, old columns kernel (then default) | x3, rows `=1` | x3, rows `=2` |
|---|---|---|---|---|
| 1 | 2.573 / 2.584 | 2.371 / 2.446 | 2.439 / 2.455 | 4.494 / 4.482 |
| 2 | 3.779 / 3.812 | 3.886 / 3.891 | 4.686 / 4.661 | 4.649 / 4.657 |
| 4 | 5.974 / 6.140 | 6.587 / 6.498 | 6.125 / 6.115 | 5.963 / 6.083 |
| 8 | 13.317 / 13.202 | 13.727 / 13.687 | 8.364 / 8.514 | 8.500 / 8.369 |

- Rows / old columns kernel time (means of the two runs): 1.20x at 2 sequences, 0.94x at 4, 0.62x at 8. Rows / plain BF16: 1.23x, 1.01x, 0.64x.
- One column (`=2`): 1.86x `fused_mmvf_x3` time. Hypothesis: on this GPU the row kernel is limited by instructions (about 15 per weight for the decode, estimated from the source, against about 3 in `x3_body`); at 8 columns the decode is shared and the activations are read in full lines.

**RTX 4090** (RunPod secure, sm_89, driver 595.91.07, $0.89/h, 32 minutes, balance $5.554 -> $5.119, about $0.44; no RTX 3090 or A5000 could be created, `results/pods/*_rows*/session.log`). `results/pods/pod_run_rows.sh` as the bundle's `pod_run.sh`, patch at repo commit 29fff58. Data `results/pods/r4090_rowss/`. Same model and command; total generation tokens/s, run 1 / run 2; all coded runs with `LLAMA_IDX8_X3_COLS=8` except the slot path (`=0`).

Exact with `=2`: 197 tensors, 1,543,569,408 weights, 0 wrong with one column, 8 and 3 columns.

| sequences | plain BF16 | x3, rows `=1` | x3, rows `=2` | x3, old columns kernel | x3, slot path |
|---|---|---|---|---|---|
| 1 | 243.77 / 243.76 | 231.66 / 230.72 | 188.12 / 188.95 | 229.42 / 230.94 | 230.33 / 228.58 |
| 2 | 423.16 / 422.56 | 352.92 / 352.92 | 352.67 / 353.10 | 362.23 / 362.16 | 181.44 / 181.66 |
| 4 | 789.98 / 790.08 | 656.70 / 657.02 | 657.82 / 658.86 | 340.61 / 340.91 | 360.87 / 361.33 |
| 8 | 1,490.66 / 1,500.22 | 1,116.71 / 1,116.46 | 1,118.44 / 1,119.58 | 360.36 / 360.65 | 702.87 / 702.93 |

- 8 sequences: rows 1.59x the slot path's rate, 3.10x the old columns kernel's; rows / plain time 1.34x (section 79: 2.1x for the best coded path).
- 4 sequences: rows 1.82x the slot path; rows / plain time 1.20x.
- 2 sequences: rows 0.97x the old columns kernel's rate.
- Generation time at 8 / time at 2: 1.26 (0.458 / 0.363 s; old kernel 4.0). The cost per column is gone on this GPU; the hypothesis of the first paragraph fits, but no counter was read.
- One column (`=2`): 1.23x `fused_mmvf_x3` time.

**Defaults changed** (patch after this section): `LLAMA_IDX8_X3_COLS` default 8 on every GPU; the row kernel takes 2-8 columns on Volta and newer and 4-8 below (2-3 stay in `fused_mmvf_x3_c*`, faster there on the GTX 1050 Ti), never one column. `LLAMA_IDX8_X3_ROWS=0/1/2` as above overrides. Two GPUs measured; others untested. Checked on the GTX 1050 Ti with nothing set (`run_bw.sh`, repo commit 3bbb0d6, `round50/gen76/`): `S_TG` 32.00 / 32.24 at 2 sequences, 42.44 / 41.86 at 4, 59.31 / 59.13 at 8, within 3% of the old kernel at 2 and the row kernel at 4 and 8 above (BW1 held).

Predictions: BV1 held. BV2 held at 2 and 4 sequences (1.20x, 0.94x), missed on the good side at 8 (0.62x, under 0.9). BV3 missed: 1.86x. BV4 held. BV5 held: 1.59x the slot path; time ratio 1.26. BV6 held: 1.82x. BV7 missed: 1.23x, over 1.2. BV8 held: about $0.44.

## 81. Why one warp per row is faster in `mmvq` on Pascal: loop length, not loop use (2026-11-11)

One GTX 1050 Ti (driver 560.94, WSL2), patched tree at llama.cpp 8f97d82da, repo commit fc90330, `run_bx.sh`.
Predictions BX1-BX8 (commit 694bbea, before the run). Data `results/generation/round51/gen77/` (`run_bx.log`,
`bx_*.json` per process, `bx_table.txt` and `bx_table.json` from `mmvq_shapes_table.py`, `res_*.txt` from
`cuobjdump --dump-resource-usage`, `clock.csv`). Measured unless labelled.

Method: `mmvq_shapes/mmvq_shapes.cpp` runs one MUL_MAT of one column through ggml's CUDA backend, M copies of the
matrix per graph (at least 64 MB read per compute), 21 timed computes per process, median; the time includes each
node's launch and its q8_1 quantization of the vector. Libraries built from the same source at 1, 2 and 4 warps per
block (`GQZ_MMVQ_NWARPS`), 3 rounds in rotating order, Q4_K, Q6_K, Q8_0, K 512-16384 at N 4096 and N 256-65536 at K
2048 (498 processes, 0 failed). Ratio = 1 warp / 4 warps, median of the per-round ratios. The mmvq.cu and the
library of the shared build were put back after the builds (library sha256 225db1da..., the same as before). SM
clock under load 1,303 MHz median (1-s samples, maximum 1,404), memory 3,504 MHz: lower than the 1,582-1,708 of the
generation runs of sections 48-55; ratios are of libraries run in turn at the same clock.

Check: every library within 5.11e-3 to 5.62e-3 relative L2 of the host sum in double on every shape (the vector is
rounded to 8 bits on the GPU); the mutant that drops one K block gives 0.146-0.416 on all 6 shapes it ran.

**The gain follows how many iterations each thread of a 4-warp block makes, not how full its last iteration is.**
At N 4096 (`bx_table.txt`; it4 = iterations of the K loop at 4 warps):

| it4 | Q4_K | Q6_K | Q8_0 |
|---|---|---|---|
| 1 | 0.631 (K 2048) | 0.825 (K 2048) | 0.507 (K 1024) |
| 2 | 0.588-0.983 (K 2304-4096) | 0.840-0.994 (K 2304-4096) | 0.707 (K 2048) |
| 3 | 0.923, 1.017 (K 5120, 6144) | 0.990, 1.008 | 0.690-0.833 (K 2304-3072) |
| 4 or more | 1.006-1.054 | 1.002-1.038 | 1.003-1.142 |

At K 4096 and above one warp is no faster, and on Q8_0 it is slower at most lengths (1.003-1.142 at K 4096-16384; 1.003 at 8960). The shapes where a
4-warp row fits in one iteration with threads to spare (K 512-1536 on Q4_K and Q6_K) take llama.cpp's `small_k`
form, 4 rows per block: there 4 warps are as fast as one or faster (Q4_K 1.144, 0.948, 1.052; Q6_K at K 1536
1.049). The same block size with one row per block (K 2048) is 1.59x one warp on Q4_K. So the cost is per block of 4
warps doing one short row, and it goes when the block gets more work, from more rows or a longer loop.

Without the per-node part (a line fitted to time against N at K 2048, N 1024-65536): per row, 1 warp / 4 warps is
0.600 on Q4_K, 0.806 on Q6_K, 0.664 on Q8_0 (17.2, 24.5, 25.2 ns against 28.7, 30.4, 37.9 ns per row; intercepts
4.5-15.3 us per node). The ratio is nearer 1 at small N because the per-node time is a larger share (BX5).

Not occupancy, from the static counts: registers are equal at 1 and 4 warps for each type (Q6_K 46, Q4_K 56, Q8_0 64,
unfused kernels), so by Pascal's limits (64 K registers, 32 blocks, 2,048 threads per SM; estimate) 4 warps hold as
many or more warps per SM (Q6_K 40 against 32). The `small_k` kernels at 4 warps differ (4 rows per block): Q6_K 96
registers and 1,536 bytes of shared memory, and with gate and up fused (`has_fusion`) 128 registers and 3,072 bytes,
so 4 blocks, 16 warps per SM (estimate), against 56 registers and 32 warps at 1 warp; Q4_K fused 92, Q8_0 fused 72.
This run times only unfused products. (A first version of this paragraph, in commit 4320282, read the `small_k`
flag of the kernel name as the fusion flag.)

Not explained yet: section 36 measured 0.689 per token on Qwen2.5-1.5B Q6_K, whose rows are K 1536 and 8960, where a
single product here gives no gain (1.049, 1.032). The model's fused gate/up products and the nodes' share are the
next check. What the per-block cost is (the shared-memory sum and barrier, or the block's own latency) is not
separated here either; section 82 tests both by intervention.

Predictions: BX1 held on 1 of 3 (Q8_0 0.247; Q4_K 0.078, Q6_K 0.025) and its reasoning rejected: at equal it4 the
ratio rises with K, not with idle slots; BX2 held on 3 of 3 (rise 0.405, 0.189, 0.347, against at least 0.03);
BX3 held on 1 of 3 (Q6_K 0.825; Q4_K 0.631 and Q8_0 0.707 below their ranges); BX4 held on 1 of 2 (Q8_0 0.570;
Q6_K 1.049, `small_k`); BX5 missed on 3 of 3 (spread 0.11, 0.09, 0.08, the per-node time); BX6 held (equal); BX7
missed (2 warps between on 6 of 13, 1 of 13, 4 of 16 shapes); BX8 held.

The first launch stopped before any timing: the runner's `local lib=... out=$O/bx_${lib}...` expanded `${lib}`
before assigning it (`gen77_failed_unbound/`, fixed in fc90330). While writing the table's mutants, two mutant
runs read a stale `.pyc` (same size, same second) and passed or failed wrongly; they were rerun without bytecode
caching (`PYTHONDONTWRITEBYTECODE=1`).

## 82. The per-block cost of 4-warp `mmvq` blocks, and the 1-warp gain in whole models (2026-11-11)

Same GPU, repo commit 72ec976, `run_by.sh`. Predictions BY1-BY6 (before the run, same commit). Data
`results/generation/round51/gen78/` (`run_by.log`, `by_*.json`, per-token `*_r{1,2,3}.out`, per-node
`prof_*.err.gz`, `by_table.json` from `by_table.py`, `res_*.txt`, `clock.csv`; SM clock median 1,683 MHz over the
run, 1,303-1,708). Two libraries built from section 81's source: `nw4nored` (warps 1-3 return after their loop, no
shared-memory sum and no wait; wrong by design, relative L2 0.73-0.89 on every shape) and `nw4r4` (4 warps, 4 rows
per block at every K, llama.cpp's `small_k` form forced; within 5.11e-3 to 5.39e-3 of the host sum on every shape).
The shared build was put back and checked (library sha256 225db1da... before and after). Measured unless labelled.

**The sum across warps is a small part of the cost; more rows per block remove it.** Single products, N 4096, median
of 3 rounds of per-round ratios (`by_table.json`):

| type, K | 1 warp / 4 | no cross-warp sum / 4 | 4 warps 4 rows / 4 | 4 warps 4 rows / 1 warp |
|---|---|---|---|---|
| Q4_K 2048 | 0.635 | 0.926 | 0.558 | 0.876 |
| Q4_K 4096 | 0.960 | 0.954 | 0.773 | 0.809 |
| Q4_K 8192 | 1.034 | 0.997 | 0.780 | 0.767 |
| Q6_K 2048 | 0.821 | 0.982 | 0.688 | 0.843 |
| Q6_K 8192 | 1.035 | 1.003 | 0.811 | 0.790 |
| Q8_0 1024 | 0.500 | 0.921 | 0.466 | 0.929 |
| Q8_0 2048 | 0.679 | 0.974 | 0.620 | 0.886 |
| Q8_0 8192 | 1.092 | 1.018 | 0.994 | 0.904 |

Removing the sum and its wait gives 0.880-1.018 of the 4-warp time over the 15 shapes (at most 12 % saved, none from K
4096); a block of 4 warps given 4 rows is
faster than both 1 warp and 4 warps with one row at every K from 2048 on all three types (0.767-0.904 of 1 warp). At K
1024 4 rows per block are slower than 1 warp on Q6_K (1.190) and Q4_K (1.046). Registers do not decide it: the 4-row
Q6_K kernel takes 96 registers (5 blocks, 20 warps per SM, estimate) and is still 0.843 of 1 warp at K 2048.

So, located by intervention on this GPU: a block of one row at one column has a cost of its own that a short loop
does not amortize; the cross-warp sum is under an eighth of it. What the rest is (block launch and retirement,
the wait for the block's slowest warp, the latency of its first loads) is not separated: no counters under WSL2
(section 38). Four rows per block also share each loaded block of the vector across 4 rows, a second effect this
run does not separate from the first.

**Whole models** (per token, median of round 1, 3 rounds in turn; ratio = median of per-round ratios):

| model | 1 warp / 4 warps | 4 warps without `small_k` / 4 warps | section 36 or the stock control |
|---|---|---|---|
| Qwen2.5-1.5B Q6_K | 0.689 | 0.791 | 0.689 |
| Qwen2.5-1.5B Q4_K_M | 0.732 | 0.980 | 0.732 |
| Qwen2.5-1.5B Q8_0 | 0.835 | 0.999 | 0.829 |
| Qwen3-1.7B pure Q4_K | 0.779 | 1.002 | 1/1.305 = 0.766 |
| Qwen3-1.7B pure Q6_K | 0.937 | 1.000 | 1/1.090 = 0.917 |
| Qwen3-1.7B pure Q8_0 | 0.881 | 0.999 | 1/1.142 = 0.876 |

On Qwen2.5-1.5B Q6_K most of the gain is one kernel: its rows of K 1536 take `small_k` at 4 warps, and the fused
gate/up product then runs a 4-row kernel at 128 registers and 3,072 bytes of shared memory (section 81). Turning
`small_k` off alone gives 0.791; in the per-node profile the fused gate/up node carries 0.837 of the MUL_MAT time
difference between 4 warps and 1 (15,195 against 8,648 us per token). On the other files `small_k` changes nothing
(0.980-1.002) and the gain spreads over the products of K 1536-2048.

The per-node profiles (a wait after each node) are weaker evidence than the per-token times: on Qwen2.5-1.5B Q4_K_M
they sum to more at 1 warp than at 4 (30,794 against 24,455 us per token) while the token is faster at 1 warp (14.87
against 20.30 ms). Only the Q6_K profile, whose direction the `small_k` run confirms, is used above.

What this says for other GPUs (hypothesis): the useful quantity is work per block, from rows per block or the loop
length per warp, not the warp count itself, and the best point depends on the card's cost per block and on K. The
next step on this card is 4 warps with several rows per block in whole models (single products: 0.767-0.904 of the
current 1-warp default from K 2048).

Predictions: BY1 missed at K 2048 (0.926 Q4_K, 0.974 Q8_0, against at most 0.85), held at K 8192 (0.997-1.018);
BY2 held on 2 of 3 (Q4_K 0.876, Q8_0 0.886; Q6_K 0.843, faster than the range); BY3 held; BY4 held on 6 of 6; BY5
held (0.791; Qwen3 0.999-1.002); BY6 held (0.837).

## 83. Rows per block at one column below Volta (2026-11-11)

Same GPU, repo commit 5523461, `run_bz.sh`. Predictions BZ1-BZ5 (before the run, same commit). Data
`results/generation/round51/gen79/` (`run_bz.log`, `bz_*.json`, `*_r{1,2,3}.out`, `bz_table.json` from
`bz_table.py`, `res_*.txt`, `clock.csv`; SM clock median 1,670 MHz, 1,303-1,708). Six libraries from section 81's
source with 1, 2 or 4 warps and 2 or 4 rows per block at one column for every K (`small_k`'s choice overridden),
with section 81's nw1, nw2, nw4. The shared build was put back and checked (sha256 225db1da... before and after).
Measured unless labelled.

**Exact.** Each row variant's output bytes equal those of the library with the same warps and one row, on all 12
shapes (FNV-1a of the output); with 1 warp and 4 rows the generated tokens equal 1 warp's on all six models.

**Single products** (N 4096, time / nw1, median of 3 rounds of per-round ratios; `bz_table.json`):

| type, K | nw1r2 | nw1r4 | nw2r2 | nw2r4 | nw4r4 | best |
|---|---|---|---|---|---|---|
| Q4_K 1536 | 0.820 | 0.799 | 1.077 | 0.999 | 0.953 | 0.799 |
| Q4_K 2048 | 0.824 | 0.789 | 0.875 | 0.822 | 0.894 | 0.789 |
| Q4_K 6144 | 0.810 | 0.766 | 0.829 | 0.776 | 0.786 | 0.766 |
| Q4_K 8960 | 0.812 | 0.752 | 0.796 | 0.743 | 0.749 | 0.743 |
| Q6_K 1536 | 0.888 | 0.832 | 0.926 | 0.877 | 0.965 | 0.832 |
| Q6_K 2048 | 0.901 | 0.855 | 0.870 | 0.848 | 0.827 | 0.827 |
| Q6_K 6144 | 0.860 | 0.815 | 0.855 | 0.794 | 0.850 | 0.794 |
| Q6_K 8960 | 0.873 | 0.827 | 0.844 | 0.802 | 0.807 | 0.802 |
| Q8_0 1536 | 0.895 | 0.878 | 0.897 | 0.887 | 0.901 | 0.878 |
| Q8_0 2048 | 0.878 | 0.879 | 0.867 | 0.868 | 0.889 | 0.867 |
| Q8_0 6144 | 0.906 | 0.877 | 0.915 | 0.894 | 0.866 | 0.866 |
| Q8_0 8960 | 0.888 | 0.869 | 0.878 | 0.893 | 0.902 | 0.869 |

Every shape has a row variant at 0.743-0.878 of the current 1-warp default; 1 warp with 4 rows is within 0.012 of
the best on 9 of 12.

**Whole models gain less** (per token / nw1, median of 3 rounds of round 1):

| model | nw1r4 | nw2r2 | nw4r4 |
|---|---|---|---|
| Qwen2.5-1.5B Q4_K_M | 0.981 | 1.009 | 1.359 |
| Qwen2.5-1.5B Q6_K | 1.059 | 0.977 | 1.459 |
| Qwen2.5-1.5B Q8_0 | 0.989 | 0.941 | 1.111 |
| Qwen3-1.7B pure Q4_K | 0.948 | 0.918 | 1.138 |
| Qwen3-1.7B pure Q6_K | 0.973 | 0.945 | 1.176 |
| Qwen3-1.7B pure Q8_0 | 0.957 | 0.894 | 0.973 |

2 warps with 2 rows is the best of the three on 5 of 6 files (0.894-0.977), and 1.009 on Qwen2.5-1.5B Q4_K_M.
The single products here are unfused; in the models gate and up run fused. With 4 rows the fused kernels take more
registers (Q6_K 128 at 1 warp and at 4 warps, Q4_K 91-92, Q8_0 72; 2 warps with 2 rows: 72, 63, 56; `res_*.txt`),
which fits 4 rows losing on Qwen2.5-1.5B Q6_K, whose fused gate/up node is most of the token (section 82). That is a
hypothesis: fused products were not timed alone.

So on this card the 1-warp default is not the best point: more rows per block are faster on every single product
measured, and 2 warps with 2 rows is 2-11 % faster per token on 5 of 6 files. No default is changed in this section:
a choice by type, K and fusion, and a check on more files (IQ4_XS, Q5_K, other families), come first.
*Note 2026-11-12:* done in section 84 (rule by type and fusion, 14 files, three families) and 84b (Ampere, Ada).

Predictions: BZ1 held (12 of 12); BZ2 held (best at K 2048 0.789, 0.827, 0.867; at K 6144 and 8960 0.743-0.869);
BZ3 missed (Q6_K at K 1536: 0.832 with 1 warp and 4 rows); BZ4 held (Qwen3-1.7B best 0.918, 0.945, 0.894;
Qwen2.5-1.5B Q6_K with 4 warps and 4 rows 1.459); BZ5 held (6 of 6).

Sections 81-83 together answer section 36's open question on this GPU: a 4-warp block with one row has too little
work for its cost per block; 1 warp gains by giving each block a longer loop, and more rows per block gain more. The
sum across warps is a small part. The idea of a per-card table of rows per warp is also Strata's (`ATTRIBUTION.md`).

## 84. Warps and rows per block by type, plain and fused products apart (2026-11-12)

GTX 1050 Ti, repo commit c80d841, `run_ca.sh` with `mmvq_ca/mmvq_ca.patch` on section 81's source. Predictions CA1-CA7
(same commit, before the run). Data `results/generation/round51/gen80/` (`run_ca.log`, `ca_*.json` and `.err`,
`*_r{1,2,3}.out`, `ca_table.json` from `ca_table.py`, `ca_rule.h`, `res_*.txt`, `clock.csv`; SM clock median 1,657
MHz). The patch adds four macros: warps and rows per block at one column on the GENERIC and PASCAL tables, for plain
products and for products with fusion (gate, bias or scale in the kernel), by type, for Q4_K, Q5_K, Q6_K, Q8_0,
IQ4_XS; 0 keeps the table. Single products: six plain shapes and three gate/up pairs that the backend fuses
(`mmvq_shapes ... glu`, new), 3 rounds, time per product / orig's (the build's default, 1 warp, 1 row), median of
per-round ratios. The shared build was put back and checked (sha256 225db1da... before and after). Measured unless
labelled.

**The rule** (`ca_rule.h`, chosen by `ca_table.py choose` before phase B: per type and mode the valid variant with the
lowest geometric mean of time / orig): plain products 1 warp with 4 rows for all five types (geometric means 0.778
IQ4_XS to 0.885 Q8_0); fused gate/up 1 warp with 2 rows (Q4_K 0.873, Q5_K 0.936, Q6_K 0.960, Q8_0 0.957), IQ4_XS
unchanged (1 warp, 1 row, 1.000). Fused products lose with 4 rows (geometric means 0.988-1.207) and with 2 or 4 warps
(0.967-1.882), which fits section 83's hypothesis that the fused kernel's registers set the limit there; registers
are in `res_*.txt`, not timed apart from the fusion.

**Exact.** Every variant with more than one row gives the output bytes of the same warps with one row, on all 45
shapes; the patch with every macro 0 (ca0) gives orig's bytes on all 45. The mutant (host sizes the grid of a fused
product as a plain one) fails the relative-L2 check on the three gate/up pairs (0.85-0.89) and passes on the six plain
shapes.

**Per token** (`llama-gqz-prof`, 128 tokens, median token time / orig's, median of 3 rounds of per-round ratios):

| file | rule | w1r4 everywhere | w2r2 everywhere | ca0 |
|---|---|---|---|---|
| Qwen2.5-1.5B Q4_K_M | 0.902 | 0.973 | 1.006 | 1.003 |
| Qwen2.5-1.5B Q6_K | 0.951 | 1.010 | 0.984 | 1.000 |
| Qwen2.5-1.5B Q8_0 | 0.955 | 0.988 | 0.955 | 0.997 |
| Qwen2.5-1.5B IQ4_XS | 0.982 | 1.071 | 1.084 | 1.005 |
| gemma-2-2b-it Q4_K_M | 0.886 | 0.929 | 0.937 | 0.996 |
| gemma-2-2b-it Q6_K | 0.914 | 0.946 | 0.947 | 0.999 |
| gemma-2-2b-it Q8_0 | 0.949 | 0.956 | 0.955 | 0.996 |
| gemma-2-2b-it IQ4_XS | 0.916 | 0.973 | 1.020 | 0.997 |
| Qwen3-1.7B pure Q4_K | 0.899 | 0.941 | 0.921 | 1.004 |
| Qwen3-1.7B pure Q5_K | 0.923 | 0.982 | 0.930 | 0.998 |
| Qwen3-1.7B pure Q6_K | 0.932 | 0.976 | 0.933 | 0.996 |
| Qwen3-1.7B pure Q8_0 | 0.956 | 0.972 | 0.948 | 1.004 |
| Qwen3-1.7B C3 Q4_K_M | 0.909 | 0.961 | 0.935 | 1.013 |
| Qwen3-1.7B C3 Q5_K_M | 0.921 | 1.006 | 0.945 | 1.010 |

The rule is faster than the current default on all 14 files (0.886-0.982, median 0.922) and gives the same generated
tokens on all 14 (it keeps 1 warp, so each row's sum is unchanged). It is the fastest of the three on 12 of 14 and
within 0.008 of 2 warps with 2 rows on the other two (Q8_0 files).

**Single products, the rule against orig** (phase B, 3 more rounds): plain 0.729-1.270 by the median of 21 computes,
fused 0.844-0.997. The two plain shapes above 1 (Q4_K K 2048 N 1024: 1.270; Q5_K K 1536 N 1536: 1.185) are short
products (25-45 µs) whose computes fall in two modes about 10 µs apart within one process; the median flips between
them (rule at K 2048: medians 34.3, 24.0, 34.0 µs, minimums 24.5, 23.7, 23.8; orig minimums 26.1-26.4). By the minimum
of each process the rule is 0.736-0.929 on the 30 plain shapes and 0.855-1.029 on the 15 fused (the ones near 1 are
IQ4_XS, which the rule leaves as it is). The same bimodality puts ca0 outside 0.97-1.03 on 4 of 45 shapes (0.762-1.076
by median, 0.94-1.03 by minimum) with the same bytes as orig. Not located; it was not seen in sections 81-83's
products, which were at least 64 MB too.

No default is changed in this section. Predictions: CA1 missed (bytes 45 of 45, time within 0.97-1.03 on 41 of 45, not
43; the bimodal short products); CA2 held; CA3 held (1 warp, 4 rows; 0.821, 0.859, 0.885); CA4 partly missed (Q6_K's
fused choice has 2 rows and w1r4's geometric mean 1.074 is above w2r2's 0.996, as predicted; but the fused choice is
above 0.95 of orig on Q6_K 0.960, Q8_0 0.957 and IQ4_XS 1.000); CA5 held (at most 0.97 on 13 of 14, none above
1.01; within 0.01 of the better uniform variant or faster on 14 of 14); CA6 held (0.996-1.013, same tokens 14 of 14);
CA7 held (14 of 14).

### 84b. The same study on one Ampere and one Ada GPU (GENERIC table)

RunPod secure cloud: RTX 4090 (sm_89, $0.89/h, 72 min) and A40 (sm_86, $0.59/h, 78 min), both driver 595.91.07,
CUDA 12.8; balance $5.05 -> $3.16 for both. No RTX 3090 or A6000 could be created on community or secure cloud
(`results/pods/{r3090_cb,r3090_cbs,a6000_cb,a6000_cbs}/session.log`), so the A40 (GA102, the 3090's chip) stands for
Ampere. `results/pods/pod_run_cb.sh`, repo commit 1c6e9e2, predictions CB1-CB6. Data
`results/pods/{r4090_cbs,a40_cbs}/out/` (`ca_table.json`, `ca_rule.h`, `bench.log`, `run.log`; SM clock median 2,520
and 1,740 MHz). Same libraries, shapes and rule procedure as above, with at least 256 MB of weights per compute; orig is
llama.cpp's GENERIC table: 4 warps at one column, and small_k's rows (as many as warps) when K is short.

Exact on both: ca0's bytes equal orig's on 45 of 45 shapes (time 0.998-1.002); more rows keep the bytes of one row on
all 45; the mutant fails on the three gate/up pairs only.

**The default is near the best for plain products here.** Best geometric mean over the plain shapes per type
(variant / orig): 4090 0.967-0.995, A40 0.958-0.997; per token, the 1050 Ti's 1 warp with 4 rows everywhere is
1.001-1.103 on these GPUs.
The rules differ by GPU (`ca_rule.h`): plain 2 or 4 warps with 1, 2 or 4 rows; fused 4 warps with 1 row on the A40
and 1 or 2 warps with 1 row on the 4090. Fused geometric means: A40 0.838-1.000, 4090 0.899-0.994; the largest gain
is IQ4_XS's, where orig's small_k puts 4 rows per block on all three gate/up shapes (`bench.log`) and the rule 1.

Per token (median of 3 rounds of per-round ratios to orig; * = generated tokens differ from orig's, expected wherever
the warps change):

| file | 4090 rule | 4090 w2r2 | 4090 w1r4 | A40 rule | A40 w2r2 | A40 w1r4 |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_K_M | 0.993* | 0.998* | 1.042* | 0.951 | 0.997 | 1.044* |
| Qwen2.5-1.5B Q6_K | 1.006* | 0.991* | 1.058* | 0.933 | 0.988* | 1.032* |
| Qwen2.5-1.5B Q8_0 | 1.008* | 1.014* | 1.095* | 1.004 | 1.021* | 1.103* |
| Qwen2.5-1.5B IQ4_XS | 0.954 | 0.957* | 1.029* | 0.907 | 0.932* | 1.007* |
| gemma-2-2b-it Q4_K_M | 0.981* | 0.993* | 1.001* | 1.003 | 1.000* | 1.030 |
| gemma-2-2b-it Q6_K | 0.981* | 0.990* | 1.024* | 0.987 | 1.004 | 1.030 |
| gemma-2-2b-it Q8_0 | 0.996* | 0.998* | 1.034* | 0.996* | 1.018* | 1.065* |
| gemma-2-2b-it IQ4_XS | 0.973 | 1.014* | 1.032* | 0.949 | 1.036* | 1.054* |

The per-card rules gain 0-9 % per token (medians 0.987 on the 4090, 0.969 on the A40, against 0.922 on the 1050 Ti),
and lose up to 0.8 % on two 4090 files. ca0 is 0.986-1.012 with the same tokens on 8 of 8 on both.

**What carries over.** The mechanism (work per block against a cost per block) is general, but the best point is per
card: the 1050 Ti wants 1 warp and 4 rows for plain products, the Ampere and Ada GPUs keep about llama.cpp's 4 warps
with one row. Fused gate/up products take at most 2 rows per block in all three rules (1 on the A40 and 4090, 2 on
the 1050 Ti except IQ4_XS). Each card's rule was chosen and checked on the same products (selection and test overlap on the single
products; the per-token runs are separate). Two GPUs of each newer generation were not measured.

Predictions: CB1 held on both; CB2 held on both; CB3 missed on both (no type at 0.95 or below for plain products; best
0.967 and 0.958); CB4 held (all five types differ on both); CB5 held on the 4090 (0.954-1.008, median 0.987) and missed
low on the A40 (0.907 on Qwen2.5-1.5B IQ4_XS, under 0.93; the rest 0.933-1.004, median 0.969); CB6 held on both.

## 85. KV cache types in llama.cpp: quality, speed, memory (2026-11-12)

Stock llama.cpp 8f97d82da. Desktop GTX 1050 Ti (`results/kv/run_ka.sh`, repo commit 1c6e9e2; `run_kc.sh`, cfaefd3) and
the two rented GPUs of section 84b (RTX 4090, A40; `pod_run_cb.sh`). Predictions KA, KB, KC (before each run). Data
`results/kv/desktop/{ka1,kc1}/` and `results/pods/{r4090_cbs,a40_cbs}/out/kv/` (`run_ka.log`, `kld_*.out`,
`bench_*.jsonl`, `ka_table.txt` from `ka_table.py`, `clock.csv`). Measured unless labelled.

**What llama.cpp does by default** (read in the source): K and V in f16; flash attention `auto` (on where supported);
for a quantized K or V, a Hadamard rotation of each head (K: the largest power of two dividing the head size, 128 here;
V: 64), off only with `LLAMA_ATTN_ROT_DISABLE=1`; the CUDA build compiles flash attention's vector kernel, the one used
to generate tokens, for the K-V pairs q4_0-q4_0, q8_0-q8_0, f16-f16, bf16-bf16 only (`GGML_CUDA_FA_QUANTS`), and any
other pair converts K and V to f16 on every call, with a warning.

**Quality.** Mean KLD of the next-token distribution against the f16 cache's, 16,384 scored tokens per cell, flash
attention on. Qwen3-1.7B: pure Q6_K on the desktop (Q8_0 plus an 8k f16 cache does not fit 4 GB), Qwen/Qwen3-1.7B-GGUF
Q8_0 on the pods. Texts: desktop L1 (English) and L3 (code) of the mixed-precision repo's long-context set; pods
WikiText-2 test. Context c: the second half of each c-token chunk is scored.

| K / V | 1050 Ti L1 4k | L1 8k | L3 4k | L3 8k | 4090 4k | 16k | 32k | A40 4k | 16k | 32k |
|---|---|---|---|---|---|---|---|---|---|---|
| f16 (control) | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 | 0.00000 |
| bf16 | 0.001726 | 0.001655 | 0.001678 | 0.001382 | 0.00167 | 0.00159 | 0.00152 | 0.00166 | 0.00156 | 0.00152 |
| q8_0 | 0.002448 | 0.002218 | 0.002850 | 0.002659 | 0.00235 | 0.00206 | 0.00174 | 0.00227 | 0.00203 | 0.00191 |
| q8_0, no rotation | 0.010105 | 0.007371 | 0.008354 | 0.007467 | 0.00743 | 0.00645 | 0.00455 | 0.00715 | 0.00595 | 0.00450 |
| q8_0 / q4_0 | 0.008264 | 0.007375 | 0.008169 | 0.007279 | 0.00762 | 0.00660 | 0.00541 | 0.00805 | 0.00667 | 0.00566 |
| q5_1 | 0.033880 | 0.030190 | 0.046109 | 0.045315 | 0.03166 | 0.02705 | 0.02127 | 0.02937 | 0.02678 | 0.02230 |
| q4_0 | 0.348341 | 0.282555 | 0.302592 | 0.294368 | 0.27501 | 0.24876 | 0.25032 | 0.27787 | 0.24342 | 0.25030 |
| q4_0, no rotation | 1.548675 | 1.867643 | 1.413716 | 1.902450 | 1.52518 | 2.44945 | 1.41901 | 1.52855 | 2.43992 | 1.41213 |

On this model q8_0 costs about 0.002, the rotation cuts q8_0's KLD 2.4-4.1 times and q4_0's 4.4-10.0 times, and q4_0 is
far off even rotated (same top token on 79.9-83.9 % of positions). 4 bits on V alone (q8_0 / q4_0) costs 0.005-0.008.

**K is the sensitive half, by family** (`run_kc.sh`, L1, context 4096, stock build; Qwen2.5-1.5B-Instruct Q8_0 and
gemma-2-2b-it Q6_K from bartowski):

| model | q8_0 / q8_0 | q8_0 / q4_0 | q4_0 / q8_0 | q4_0 / q4_0 |
|---|---|---|---|---|
| Qwen3-1.7B (pure Q6_K) | 0.002448 | 0.008264 | 0.336985 | 0.348341 |
| Qwen2.5-1.5B (Q8_0) | 0.002934 | 0.006455 | 6.287123 | 6.314516 |
| gemma-2-2b-it (Q6_K) | 0.000682 | 0.002395 | 0.003750 | 0.005127 |

A 4-bit K breaks Qwen2.5-1.5B (KLD 6.29, same top token on 4.8 % of positions) and Qwen3-1.7B; gemma-2-2b takes it
(0.0038). V at 4 bits costs 0.002-0.008 on all three. Why K differs by family was not measured (hypothesis: a few
large K channels in the Qwen models, which a 4-bit block with one scale per 32 values cannot hold).

**Speed.** llama-bench tg64 (64 generated tokens after `depth` tokens of context), rate / the f16 cache's, same build
and GPU, 3 repetitions:

| K / V | 1050 Ti, depth 8192 | 4090, depth 32768 | A40, depth 32768 |
|---|---|---|---|
| f16, tokens/s | 31.5 | 146.2 | 92.9 |
| f16, flash attention off | 0.418 | 0.899 | 0.704 |
| bf16 | 0.631 | 0.983 | 0.444 |
| q8_0 | 1.001 | 1.283 | 1.240 |
| q8_0, no rotation | 0.793 (one repetition at 17.3, the others 29.2, 28.4) | 1.291 | 1.241 |
| q4_0 | 0.959 | 1.482 | 1.329 |
| q8_0 / q4_0 (not compiled) | 0.593 | 0.531 | 0.523 |
| q5_1 (not compiled) | 0.479 | 0.513 | 0.515 |

At 32k tokens the f16 cache read per generated token (3.76 GB) is about twice the weights, so the smaller caches are
faster on the newer GPUs; on the 1050 Ti at 8k q8_0 equals f16. The pairs without a compiled kernel run at about half
speed at depth. Prompt processing (pp512) with any cache is 0.78-1.04 of f16's except with flash attention off on the
newer GPUs (0.145-0.254 at depth 16-32k). bf16 is slow at depth on the 1050 Ti and the A40 but not on the 4090 (not
located). The desktop's timings have single slow repetitions (also f16 without flash attention: 14.2, 14.2, 11.1).

**Compiling the missing pair** (`run_kc.sh`: the stock tree built again with `GGML_CUDA_FA_QUANTS` plus q8_0-q4_0 and
q8_0-q5_1, 775 s on the desktop): no fallback warning; q8_0 / q4_0 generates at depth 8192 at 29.7 tokens/s against
16.2 with the default build (1.83x), 0.949 of q8_0's 31.3 and 0.914 of f16's 32.5 in the same build; at depth 4096
35.8 against 22.4. Its KLD is unchanged (0.008264 in both builds). q8_0 / q5_1 in the new build: KLD 0.003990, 28.4
tokens/s at depth 8192.

**Memory** (computed from the formats, not read from the log, which does not print it at the default level): per
token Qwen3-1.7B keeps 28 layers x 8 KV heads x 128 values for K and for V; f16 114,688 bytes; q8_0 0.531 of that
(8.5 bits per value), q8_0 / q4_0 0.406, q5_1 0.375, q4_0 0.281. At 32,768 tokens: f16 3.76 GB, q8_0 2.00 GB,
q8_0 / q4_0 1.53 GB, q4_0 1.06 GB.

**What to use, on this evidence** (three models, KLD only; no downstream task was measured):
- `-ctk q8_0 -ctv q8_0` (rotation on, as by default): about half the memory, KLD about 0.002 on the Qwen models,
  generation as fast as f16 or faster at long context. Safe on all three GPUs.
- q8_0 K with q4_0 V: 0.41 of f16's memory at KLD 0.005-0.008, but only with a build that compiles the pair
  (`-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16;q8_0-q4_0"`); with the default build it runs at about
  half speed.
- Not q4_0 for K on Qwen-family models; not `LLAMA_ATTN_ROT_DISABLE`; not flash attention off; not bf16 on Pascal.

Predictions:
- KA: KA1 held (KLD 0.000000, same top token 99.994-100 %); KA2 held (0.002218-0.002850); KA3 missed (q4_0 0.283-0.348,
  not 0.01-0.06); KA4 partly missed (q4_0 without rotation 4.4-6.6 times the rotated KLD, held; q8_0 differs by
  0.0048-0.0077, not under 0.002); KA5 not checked (the log does not print the size); KA6 held (q8_0 1.001, q4_0 0.959,
  the two pairs without a kernel 0.593 and 0.479); KA7 held (0.418); KA8 held (0.001382-0.001726).
- KB: KB1 partly missed (KA1, KA2 and the q4_0 half of KA4 hold on both GPUs at all three contexts; q8_0 with and
  without rotation differ by 0.0026-0.0051; KA5 not checked); KB2 missed on both (q4_0 at 32k 0.250 against 0.275 and
  0.278 at 4k); KB3 held (q8_0 1.283 and 1.240; q4_0 1.482 and 1.329; pairs without a kernel 0.513-0.531).
- KC: KC1 missed by 0.001 (no fallback; q8_0 / q4_0 at 0.949 of q8_0's rate, under 0.95); KC2 held (equal KLD);
  KC3 held (0.003990 against 0.008264); KC4 held on Qwen3-1.7B (41 times) and Qwen2.5-1.5B (974 times), missed on
  gemma-2-2b (1.57 times).

## 86. q8_0-q4_0 compiled into our build; autotune suggests KV cache types (2026-11-12)

At the author's request: the rows-per-block rule of section 84 stays off by default, q8_0 K with q4_0 V is compiled into
our patch's build, and autotune tests KV cache types and suggests them. Predictions KD; data
`results/kv/desktop/kd1/`; script `results/kv/run_kd.sh`; one GTX 1050 Ti, llama.cpp 8f97d82 + `gqz_stream.patch`.

**Build.** `gqz_stream.patch` now sets the default `GGML_CUDA_FA_QUANTS` to
`q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16`; the desktop's `build-cuda` was rebuilt with it (607 s). The KV cache
stays f16 unless `-ctk`/`-ctv` say otherwise. f16 speed of the two builds (Qwen3-1.7B pure Q6_K, generation of 64 tokens,
measured): one pair of runs before and after the rebuild differed (41.4 against 35.8 tokens/s at depth 4096); three
alternated rounds against the old list rebuilt in a separate directory (`alt/`) gave equal rates at 4096 and 0.82-0.89 at
8192; eight alternated rounds at depth 8192 alone (`alt2/`) gave per-round medians of 33.8-34.0 tokens/s in both builds,
with one sample at about 17 tokens/s in each. We read this as no difference between the builds and a second, slower mode
of some processes when one process runs several depths (hypothesis; not located).

**autotune** (`autotune/autotune.py`, step 6, README): on the plain file, with the chosen settings, f16, q8_0-q8_0,
q8_0-q4_0 and q4_0-q4_0 are measured for generation at depth 0 and 8,192, KLD against the f16 cache on the GPU (2 chunks
of 2,048 tokens of C1p.txt) and cache size (estimated from the header). It suggests, never applies, among the types under
KLD 0.01 (our threshold): the smallest cache at least 98 % as fast as f16 at depth, and the smallest at any speed. A pair
the build does not compile raises an alert. `test_autotune.py` checks the choice and the size (by hand: Qwen3-1.7B at
4,096 tokens, 448 MiB f16, 182 MiB q8_0-q4_0); five mutants fail it. The first run read the size from a log line that
llama.cpp does not print at its default verbosity and so suggested nothing (KD6); the rerun (`rerun/`) uses the estimate.

| model | KLD q8_0-q8_0 | q8_0-q4_0 | q4_0-q4_0 | rate at depth 8192 / f16 (q8/q8, q8/q4, q4/q4), two runs | suggested |
|---|---|---|---|---|---|
| Qwen3-1.7B pure Q6_K | 0.002461 | 0.007569 | 0.428874 | 0.913-0.976, 0.930-0.970, 0.936-0.974 | `-ctk q8_0 -ctv q4_0` (slower at depth) |
| Qwen2.5-1.5B Q8_0 | 0.004898 | 0.009114 | 5.890163 | 0.841-0.889, 0.863-0.865, 0.816-0.904 | `-ctk q8_0 -ctv q4_0` (slower at depth) |
| gemma-2-2b-it Q6_K (depth 8064) | 0.000748 | 0.002871 | 0.006321 | 0.685-0.803, 0.711-0.759, 0.699-0.739 | `-ctk q4_0 -ctv q4_0` (slower at depth) |

Measured, `rerun/*/report.md` and `q3/report.md` (the first run's speed column; KLD was identical in both runs).
On this GPU every quantized cache generated slower than f16 at depth 8192 (0.69-0.98), so autotune suggests them for
memory only; section 85 had q8_0 at 1.00 at depth 8192 on this GPU (KA6), and 1.24-1.28 at 32,768 on
the RTX 4090 and A40. The whole run on Qwen3-1.7B kept the defaults for the three flash-attention switches (none gained
2 %).

Not done: the rows per block of section 84 are compile-time macros (`GQZ_CA_*` in `mmvq_ca.patch`), not switches the
patch reads at run time, so autotune cannot try them yet.

## 87. Warps and rows per block at run time; autotune tries them (2026-11-12)

At the author's request: section 84's rule stays off by default, and autotune should find it. Predictions RT and RU;
code `results/generation/mmvq_rt/` (`apply_mmvq_rt.py`, now in `gqz_stream.patch`; `rt_check.py`; `run_rt.sh`,
`run_ru.sh`); data `results/generation/mmvq_rt/desktop_{rt1,ru1}/`; one GTX 1050 Ti.

**The switches.** `LLAMA_MMVQ_PLAIN=WxR` (plain products) and `LLAMA_MMVQ_FUSED=WxR` (products with a gate, bias or
scale), W warps and R rows per block, each 1, 2 or 4, for Q8_0, Q6_K, Q5_K, Q4_K and IQ4_XS at one column on the
GENERIC and PASCAL tables. The kernel took W and R as compile-time constants, so the nine pairs are compiled ahead per
type and fusion (two template parameters) and one is chosen at launch. Unset, nothing changes. Build of `mmvq.cu`'s
target 79 s on the desktop.

**Checks** (`rt_check.py`, 5 types x 3 shapes: K 2048 N 1024 and K 8960 N 1536 plain, a gate/up pair K 1536 N 8960;
measured): unset, the output bytes equal the old library's (section 86's build-kdold) on 15 of 15; for each pair the
launch log shows 32W threads and R rows with the right fusion flag, the relative L2 against the host is under 1e-2, and
the bytes are equal across R at one W; the other mode's variable and an invalid value (3x1, which prints a warning)
change nothing: 0 failed checks in 180 runs. A mutant (plain products launched with a grid of R rows per block and a
kernel that computes one) fails 90 checks.

**autotune** (`--no-kld --no-kv`, generation of 64 tokens at depth 0; values `-`, 1x4, 1x2, 2x2, 4x1 for plain and
`-`, 1x2, 1x1, 2x1, 4x1 for fused). The first run (RT, one process per value) missed the rule: on this GPU some
processes run every setting a few percent slower, and single samples fall to about half rate, with every setting
(`desktop_rt1/at_*/runs.jsonl`). gemma-2-2b-it's default ran at 40.1 and 37.3 tokens/s in two processes, so the
needed gain became 14.3 % and 1x4 (44.1) was refused. autotune now runs each value in 3 processes, alternated, counts
the best process's median, and takes the noise from the gap between the default's two best processes; confirmation
likewise (`ROUNDS`). Second run (measured; time tuned / defaults from the confirmation's best processes):

| file | chosen | tg at depth 0 | tg at 4096 | pp 512 at 0 | section 84, rule per token |
|---|---|---|---|---|---|
| gemma-2-2b-it Q4_K_M | PLAIN 1x4, FUSED 1x2 | 0.863 | 0.903 | 0.960 | 0.886 |
| Qwen2.5-1.5B Q4_K_M | FUSED 1x2 | 0.957 | 0.949 | 1.004 | 0.902 |
| Qwen3-1.7B pure Q6_K | FUSED 1x2 | 0.982 | 0.976 | 0.981 | 0.932 |

On the two Qwen files 1x4 for plain products measured 2.4 % and 3.4 % over the default and was refused, under the
noise of that measure (6.8 % and 3.8 % needed). Fused 1x2 was chosen on all three, as in section 84's rule. The
prompt is not computed by these kernels; its ratios are noise. The best-of-processes rule assumes the slow processes
are a disturbance outside the setting (hypothesis, as in section 84; not located). More processes per value would
lower the needed gain at a proportional cost in time; not tried.

## 88. autotune of section 87 on a rented Ampere GPU (2026-11-12)

The author asked whether autotune can be expected to work on any machine. Predictions AT; script
`results/pods/pod_run_at.sh` (our patch at 8f97d82, autotune of repo 8b997a4, CPU KLD and KV step on); data
`results/pods/at_retry/at_RTXA5000_secure/`. RunPod secure cloud, RTX A5000 24 GB (sm_86, GENERIC table), driver
595.91.07, CUDA 12.8, 96 host cores, $0.27/h, 32 min (build 949 s, autotune 15 min for four runs; balance $3.16 ->
$3.03). Eight earlier creations (A6000, A5000, RTX 4090, RTX 5090, RTX PRO 4500; community and secure) failed for lack
of machines within two minutes; `results/pods/pod_retry.sh` retries a list of GPUs every 10 minutes.

Measured (`out/at_*/report.md`; time tuned / defaults, best process's median):

| file | chosen | tg at 0 | tg at 4096 | KLD vs CPU, defaults -> tuned | KV suggestion (rate at depth ~8k / f16) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_K_M | FUSED 1x2 | 0.964 | 0.963 | 0.012715 -> 0.012131 | smallest: q8_0-q8_0 (0.808), KLD 0.009186 |
| gemma-2-2b-it Q4_K_M | PLAIN 2x2 | 0.971 | 0.978 | 0.006875 -> 0.007093 | q4_0-q4_0 (0.990), KLD 0.008309 |
| Qwen3-1.7B Q8_0 | defaults | 1.000 | 1.000 | 0.002204 -> 0.002204 | q8_0-q8_0 (0.992); smallest q8_0-q4_0 (0.971) |
| gemma-2-2b-it Q4_K_M, again | PLAIN 1x4, FUSED 2x1 | 0.939 | 0.954 | 0.006875 -> 0.006669 | smallest: q4_0-q4_0 (0.975) |

- It ran unchanged on this GPU: four exits 0, no failed run, tuned KLD within the defaults' on all four.
- The measure is quieter than on the GTX 1050 Ti: the gap between the default's two best processes was 0.1-0.6 %
  (2-7 % on the desktop), so the 2 % floor decides. Gains found: 3-6 % in generation, none on Qwen3-1.7B Q8_0.
- The choice is not stable when values tie: on the same file, PLAIN 2x2 then 1x4 (239.4 against 239.3 tokens/s in
  the second run), and FUSED default then 2x1 (2x1 measured +1.0 % in the first run, +2.6 % in the second). Between two
  runs a setting moved by about 2 %, more than the 0.1-0.6 % gap between processes within a run, which therefore
  underestimates the noise that matters for a choice. Both runs' settings were faster than the defaults when
  confirmed (0.971, 0.939).
- KV: on this GPU the quantized caches were not faster than f16 at depth about 8k (0.80-0.99; section 85 had them
  faster at 32k on the A40 and RTX 4090). On Qwen2.5-1.5B q8_0's KLD was 0.009186 here against 0.004898 on the GTX 1050
  Ti (same file, same text and context), so q8_0-q4_0 (0.014272) fell over the 0.01 threshold.
- Section 84b's A40 rule (plain at most 4 warps with 1-4 rows, fused 4x1) differs from what autotune chose here; the
  A5000 and A40 share the chip but not the memory or clocks, and 84b timed single products, not whole models.

## 89. autotune: a tie rule and a second look; two runs per file (2026-11-12)

After section 88's flips between runs. `autotune.py`: `choose()` treats the values that beat the default by the needed
gain and lie within that gain of the best one as tied, and takes the first in `KNOBS`' order; a value other than the
default is then measured again against the default in 3 new processes and kept only if `choose()` keeps it again.
`test_autotune.py` checks both with section 88's numbers (two mutants fail it). Replaying `choose()` on section 88's
stored measures gives PLAIN 1x4 in both RTX A5000 gemma-2-2b-it runs (they had chosen 2x2, then 1x4). Predictions RV;
script `results/generation/mmvq_rt/run_rv.sh`; data `desktop_rv1/`; GTX 1050 Ti, section 87's build, two files, two
runs each, alternated (measured):

| file | run 1 | run 2 | tg at depth 0, time tuned / defaults |
|---|---|---|---|
| gemma-2-2b-it Q4_K_M | PLAIN 1x4, FUSED 1x2 | PLAIN 1x4, FUSED 1x2 | 0.882, 0.883 |
| Qwen2.5-1.5B Q4_K_M | FUSED 1x2 | PLAIN 1x4, FUSED 1x2 | 0.930, 0.909 |

Clear gains are now found the same way twice (gemma-2-2b-it's 1x4, about 10 % in both looks; FUSED 1x2, 3-7 %).
A gain near the 2 % floor still flips: Qwen2.5-1.5B's PLAIN 1x4 measured +1.8 % against a needed 3.0 % in run 1
(the default's processes 62.39, 67.54, 66.53) and +2.4 % then +2.0 % in run 2. Such a choice changes the speed by
about 2 % either way; making it repeatable would need a margin on both sides of the floor or more processes.

## 90. autotune on two models split between GPU and CPU (2026-11-12/13)

At the author's request: autotune on models that do not fit the GTX 1050 Ti's 4 GB, as a baseline before
re-encoding them. DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (MoE, 16B, 2.4B active, 27 layers, 10.36 GB) and
Qwen2.5-Coder-14B-Instruct Q4_K_M (dense, 48 layers, 8.99 GB), bartowski's files (ATTRIBUTION.md). Predictions MZ;
script `results/autotune_split/run_mz.sh`; data `results/autotune_split/desktop_mz1/`; desktop (4 cores, 23 GiB in
WSL); autotune as of repo d9c7824 (the run logs record repo commit 208bd60, noted 2026-12-12, review before publication) with the CPU KLD and the KV step at depth 4096.

Measured (`at_moe/report.md`, `at_dense/report.md`):

| | MoE | dense |
|---|---|---|
| placement (layers on the GPU, ladder) | 8 of 27 (6-11 tried; 9+ slower) | 19 of 48 (20 spills: 2.86 after 5.01 tokens/s) |
| generation at depth 0 / 4096 (tokens/s) | 15.17 / 3.64 | 4.07 / 1.30 |
| prompt 512 at depth 0 / 4096 | 205.3 / 63.9 | 65.5 / 33.6 |
| switches kept | none | none |
| KLD against the CPU | 0.015228 | 0.002462 |
| KV suggestion (rate at depth 4096 / f16, KLD) | q8_0-q8_0 (1.435, 0.007012) | q4_0-q4_0 (1.678, 0.008252) |
| autotune's time | 61 min | 142 min |

*Correction 2026-11-13:* "layers on the GPU" counts `-ngl`, which in llama.cpp is the repeating layers plus the output
matrix (`src/llama-model.cpp:1667`, 8f97d82da: the GPU takes layers n_layer + 1 - ngl onward and the output). `-ngl 8`
on the MoE is 7 of 27 layers and the output; `-ngl 19` on the dense model is 18 of 48 (layers 30-47) and the output.

- No switch survived: on the dense file PLAIN 1x4 measured +24 % in the first look (3.72 -> 4.62 tokens/s) and +0.2 %
  in the second; its processes run at about 3.7 or about 4.6 tokens/s whatever the setting, so the first look
  compared modes, and the second look caught it. FA's PB_MAX on the MoE (+2.2 %) also fell in the second look.
- With part of the model on the CPU, quantized KV caches generate faster at depth than f16 (1.2-1.7x at 4096), unlike
  the fully offloaded runs of sections 86-88. On Qwen2.5-Coder-14B even q4_0 K stays under KLD 0.01, unlike
  Qwen2.5-1.5B (5.9-6.3, sections 85-86).
- The MoE's cache sizes are overstated: the estimate counts 16 heads of 192 + 128 values, while DeepSeek-V2 keeps a
  compressed latent per token (MLA); its ratios between types hold only roughly.
- MoE placement by experts (`-ngl 99 -ncmoe N`, not tried by autotune) was slower here: best 13.0-13.3 tokens/s
  (N 21) against 15.7-16.8 with `-ngl 8` at depth 0, and 2.1-3.0 against 2.8-4.1 at depth 4096 (`depth_ref/`).
- The MoE's generation falls from 15.2 to 3.6 tokens/s between depth 0 and 4096, also with all attention on the GPU
  (`-ncmoe`); not located.

## 91. Code tests of the two split models, baseline before re-encoding (2026-11-13)

Predictions CE; script `results/code_eval/run_ce.sh` with `code_eval.py`; data `results/code_eval/desktop_ce1/`;
desktop, our build with autotune's settings from section 90 (MoE `-ngl 8`, dense `-ngl 19`, no switch, f16 cache),
`-fa on`, llama-server at context 4096. Inputs: Flask 3.1.0's `src/flask` (pallets/flask ab81496, BSD-3-Clause,
337,843 bytes, sha256 7a835856...), HumanEval (openai/human-eval b9453e8, MIT, sha256 b796127e...). Greedy decoding,
EvalPlus-style instruction, each program run in its own process with 15 s wall, 10 s CPU, 2 GiB.

| | DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (MoE) | Qwen2.5-Coder-14B-Instruct Q4_K_M (dense) |
|---|---|---|
| Flask perplexity (16 x 2048 tokens) | 2.2475 +/- 0.0348 | 2.0074 +/- 0.0238 |
| HumanEval pass@1 (164) | 134 (0.817) | 149 (0.909) |
| failures: assertion / missing module / index / timeout | 28 / 1 / 1 / 0 | 13 / 1 / 1 / 0 |
| generation during HumanEval | 11.57 tokens/s (65,844 tokens, 95 min) | 3.14 tokens/s (43,019 tokens, 228 min) |

*Note 2026-11-14:* since this date `code_eval.py` takes an unclosed block (an answer cut by max_tokens) as the code,
as EvalPlus does, instead of the whole answer. Rescored with it (`humaneval/summary_rescored_open.json`): 134 and 149,
no problem changes (the MoE has two answers at 768 tokens, which fail either way; the dense model none).

Measured. Both solve 130 problems, the MoE alone 4, the dense alone 19, neither 11. The six prompt answers are in
`*/prompts/*.md`. The logits of the Flask perplexity are kept on the desktop (`base_moe_q4km.kld` 3.35 GB,
`base_dense_q4km.kld` 4.98 GB, not in git) for the KLD of the re-encoded files.

Harness error, kept: the dense model first scored 0/164. It opens code blocks as ``` with "python" on the next line,
and the extraction kept that line as code (NameError in all 164). `extract_code` now drops a first line that is only
a language name (test and mutant in `test_code_eval.py`); `code_eval.py rescore` scored the stored answers again
(`summary_rescored.json`), on the controlling machine, not the desktop. The MoE's score did not change (134).

## 92. The two split models in the lossless container (2026-11-13)

The author chose to code the two Q4_K_M files of sections 90-91 losslessly with our container (GQZ2, `gguf_pack.py`)
and look at speeds. Predictions GZ; script `results/autotune_split/run_gz.sh`; data
`results/autotune_split/desktop_gz1/` (dense) and `moe_run2/` (MoE); desktop, our build. Q5_0 is not a GQZ2 type
and stays raw; `gguf_read.py` first stopped on it (fixed: it now knows the sizes of Q4_1, Q5_0, Q5_1, Q2_K and Q3_K;
test and mutant in `test_gguf_pack.py`).

| | dense (Qwen2.5-Coder-14B) | MoE (DeepSeek-Coder-V2-Lite) |
|---|---|---|
| `.gqz` / `.gguf` bytes | 8,818,392,250 / 8,988,111,072 (98.11 %) | 10,149,315,611 / 10,364,416,768 (97.92 %) |
| restored byte for byte (Python; llama-gqz-unpack) | yes; yes | yes; yes |
| pack, Python unpack, C++ unpack (s) | 2,157, 1,882, 265 | 1,885, 770, 237 |

`llama-bench -p 512 -n 32 -r 3 -fa 1` at autotune's `-ngl` (dense 19, MoE 8), three rounds alternated (MoE `.gguf`
six); tokens/s, best round's median (all rounds in `run_gz.log`):

| | dense prompt | dense generation | MoE prompt | MoE generation |
|---|---|---|---|---|
| `.gguf` | 62.3 | 4.39 | 202.1 | 17.04 |
| `.gqz`, decoded at load | 65.8 | 4.38 | 204.3 | 15.91 |
| `.gqz`, `LLAMA_GQZ_LIVE=1`, same `-ngl` | 39.9 | 0.49 | 98.0 | 0.93 |
| same, one layer more | 39.7 | 0.44 | 87.1 | 0.52 |
| same, two layers more | 39.9 | 0.39 | 82.6 | 0.44 |

- **Lossless coding saves 2 % of these files.** The container's 96-97 % on earlier Q4_K files (section 10) is not
  reached here: bartowski's Q4_K_M has Q6_K in a quarter of the dense model and raw Q5_0 in a sixth of the MoE.
- **Decoded at load, the coded file runs as the plain one** (dense equal; MoE generation 0.93 in its best round, the
  other rounds of both files overlap). Peak GPU memory while the coded file runs is 3,937-3,955 MiB against
  3,495-3,876 MiB for the `.gguf` (nvidia-smi every 0.5 s), close to the 4,096 MiB of the card; whether the GPU
  decode at load leaves memory allocated was not checked.
- **Kept coded in VRAM, generation is 9x (dense) and 18x (MoE) slower**: every GPU layer is decoded for every token
  (section 31's 6.96x was a BF16 model fully on the GPU). It saves no memory that nvidia-smi shows, and one or two
  layers more on the GPU make it slower still. On these files the lossless path gives nothing at run time; its gain is
  2 % of disk.

## 93. The re-quantized 14B dense model through autotune and the code tests (2026-11-13/14)

Predictions QT; script `results/requant/run_qt.sh`, then `chain_qt2.sh` and `chain_qt3.sh` (below); data
`results/requant/desktop_qt1/`; desktop, same build as sections 90-91 (libggml-cuda f6a352784bb8d893), repo
d218a923. Two files of Qwen2.5-Coder-14B-Instruct from mixed-precision-quantization (its RESULTS.md, sessions QC and
QD): the tuned Q4_K_M-C3 (8,988,111,136 bytes, sha256 0d4432a68f4ef4ee) and the QD eqtime arm (9,019,609,408 bytes,
66a0f8f49e2338e8). The Flask KLD is against bartowski's file's logits (section 91), not against BF16.

Measured (`at_*/report.md`, `ce_*/ppl.out`, `ce_*/humaneval/summary_rescored_open.json`):

| | bartowski Q4_K_M (sections 90-91) | tuned Q4_K_M-C3 | eqtime |
|---|---|---|---|
| autotune placement | `-ngl 19` | `-ngl 18` | `-ngl 18` (code tests at 17, below) |
| generation at depth 0 / 4096 (tokens/s, autotune) | 4.07 / 1.30 | 4.03 / 1.42 | 4.38 / 1.38 |
| switches kept | none | none | none |
| KLD against the CPU (autotune) | 0.002462 | 0.002084 | 0.002589 |
| KV suggestion (rate at 4096 / f16, KLD) | q4_0-q4_0 (1.678, 0.008252) | q4_0-q4_0 (1.558, 0.008011) | q4_0-q4_0 (1.534, 0.008578) |
| Flask perplexity | 2.007399 +/- 0.023840 | 2.005166 +/- 0.023792 | 1.998014 +/- 0.023630 |
| PPL / bartowski's (KLD mode) | 1 | 0.998887 +/- 0.001332 | 0.995325 +/- 0.001517 |
| KLD against bartowski's file, same top | 0 | 0.010958, 97.196 % | 0.016074, 96.744 % |
| HumanEval pass@1 (164) | 149 (0.909) | 149 (0.909) | 148 (0.902) |
| generation during HumanEval (tokens/s) | 3.14 | 3.166 | 3.093 (`-ngl 17`) |

- **On the code tests the three files tie.** 145 problems pass on all three and 13 on none; the tuned file and
  bartowski's differ on 4 (2 each way), eqtime and bartowski's on 5 (2 / 3). One greedy run per file; a few problems
  move with any change of weights (section 91), so differences of 1-3 problems are not resolved. Flask perplexity:
  the tuned file's ratio is 0.8 standard errors from 1; eqtime's is 3.1 from 1 (0.9953 +/- 0.0015), 0.5 % lower than
  bartowski's, on 16 chunks of one source tree.
- The KLD between files says how far each is from bartowski's, not which is closer to BF16; mixed-precision-
  quantization measured that (tuned: 0.77-0.85 of bartowski's KLD against BF16).
- Generation speed in autotune's runs is noisy on this desktop (processes at two speed levels, section 90), and the
  placement ladders overlap (eqtime: 17/0 4.79, 18/0 4.44, 18/1 4.82, 19/0 4.80 tokens/s).

Failures, kept:

- **autotune's placement did not fit llama-server.** With eqtime at `-ngl 18`, `run_ce.sh` passed the Flask
  perplexity and the six prompts, then llama-server (`-c 4096 -np 1 -fa on`) aborted at the first HumanEval request:
  CUDA out of memory in `ggml_cuda_pool_vmm::alloc` from `ggml_cuda_mul_mat_q` (`ce_eqtime/server.err`; the 164
  "failed requests" in `ce_eqtime/humaneval/summary.json` are this, not a score). llama-bench had run the same `-ngl 18`
  at depth 4096 in autotune without error. Not located: the server's own buffers, or other use of the card by Windows
  at that moment (nvidia-smi was not logged during the run). autotune never runs the server, so a placement it picks can
  fail there; a check in llama-server at the context in use, or a margin, is still to do. `chain_qt3.sh` reran the code
  tests at `-ngl 17` (`ce_eqtime_ngl17/`, autotune dir copied with only that change); the Flask KLD was the same at 17
  and 18 (0.016074).
- **The desktop lost power** (2026-11-13, about 22:37 UTC) during the tuned file's HumanEval. 22 problems were kept,
  the torn last line was dropped (file kept as `humaneval/samples.partial_2026-11-14.jsonl`), and `chain_qt2.sh` ran
  the remaining 142 with the same server settings (`server_resume.err`).
- autotune's last check of eqtime shows prompt speed at depth 0 of 96.6 tokens/s in the first default process and
  55-68 in the five after it, defaults and "tuned" alike (no switch was set, so the two arms ran the same command).
  The 1.441 "time tuned / defaults" in its table compares the best process's median of each arm, and is that drop,
  not a setting; autotune flagged the 60 % spread. Not located.

The desktop code (d218a923) predates the extraction of unclosed code blocks (section 91, note 2026-11-14); both files'
answers were rescored with it on the controlling machine (`summary_rescored_open.json`): no problem changed. Time: the
two autotune runs 7,145 s and 7,674 s; the HumanEval runs 13,687 s (tuned, in two parts) and 13,874 s (eqtime).

## 94. The 2026-11-14 patch on the desktop: build, exactness, llama.cpp's own options, placement at depth (2026-11-14)

Predictions NX; script `results/nx/run_nx.sh` (run by `chain_nx.sh`); data `results/nx/desktop_nx1/`; desktop
(GTX 1050 Ti, driver 560.94, nvcc 12.6, 4 CPUs), repo e2fa18ad. The patch (`gqz_stream.patch`, sha256
edfae3b264c70b10) applied to llama.cpp 8f97d82da in a new tree and built in 906 s with the same CMake options as the
current build (both `CMakeCache.txt` compared); libggml-cuda 30d19b6d3f3435ee (new) against f6a352784bb8d893 (current).

Exactness (`check_new.txt`): section 87's 15 cases (5 types x 3 shapes) through `mmvq_shapes`, 180 runs of the new
library against the current one, 0 failed checks.

Speed: llama-bench `-p 0 -n 64 -fa 1 -r 3`, one process per setting and round, three rounds alternated; tokens/s,
median of the 9 samples (per-process medians in `run_nx.log` and `b_*.jsonl`). Dense: the tuned Qwen2.5-Coder-14B
Q4_K_M of section 93 at `-ngl 18`; MoE: DeepSeek-Coder-V2-Lite Q4_K_M at `-ngl 8`.

| | dense | MoE |
|---|---|---|
| current build | 4.373 | 15.891 |
| new build, defaults | 3.945 | 16.957 |
| new, `LLAMA_CUDA_GRAPHS_PASCAL=1` | 4.453 | 17.184 |
| new, `-t 3` (default 4) | 3.480 | 16.447 |
| new, `--poll 0` (default 50) | 4.375 | 15.851 |
| MoE at depth 4096, `-fa 1` / `-fa 0` | | 3.671 / 8.861 |
| dense at depth 4096, `-ngl 18` / `-ngl 17` | 1.404 / 1.501 | |

- **On the MoE at depth 4096, flash attention off generates 2.41x as fast as on** (8.861 against 3.671; each round
  2.20-2.45x, every `-fa 0` process above every `-fa 1` process). This locates most of the MoE's fall with depth
  (section 90: 15.2 to 3.6 tokens/s) in the FA kernel for DeepSeek-V2's head sizes (576/512) on Pascal, as the
  2026-11-13 reading of the source supposed; `-fa 0` at depth 0 and the KLD of `-fa 0` were not measured. autotune
  does not try `-fa`.
- **`-t 3` is slower on the dense file** (0.849-0.882 of the default per summary statistic); on the MoE 0.89-0.99.
- The other differences are inside this desktop's noise: the dense file's processes run at about 3.7 or about 4.6
  tokens/s whatever the setting (section 90), and single samples of the MoE fall to 8-12. New against current build,
  graphs, `--poll 0`: 0.90-1.13 on the dense file depending on the statistic (median of 9, mean, best process). One
  exception, not located: every MoE process of the new build (16.77-17.00) was faster than every one of the current
  build (15.84-16.19), 1.05-1.17x; the CMake options are the same, the current tree also carries other local edits
  (33 changed files against 8f97d82da). *Note 2026-11-14:* located in section 95: the current build is stale; the
  same tree rebuilt from scratch runs as the NX build.
- **Placement at depth** (`autotune --kv-only --place-depth 4096`, `at_depth/report.md`): the ladder at depth 4096 chose
  `-ngl 17` with `GGML_CUDA_NO_PINNED=1` (1.56 tokens/s against 1.43 for 18). Measured after it, `-ngl 17` (without
  the switch) against `-ngl 18`, both at depth 4096: 1.069-1.086x. P1's arithmetic (2026-11-13 review: fewer GPU layers
  free room for the cache, 1.30 to about 3.5 tokens/s, about 2.7x) was wrong; where the time at depth goes on the dense
  file was not measured.

GPU clock during the run (`clock.csv`, every 5 s): 1683-1695 MHz in 503 of 1,467 samples, 139 MHz (idle between
processes) in 195.

## 95. Why the NX build generated faster on the MoE: the current build, not the patch (2026-11-14)

At the author's request, after section 94 (every NX-build process 1.05-1.17x the current build's on
DeepSeek-Coder-V2-Lite at `-ngl 8`). Predictions NXS1-NXS4; scripts `results/nx/swap_nx.sh` and `clean_nx.sh`; data
`results/nx/desktop_nxs{1,2,4}/`; llama-bench `-ngl 8 -p 0 -n 64 -fa 1 -r 3`, one process per setting and round,
4 rounds alternated; tokens/s, median of 12 samples.

| run | current build | NX build | other |
|---|---|---|---|
| nxs1: libraries swapped | 16.302 | 17.131 | old binaries + new libggml-cuda 16.758; new binaries + old libggml-cuda 17.024 |
| nxs2: one old library in the NX build | 16.051 | 16.804 | libggml-cpu 16.623; libggml-base 16.950; libllama(-common) 16.149 |
| nxs4: current tree rebuilt from scratch | 16.173 | 16.707 | rebuilt 16.925 |

- **The patch is not the cause.** The source trees differ only in the patch's CUDA changes, which compile the same
  kernels for sm_61 (the PASCAL table and its guard select the same branch at cc 6.1; graphs stay off without the
  switch). The difference does not follow libggml-cuda (nxs1), nor any single other library (nxs2).
- **The current tree rebuilt from scratch runs as the NX build** (1.013x), and the current build stays 3-4 % below both
  (nxs4). The current build's libraries date from different days (libggml-base and libggml-cpu 2026-11-06, libggml-cuda
  and libllama 2026-11-12), same compiler (GCC 13.3.0) and CMake options; libggml-cpu's code differs from the NX
  build's (disassembly, about 7,000 lines) with the same source. Which objects were stale was not located.
- Across the four runs the current build is 1.03-1.07x slower by the median; single processes of every build fall to
  about 15 tokens/s at times (section 90's two levels), so one run of 4 rounds resolves 3-5 % only by the median.

Consequence: speed comparisons between the current build and a new one from 2026-11-06 to 2026-11-14 carry this
3-5 % on the MoE; the NX build (or a clean rebuild) is the reference from here. Section 94's NX2 reading ("not
located") is answered here.

## 96. autotune's flash attention step and server check on the desktop; the two speed levels (2026-11-14/15)

Predictions FV1-FV4, NZ1-NZ3; script `results/fv/run_fv.sh` (repo commit e134c48f, NX build, libggml-cuda
30d19b6d3f3435ee); data `results/fv/desktop_fv1/`; GTX 1050 Ti, driver 560.94, Windows power plan Balanced.

**NZ.** llama-bench `-p 0 -n 64 -fa 1 -r 3`, 6 rounds alternated; tokens/s, median of each process.

| file | setting | per-process medians | spread (max-min)/max | best |
|---|---|---|---|---|
| DeepSeek-Coder-V2-Lite Q4_K_M, `-ngl 8` | default | 12.29 15.29 16.59 17.03 15.22 17.03 | 27.9 % | 17.035 |
| | `--cpu-strict 1` | 15.65 16.79 16.80 15.90 17.02 16.65 | 8.1 % | 17.022 |
| 14B tuned Q4_K_M, `-ngl 18` | default | 4.46 4.01 4.41 3.77 4.43 4.37 | 15.5 % | 4.456 |
| | `--cpu-strict 1` | 4.27 4.38 4.60 4.36 4.58 4.43 | 7.2 % | 4.598 |

- Threads pinned to cores (`--cpu-strict 1`) halved the spread on both files (measured, one run of 6 rounds) but did
  not remove it; single samples still fall (MoE 10.14, dense 3.58).
- `--prio 2` could not run: setting a high priority under WSL needs privileges, and llama-bench exits on the failure.
  Not tried with privileges.

**FV.** `autotune --kv-only --kv-depth 4096`, which since commit c6d31af9 runs the server check and the flash
attention step.

| file | placement | server check | KV suggestion | fa off / on: pp d0, pp d4096, tg d0, tg d4096 | KLD off vs on |
|---|---|---|---|---|---|
| MoE | `-ngl 10`, pinned | 10: ok | q8_0-q8_0, KLD 0.006948 | 1.139, 1.682, 0.938, 1.817 | 0.006111 |
| eqtime | `-ngl 17`, no pinned | 17: ok | q4_0-q4_0, KLD 0.008578 | 0.965, 0.786, 0.976, 1.206 | 0.001588 |

- Both files get `-fa 0` suggested. On eqtime it costs the prompt at depth (0.786), which the rule does not weigh;
  the report shows the row. Off rules out a quantized V cache, so the two suggestions exclude each other.
- The MoE ladder chose 10 layers here, 8 in section 90; its single-process values include a slow one (9 layers pinned,
  11.74), the levels above. The section 93 abort (`-ngl 18`) did not recur because the ladder did not choose 18.

## 97. Our patch on llama.cpp v1.0.0 (2026-11-15)

At the author's request. Predictions LV; patch `llamacpp_gqz/gqz_stream_v1.patch` (commit 61d1d4e2; what changed in
the port: `llamacpp_gqz/README.md`); script `results/v1/run_v1.sh`; data `results/v1/desktop_v1/`. Desktop GTX 1050
Ti, driver 560.94, CUDA 12.6. Three builds for sm_61, same `GGML_CUDA_FA_QUANTS`: stock v1.0.0 (b1b770d90), patched
v1.0.0, and the NX build (patched 8f97d82da, section 95's reference).

**Build.** The first patched build failed on one log line in `mmq.cuh` that used names v1.0.0 changed
(`results/v1/desktop_v1_fail_build/`); fixed, it built. The OpenCL part of the patch was not built (no Intel run).
*Note 2026-11-15:* the OpenCL part builds: patched v1.0.0 with `GGML_OPENCL=ON`, embedded kernels, Khronos headers, on
an x86-64 Linux machine with no GPU llama.cpp accepts (`results/v1/controller_ocl_build/`, exit 0; the one OpenCL
warning is upstream code). No kernel ran: OpenCL kernels compile at load, and the only device there (Mesa llvmpipe)
is dropped by the backend, which accepts Adreno and Intel only. Run on the Intel GPU the same day (below).

**On the Intel GPU** (2026-11-15; predictions LW1-LW7; `results/intel/build_cl_v1.sh`, `run_lw.sh`, data
`results/intel/out_lw/`). Section 43's machine, driver and last run (IQ) with patched v1.0.0 built for SSE 4.2 (static,
Khronos headers), and section 43's binary (8f97d82da + patch at 1d182f4) in the same run, processes alternated, 3 per
build and path. Qwen3-0.6B F16 and its idx8 file; prompt 32, 32 tokens; median over processes of each process's last
round, ms per token. Measured.

| path | patched v1.0.0 | old binary | v1 / old | section 43 |
|---|---|---|---|---|
| llama.cpp's kernels (`GQZ_CL_FA=0 GQZ_CL_1ROW=0`) | 278.0 | 260.6 | 1.067 | 250 |
| our F16 kernels | 203.9 | 208.2 | 0.979 | 179 |
| idx8, coded in memory (`LLAMA_IDX8_CL=1`) | 515.1 | 511.6 | 1.007 | 505 |

- All 18 processes exit 0 with the same tokens as section 43 (sha prefix 6f9c19a43f7c).
- `LLAMA_IDX8_CHECK` on every weight: 0 wrong of 595,984,384 (197 tensors); section 43's mutant: 160,465,351 wrong of
  161,873,920 in 3 tensors.
- KLD at batch 1 against llama.cpp's kernels: mean -0.00000 for F16 and idx8, the same lines as section 43.
- Spread: the old binary's processes on llama.cpp's kernels gave 259.5, 260.6, 281.5 ms, so the 1.067 is not located.
  Both binaries are slower than in section 43 on this day (the box had 1.9 GB of swap in use).
- The Q5_K_M file was not run (not on hand, little disk on the box).

**Exactness, patched v1.0.0.**
- mmvq at one column (`rt_check.py`, section 87's 15 cases x 13 settings): 0 failed checks; with the defaults, output
  bytes equal to the NX build's in all 15, although v1.0.0 changed the activation block sum (these five types do not
  read it at one column).
- idx8 on Qwen3-0.6B BF16 (`at_idx8/report.md`): `LLAMA_IDX8_CHECK` 788 checks, 0 wrong; tokens plain and coded equal;
  KLD to a CPU reference 5.5e-05 plain, 5.6e-05 coded. `LLAMA_IDX8_T=512` aborts with CUDA "invalid argument", as it
  did on 8f97d82da builds (8 earlier autotune runs, exit -6); autotune records it as a failed value and keeps 256.
- GQZ2: `llama-gqz-unpack` restores `bf16.gqz` to `model-bf16.gguf` byte for byte; mean KLD of the `.gqz` against the
  `.gguf` -0.000000, same top 100.000 %, decoded at load and with `LLAMA_GQZ_LIVE=1` (8 chunks of 512).

**Speed.** llama-bench `-p 512 -n 64 -fa 1 --cpu-strict 1 -r 3`, 4 rounds, builds alternated; tokens/s, best
process's median (spread (max-min)/max of the 4 processes in brackets).

| file | test | NX | patched v1.0.0 | stock v1.0.0 | patched / NX | patched / stock |
|---|---|---|---|---|---|---|
| Qwen2.5-1.5B Q4_K_M, `-ngl 99` | pp512 | 1033.48 (1.3 %) | 1035.02 (1.6 %) | 979.60 (0.2 %) | 1.001 | 1.057 |
| | tg64 | 62.32 (0.5 %) | 62.88 (0.4 %) | 45.18 (0.3 %) | 1.009 | 1.392 |
| 14B tuned Q4_K_M, `-ngl 18` | pp512 | 95.52 (0.3 %) | 95.86 (0.4 %) | 92.60 (0.3 %) | 1.004 | 1.035 |
| | tg64 | 4.23 (2.8 %) | 4.25 (1.5 %) | 4.25 (3.2 %) | 1.003 | 0.998 |
| DeepSeek-Coder-V2-Lite Q4_K_M, `-ngl 8` | pp512 | 190.59 (1.0 %) | 192.01 (1.4 %) | 189.79 (1.1 %) | 1.007 | 1.012 |
| | tg64 | 16.54 (13.4 %) | 17.34 (12.2 %) | 15.68 (2.8 %) | 1.048 | 1.106 |

- The port runs as the NX build: 1.001-1.009 on the two files without the MoE's spread; on the MoE 1.048, inside its
  12-13 % spread between processes (section 96's two levels; `--cpu-strict 1` here, still 12-13 % for these two builds).
- Against stock v1.0.0 the patch keeps its gain where the GPU does the work: generation 1.392x on Qwen2.5-1.5B Q4_K_M
  (section 87's 1 warp at one column). On the dense split file generation is the same (0.998); prompts gain 3.5-5.7 %,
  which the predictions did not expect (not located).
- Upstream's own changes between 8f97d82da and v1.0.0 were not measured alone (no stock 8f97d82da build in this run).

## 98. First AMD GPU: one MI300X (2026-11-26)

Predictions AM and AMA (`PREDICTIONS.md`, committed before the runs). One MI300X VF (gfx942, wave64, 64 KiB of LDS per
CU), ROCm 10.2 image, llama.cpp v1.0.0 (b1b770d90) stock and with `gqz_stream_v1.patch`, both `GGML_HIP` for gfx942.
Droplets (AMD Developer Cloud credits): 623476164 with idx8-kernels' second session (AM attempts 1-2), and 623565027
for AM3-AM6 and AMA (07:04:34-08:01:09 UTC, `s3/droplet_times.txt`; about $2.5 at the $2.59/h list price, estimated).
This paragraph said "three droplets" before the 2026-11-26 review; only these two served this section's work (the
watchdog's logs also hold 623599870, lost before running, and 623607727, section 99). Data `results/amd/mi300x_2026-11-26/`
(`attempt1_out/`, `attempt2_TRANSCRIBED.md`, `s3/`). Measured unless labelled.

**What the patch needed on HIP** (none of it had been compiled by hipcc before; all fixed in `gqz_stream_v1.patch`, CUDA
code unchanged): the x3 kernels' 3-argument `__shfl_xor_sync` and their 32-bit ballot (read before the run); direct
`cuda_fp16.h`/`cuda_runtime.h` includes, three `cudaDevAttr*` names, two PTX `%globaltimer` reads and one narrowing
(attempt 1, build errors); `ggml-backend.cpp`'s asynchronous input copy extended to ROCm buffers (a behaviour change
on HIP, measured only through patched against stock speed, within 2.2 % in the table above; the MoE of the
autotune run below has pp +4.0 %); the GPU path compiled only with `GGML_CUDA`, and the loader matching buffer names `CUDA<n>` (HIP
names them `ROCm<n>`), so attempt 2 decoded GQZ2 and idx8 on the CPU at load (its KLDs are right but do not test the GPU).
`gpu_kernels.py` redefined hiprtc's `ulong`. autotune read the GPU with nvidia-smi only (now amd-smi).

**Correctness.**
- `gpu_decode.py --backend cupy` (HIP): all five section-10 files at B = 256 restored byte for byte, with and without
  `--check-cpu` (attempt 2, transcribed; the bitnet file uploaded, its Hugging Face repo answered 401).
- `llama-gqz-unpack` gives `model-bf16.gguf` byte for byte. Against the BF16 `.gguf` on the GPU (8 chunks of 512): the
  `.gqz` decoded at load on the GPU and with `LLAMA_GQZ_LIVE=1`, and `model-idx8.gguf` per layer and fused, all mean KLD
  -0.000019, same top 100.000 %. BF16 on the GPU against a CPU reference: mean KLD 0.000564, same top 97.843 %.
- `LLAMA_IDX8_CHECK`, fused path: 788 checks, 0 wrong on Qwen3-0.6B (section 97 had 788 on the GTX 1050 Ti); 1,012 checks,
  0 wrong on Qwen3-8B. The check runs in the fused path only, so `LLAMA_GQZ_LIVE=1` alone prints none.
- Mutant, the ballot without the wave64 shift, built in place: 11,521,626 wrong weights in 394 x3 check lines; restored,
  0 wrong. The ballot bug was real on wave64. Scope: `BALLOT32` is used only in the x3 row kernels (`fused_mmvf_x3_r*`,
2-8 columns on HIP, or 1 column with `LLAMA_IDX8_X3_ROWS=2`); all 394 wrong lines were X3_COLS lines, and the batch-1
generation kernel `fused_mmvf_x3` has no ballot, so the speed numbers do not depend on the fix. The first mutant
attempt (a copied tree whose build still compiled the original sources) gave 0 wrong and was redone in place; the
first idx8_gguf.py run stopped on `ModuleNotFoundError: gguf` (`s3/out_am/idx8_gguf8.log`; fixed in `s3x.sh`).
- Generated tokens plain and coded (fused): equal. Qwen3-8B idx8 fused against BF16: mean KLD -0.000011, same top 100 %.

**Speed**, llama-bench `-p 512 -n 128 -fa 1 -ngl 99 -r 3`, 3 rounds; tokens/s, median of the rounds (spread within 1.5%,
except four cells at 1.74-1.98 %, (max - min) / min: BF16 stock pp, Qwen3-0.6B fused tg, Q4_K_M patched pp, Qwen3-8B stock
tg). Each pp value is llama-bench's `avg_ts`, which includes a cold first repetition (Qwen3-0.6B BF16 stock: 42,188 then
56,166 and 56,534). Against the mean of repetitions 2-3, pp is 8-10 % low for Qwen3-0.6B BF16 stock and patched, 20-21 %
for Q8_0 and Q4_K_M, 3 % for Qwen3-8B BF16, and about 0 % (-0.4 to 0.4 %) for every coded column, so the cold penalty
is not the same across columns: it favours the coded pp columns against stock and patched by up to about 9 % (0.6B)
and 3 % (8B). The tg columns are not affected this way. (Corrected 2026-11-26 at the recheck; the first fix said
"10-20 %, same protocol".) The "coded per layer" column is
`LLAMA_GQZ_LIVE=1` on Qwen3-0.6B but `LLAMA_GQZ_LIVE=2` without `FUSED` on Qwen3-8B (which also codes the output matrix),
so its two ratios below are not the same mode:

| file | stock pp / tg | patched pp / tg | coded per layer pp / tg | coded fused pp / tg |
|---|---|---|---|---|
| Qwen3-0.6B BF16 | 50,876 / 494.7 | 50,414 / 499.8 | 34,789 / 133.9 | 40,479 / 229.9 |
| Qwen3-0.6B `.gqz`, `LLAMA_GQZ_LIVE=1` | | | 14,612 / 36.0 | |
| Llama-3.2-1B Q8_0 | 35,352 / 708.5 | 35,494 / 723.9 | | |
| Llama-3.2-1B Q4_K_M | 32,817 / 739.7 | 33,315 / 756.1 | | |
| Qwen3-8B BF16 (converted from Qwen/Qwen3-8B b968826) | 16,091 / 136.2 | 16,110 / 137.0 | 7,698 / 23.8 | 9,303 / 64.0 |

- Generation time coded fused / BF16: 2.17x on Qwen3-0.6B, 2.14x on Qwen3-8B (patched build both). Per layer 3.7x and 5.8x.
  On the GTX 1050 Ti all coded was 1.145x (sections 40, 45): here BF16 is fast (7.3 ms per token for 16.4 GB, about 2.2 TB/s, estimated; about 2.07 TB/s without the
  token-embedding table, which is not read per token)
  and the fused kernel, tuned on NVIDIA, is the limit. idx8-kernels' own runtime on the same GPU: fused 1.50x BF16 (its
  Result 20). Not located further here.
- The Qwen3-8B idx8 file: 11,074,678,464 bytes, 67.58 % of the BF16 GGUF (16,388,043,776).

**autotune** (AMA; `s3/out_at/at_*/report.md`; 3 processes per value, best process's median):
- Qwen2.5-1.5B-Instruct Q4_K_M: defaults kept (no switch gained 2 %). Our build's defaults against stock: pp 29,895 against
  29,634, tg 476.98 against 466.61. KV q8_0-q4_0: KLD 0.0087, 0.85x the generation rate at depth 8,192.
- DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (MoE; bartowski, revision in `s3/out_at/run_at.log`): defaults kept; pp 4,400
  against stock 4,229, tg 114.1 against 113.7. Generation falls to 22 tokens/s at depth 4,096 (114 at 0). Flash attention
  off is much faster on this MoE on the MI300X: `-fa 0` / `-fa 1` generation 2.38x at depth 0 (298.73 against 125.58) and
  11.1x at depth 8,192 (169.60 against 15.30), prompts 2.98x and 30.1x; KLD off against on 0.0028. autotune suggests
  `-fa 0`, or, as an alternative that needs flash attention on, the q8_0-q4_0 cache (233 MiB against 540, KLD 0.0088,
  1.13x f16's rate at 8,192); the two exclude each other.
  Spreads of 17-35 % between processes on this file.
- Qwen3-0.6B BF16 with its idx8 file: plain file defaults kept; coded file `LLAMA_IDX8_T=128` kept (`best_coded.env`;
  confirmation 243.22 against 230.97 tokens/s, time 0.950; "defaults kept" before the 2026-11-26 review, wrong). In the switch step `LLAMA_IDX8_T=128` gave 242 against
  230 tokens/s (+5 %), 512 gave 191; `LLAMA_IDX8_VARIANT` 3/4/32 167-175 against 230 for 16; `LLAMA_IDX8_X3=0` 136
  (the x3 store is worth 1.78x here). GPU check with the tuned settings 788 checks, 0 wrong; tokens plain and coded equal.

~~Not done: retuning the fused idx8 kernel inside llama.cpp for 64 KiB of LDS (idx8-kernels found 1.22x on the decode by
moving the table to global memory); an AMD row in autotune's knobs (`LLAMA_IDX8_T` 128 is a lead).~~ Superseded
2026-11-26 by section 99: the x3 kernel holds no table in LDS; `LLAMA_IDX8_T=128` is 0.81x on Qwen3-8B; one tile per
block (1.07x) is the HIP default and an autotune switch.

## 99. The fused idx8 path on the MI300X: launch switches and where the time goes (2026-11-26)

Predictions AM7 (`PREDICTIONS.md`, commit 577f73ee, before the run). Script `results/amd/run_am7.sh`, run by
`results/amd/run_s4.sh` in tmux on droplet 623607727 (one MI300X VF, the section 98 software; patch as of 833cb23c; droplet 10:08:44-12:21:53 UTC, about $5.7 at $2.59/h list price for the whole droplet, shared with idx8-kernels and mixed-precision-quantization, estimated, noted 2026-12-12, review before publication),
10:28-10:49 UTC. Data `results/amd/mi300x_2026-11-26/s4/out_am7/` (`am7.log`, `b_*.jsonl`, `trace_*/`, `check_best*.err`).
Qwen3-8B converted again on the droplet: BF16 GGUF 16,388,043,776 bytes, idx8 file 11,074,678,464 (section 98's sizes).
llama-bench `-p 0 -n 128 -fa 1 -ngl 99 -r 3`, coded fused = `LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1`; two rounds. Measured.

| setting (coded fused unless said) | tg round 1 | tg round 2 |
|---|---|---|
| BF16 | 137.85 | 136.68 |
| defaults (T 256, 192 for some units; 4 blocks per CU = 1,216) | 64.28 | 64.27 |
| `LLAMA_IDX8_T` 64 / 128 / 512 | 39.62 / 52.19 / 65.68 | 39.69 / 52.19 / 65.63 |
| `LLAMA_IDX8_BLOCKS` 304 / 608 | 33.16 / 48.84 | 33.18 / 48.88 |
| `LLAMA_IDX8_BLOCKS` 2,432 / 4,864 / 0 (no cap) | 68.86 / 68.77 / **68.78** | 68.25 / 68.72 / **68.77** |
| `LLAMA_IDX8_X3_ROWS=2` (one row per 32 lanes) | 43.22 | 43.10 |

- **No cap on blocks per launch: 1.070x the default rate** (68.78 against 64.28), the same in both rounds; 2,432 and more
  give the same. The default caps the grid at 1,216 blocks; in `b_fused_shape_r1.err` (253 lines; `am7.log` shows only
  the first 8 of its 13 kinds) the cap binds on three kinds of matrix: 36 of 4,096 tiles (T 192), 72 of 3,072 tiles
  (T 256), and the output matrix, 37,984 tiles (about 31 tiles per block); the 144 matrices of 1,024 and 256 tiles are
  not capped. One block per tile is faster on the MI300X. Coded fused / BF16 generation time with
  it: 2.00x (137.26 / 68.78, mean of the two BF16 rounds), against 2.14x in section 98.
- `LLAMA_IDX8_T=128`, +5 % on Qwen3-0.6B in section 98's autotune, is 0.81x on Qwen3-8B: the lead does not carry over.
- Exactness with `LLAMA_IDX8_BLOCKS=0`: `LLAMA_IDX8_CHECK` 788 checks, 0 wrong (Qwen3-0.6B); 1,012 checks, 0 wrong (Qwen3-8B).

**Where the time goes** (rocprofv3 `--kernel-trace --stats`, one llama-bench run of 64 generated tokens each, 65 with its warm-up
as the call counts show (16,445 / 253), defaults):

| | kernel time | top kernels |
|---|---|---|
| BF16 | 484.2 ms | `mul_mat_vec_f` bf16 281.93 + 103.51 ms (79.6 %), flash attention 30.32, rms_norm 21.60 |
| coded fused | 1,045.7 ms | `fused_mmvf_x3` 909.21 ms in 16,445 calls (86.9 %), flash attention 29.76, rms_norm 23.28 |

The x3 product takes 2.36x the time of BF16's two product kernels (909.21 against 385.44 ms), but not like for like:
BF16's `mul_mat_vec_f` fuses the add and the gated SiLU after the product, which the coded run launches as separate
kernels (`k_bin_bcast` add 22.39 ms in 4,680 calls, `unary_gated_op_kernel` 12.15 ms; in BF16 the add runs 65 times,
0.31 ms). The other kernels take 98.8 ms (BF16) against 136.5 ms (coded). Of the 561.5 ms gap, the product kernels are
523.8 ms (93 %) and the unfused epilogue most of the rest. ~~The fused idx8 product kernel is the whole gap.~~
(corrected 2026-11-26, review)

Predictions: AM7a right (86.9 %, 2.36x), AM7b right (+7.0 %, none at BF16's rate), AM7c right (0 wrong on both), cost
right (21 min).

Not done at first (done by AM8 below): `LLAMA_IDX8_BLOCKS=0` as the default on AMD in the patch; making it one needed a
build and a re-measure. Why x3 takes 2.36x the BF16 product on this GPU is not located. The kernel holds no lookup table in
shared memory (about 1 KiB per block for partial sums: `shared 768`/`1024` in the shape lines), so the 64 KiB limit
does not bind and idx8-kernels' LDS tuning does not apply. (Written "uses no shared memory" before the 2026-11-26
review; wrong.)

**AM8, the setting as the HIP default** (predictions AM8, commit c166502a; patch 462df6fe; `results/amd/run_am8.sh`,
12:08-12:21 UTC on the same droplet; **transcribed** in `results/amd/mi300x_2026-11-26/s4/am8_TRANSCRIBED.md`, the
data files were lost with the droplet). Qwen3-8B coded fused, tokens/s, rounds 1 / 2: new default 68.10 / 68.75,
`LLAMA_IDX8_BLOCKS=1216` (the old default by hand) 64.28 / 64.29, `LLAMA_IDX8_BLOCKS=0` 68.79 / 68.73; BF16 137.94 /
136.83. `IDX8_SHAPE`: 253 lines, none with grid different from tiles. `LLAMA_IDX8_CHECK`: 788 checks, 0 wrong
(Qwen3-0.6B); 1,012, 0 wrong (Qwen3-8B). The patch's HIP builds now launch one tile per block by default; CUDA builds
are unchanged. The default applies to every `GGML_USE_HIP` target (RDNA, MI200 included) but was measured on one
MI300X VF only. Predictions (new default / `BLOCKS=0`, unrounded values): AM8a right in both rounds, round 1 0.99005 and
round 2 1.0003 (1.059 and 1.069 of 1216); AM8b right; AM8c right. (Before the 2026-11-26 review this check read round 1
as missed, from the rounded 68.10 / 68.79 and round 2 as 0.9997, the ratio inverted.)

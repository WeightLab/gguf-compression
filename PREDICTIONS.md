# Predictions: lossless compression of Q8_0 (Llama-3.2-1B-Instruct, bartowski Q8_0)

> *Note 2026-12-12:* prediction IDs repeat across sets (D, F, G, I, L, M, Q, S, V, AT name different sets in different
> sections). A set is identified by its heading here and by the section of `RESULTS.md` that cites it; sections 9-31
> also cite each set's commit.

Written 2026-09-30, after reading the file's layout (`results/gguf_layout.txt`) and
before measuring any value distribution; committed before the measurement.

What the file is (read, not predicted): 113 Q8_0 tensors, 1,235,746,816 weights,
1,312,980,992 bytes: blocks of 32 int8 values q and one FP16 scale d, 8.5 bits per weight
(8 for q, 0.5 for d). llama.cpp makes a block with d = max|x| / 127 and q = round(x / d),
so every block holds a q of +-127 (hypothesis from the code's description; the data will
show it).

Reasoning: if a block's 32 weights are roughly normal, max|x| is about 2.4 sigma, so q has
a spread of about 127 / 2.4 = 53; a discrete normal with that spread has an entropy of
log2(53 * sqrt(2 pi e)) = 7.8 bits. Heavier tails than normal (LLM weights have them) put
the maximum further out and q closer to zero: about 7.4 bits at max = 3 sigma.

1. Entropy of q (per tensor, weighted by size): 7.3 to 7.8 bits per weight, against the 8
   stored. The embedding (token_embd, 262 M weights) within the same range.
2. Every Q8_0 block has a q of exactly +127 or -127.
3. The scales: an FP16 per 32 weights, 0.5 bits per weight. Within a tensor they span a
   small range; their entropy 8 to 11 bits per scale (0.25-0.34 bits per weight).
4. A Huffman code per tensor comes within 0.05 bits per symbol of the entropy for q.
5. An idx8-style index (64-symbol blocks: an 8-bit length each, a 32-bit offset per 32
   blocks) adds about 0.14 bits per weight, and every 64-symbol block fits its 8-bit
   range (block lengths vary by far less than 255 bits): no escapes, or very few.
6. So the Q8_0 data would go from 8.5 bits per weight to about 7.7-8.2 with the index
   (entropy-coded q, entropy-coded scales, index): 4-9% smaller, most of it from q.
   Worth less than DF11 on BF16 (about 30%), because Q8_0 has already removed the
   redundancy of the exponent that DF11 codes.

## Outcome (added 2026-09-30, after the run; the predictions above are unchanged)

Data: `RESULTS.md` section 1, `results/q8_measure.json`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 1 | q entropy 7.3-7.8 bits | 7.661 weighted; 7.526-7.684 per tensor; token_embd 7.639 | right |
| 2 | every block has q = +-127 | 38,617,088 of 38,617,088 | right |
| 3 | scale entropy 8-11 bits per scale (0.25-0.34 bits/weight) | 7.55 weighted (0.236 bits/weight); 7.13-8.61 per tensor | miss: scales carry less information than predicted (most tensors below 8) |
| 4 | Huffman within 0.05 bits of entropy | 0.024 weighted, at most 0.028 | right |
| 5 | index about 0.14 bits/weight, no or few escapes | 0.1406, 0 escapes | right |
| 6 | 7.7-8.2 bits/weight, 4-9% smaller | 8.064, 5.13% smaller (Q8_0 data) | right, near the small end |

Not predicted: zstd -3 on the whole file already gives 95.55% (idx8-style: 94.90%).

> Note 2026-10-28: the idx8-style figure leaves the 7.83 MB header raw while zstd compresses it.
> With the header compressed by zstd in both (zstd 1.5.7), Q8_0 is 94.29% at B = 64 against zstd
> -3's 95.63% (`RESULTS.md` section 8). Predictions 1-6 are unaffected (they are about the tensors).

---

# Predictions: Q4_K_M and Q6_K (same model, same repo revision)

Written 2026-09-30, after reading the two files' layouts (`results/gguf_layout_Q4_K_M.txt`,
`results/gguf_layout_Q6_K.txt`) and before measuring any value; committed before the
measurement. The Q8_0 outcome above is known and informs these.

What the files are (read, not predicted):
- Q6_K file: 113 Q6_K tensors, 1,235,746,816 weights, 6.5625 bits per weight. A block of
  256 weights: 256 q of 6 bits (stored as 4 + 2 bits), 16 int8 sub-block scales (one per
  16 weights), one FP16 d. A weight is d * scale * (q - 32).
- Q4_K_M file: 96 Q4_K tensors (830 M weights, 4.5 bits per weight) and 17 Q6_K
  (token_embd, 8 attn_v, 8 ffn_down; 405 M weights). A Q4_K block of 256 weights: 256 q
  of 4 bits, 8 sub-blocks of 32 each with a 6-bit scale and a 6-bit min, FP16 d and dmin.
  A weight is d * scale * q - dmin * min.

Coding measured, as for Q8_0: per tensor, a Huffman code for q (64 or 16 symbols), one
per metadata field (scales, mins, d, dmin), and an idx8-style index over q (8-bit length
per block of B symbols, a 32-bit offset per 32 blocks), with B = 64 as in idx8 and B = 256
(one K-block) as a variant.

Reasoning: q now spans 64 or 16 levels over a block of 16 or 32 weights, set by the
block's range, so q is far more uniform than Q8_0's (whose +-127 levels were set by a
single extreme). A normal block of 32 spans about +-2.1 sigma: 15 steps over 4.2 sigma
gives a spread of 3.6 levels and an entropy of about 3.9 bits; for Q6_K (16 weights,
+-2 sigma, 64 levels) about 6.0 bits before clipping. So little to gain on q, and the
idx8 index at B = 64 (0.14 bits per weight) costs about what q saves.

7. Q6_K q entropy 5.6-5.95 bits (of 6); Huffman within 0.05 of it.
8. Q4_K q entropy 3.7-3.95 bits (of 4); Huffman within 0.06 of it (16 symbols round worse).
9. Q6_K int8 scales: entropy 5-6.5 bits (of 8), 0.09-0.19 bits per weight saved.
10. Q4_K 6-bit scales and mins: entropy 4-5.5 bits each (of 6), 0.03-0.12 bits per
    weight saved together. FP16 d and dmin: under 0.02 bits per weight saved.
11. Index at B = 64: about 0.14 bits per weight, no escapes. At B = 256: about 0.035 bits
    per weight, no escapes or very few.
12. With B = 64 the net gain is about zero or negative for Q4_K (-2% to +2%) and small for
    Q6_K (0-3%). With B = 256: Q6_K file 2-6% smaller, Q4_K_M file 1-5% smaller.
13. zstd -3 on each file: 0.5-4% smaller, within 1.5 points of the idx8-style result.

## Outcome, Q4_K_M and Q6_K (added 2026-09-30, after the run; predictions 7-13 unchanged)

Data: `RESULTS.md` section 2, `results/kq_measure_{Q6_K,Q4_K_M}.json`,
`results/zstd_baseline_k.txt`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 7 | Q6_K q entropy 5.6-5.95, Huffman within 0.05 | 5.784 (5.704-5.798 per tensor); Huffman 0.035 above | right |
| 8 | Q4_K q entropy 3.7-3.95, Huffman within 0.06 | 3.864 (3.844-3.883); 0.038 above | right |
| 9 | Q6_K scales 5-6.5 bits of 8, saving 0.09-0.19 bits/weight | 7.17-7.64 bits per scale; saving 0.046 | miss: the int8 scales use nearly their full range |
| 10 | Q4_K scales and mins 4-5.5 bits each, saving 0.03-0.12 together; d and dmin under 0.02 | scales 4.86-5.42, mins 5.16-5.59 (some above 5.5); saving 0.056; d and dmin save 0.035 | half: scales/mins saving right, mins partly above the range, d/dmin saving above the bound |
| 11 | index B = 64 about 0.14, no escapes; B = 256 about 0.035, none or very few | 0.1406, 0 escapes; 0.0352, 4 escapes (Q6_K token_embd) | right |
| 12 | B = 64: Q4_K -2 to +2%, Q6_K 0-3%; B = 256: Q6_K file 2-6%, Q4_K_M file 1-5% smaller | B = 64: Q4_K 1.10%, Q6_K 1.73%; B = 256: Q6_K file 3.31%, Q4_K_M file 3.43% | right |
| 13 | zstd -3 0.5-4% smaller, within 1.5 points of the idx8-style result | 0.60% (Q6_K), 2.08% (Q4_K_M); against B = 256: 2.7 points (Q6_K), 1.35 (Q4_K_M) | half: range right; Q6_K gap larger than predicted |

Tally for 7-13: 4 right (7, 8, 11, 12), 2 half (10, 13), 1 miss (9).

> Note 2026-10-28 on 13: the verdict compares a header-raw idx8 figure with whole-file zstd. With the
> header treated alike (`RESULTS.md` section 8, zstd 1.5.7): zstd -3 leaves 99.40% (Q6_K) and 97.99%
> (Q4_K_M), the B = 256 idx8 form 96.13% and 95.86%, gaps 3.27 and 2.13 points; the verdict stays
> "half" (the Q6_K gap, and now the Q4_K_M gap too, exceed 1.5 points).

---

# Predictions: IQ4_XS (same model, same repo revision)

Written 2026-09-30, after reading the layout (`results/gguf_layout_IQ4_XS.txt`) and
before measuring any value; committed before the measurement. The Q8_0, Q6_K and Q4_K
outcomes above are known and inform these.

What the file is (read, not predicted): 743,141,504 bytes; 96 IQ4_XS tensors (956 M
weights, 508,035,072 bytes, 4.25 bits per weight), token_embd in Q6_K (262.7 M weights,
215,470,080 bytes), the 16 attn_v in Q5_K (16.8 M weights, 11,534,336 bytes); quantized
with an importance matrix. An IQ4_XS block of 256 weights: 256 4-bit indices into a fixed
table of 16 non-uniform int8 levels (denser near zero), a 6-bit scale per 32 weights,
one FP16 d. A weight is d * (scale - 32) * level[index].

Reasoning: the levels are spaced so that each is used about equally often for
bell-shaped weights, which is the point of a non-uniform table; so the indices should be
closer to uniform than Q4_K's (3.864 bits of 4). The importance matrix moves some values,
not the shape.

14. IQ4_XS index entropy 3.88-3.97 bits (of 4), above Q4_K's 3.864; Huffman within 0.05.
15. IQ4_XS 6-bit scales 4.5-5.5 bits of entropy each; metadata 0.25 bits per weight
    stored, 0.20-0.24 coded.
16. token_embd (Q6_K) q entropy 5.70-5.85 bits, as in the Q6_K file (5.772). Q5_K q
    entropy 4.80-4.95 bits (of 5).
17. IQ4_XS data with the index every 256 symbols: 4.25 -> 4.17-4.23 bits per weight
    (0.5-2% smaller); every 64: no gain or a loss (-2% to +1%).
18. Whole file, index every 256: 1-3% smaller; every 64: 0-1.5%. zstd -3: 0.5-2% smaller.

## Outcome, IQ4_XS (added 2026-09-30, after the run; predictions 14-18 unchanged)

Data: `RESULTS.md` section 3, `results/kq_measure_IQ4_XS.json`,
`results/zstd_baseline_iq4xs.txt`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 14 | index entropy 3.88-3.97, above Q4_K's 3.864; Huffman within 0.05 | 3.904 weighted (3.846-3.912 per tensor); Huffman 0.050 above weighted, at most 0.052 | right (two tensors a little outside both ranges) |
| 15 | 6-bit scales 4.5-5.5 bits; metadata coded 0.20-0.24 | 4.96-5.55; 0.194 | half: scales slightly above, metadata slightly below the ranges |
| 16 | token_embd q 5.70-5.85; Q5_K q 4.80-4.95 | 5.772; 4.850 | right |
| 17 | index every 256: 4.17-4.23 bits (0.5-2% smaller); every 64: -2% to +1% | 4.183 (1.58% smaller); every 64: 0.90% larger | right |
| 18 | whole file, every 256: 1-3%; every 64: 0-1.5%; zstd -3 0.5-2% | 2.15%; every 64: 0.04% larger; zstd -3 1.44% | half: the every-64 file is slightly larger, outside the range |

Tally for 14-18: 3 right (14, 16, 17), 2 half (15, 18).

---

# Predictions: larger index blocks (512, 1024, 2048 symbols), all four files

Written 2026-09-30, before measuring; committed before the run. Known: at 64 and 256
symbols per block (sections 1-3 of `RESULTS.md`), block lengths within a tensor span up to
119 and 269 bits.

Index variants measured for each block size B: (a) idx8's 8-bit length field, escapes at
64 bits each; (b) the smallest fixed width that fits every block of the tensor (w bits per
block). Both with a 32-bit offset per 32 blocks. Q8_0 goes through the same script
(its d as a field, like the others).

Reasoning: without escapes the index costs about 9/B bits per weight (8 bits + 32/32 per
block); the spread of block lengths grows about as the square root of B (269 bits at 256
suggests about 380 at 512, 540 at 1024, 760 at 2048), so the 8-bit field overflows more
and more, and a 9-10 bit field is needed.

19. Index with the smallest fixed width: 0.018-0.022 bits per weight at B = 512,
    0.010-0.012 at 1024, 0.005-0.007 at 2048.
20. With the 8-bit field: escapes in a minority of tensors at 512, in most at 1024 and
    2048, so that it costs more than the variable width from 1024 up.
21. From B = 256 to B = 2048 (best variant), each file gets 0.4-0.8 points of its
    original size smaller: the index falls from 0.035 to about 0.006 bits per weight.
22. Q8_0 through the new script at B = 64 is within 0.01 bits per weight of section 1's
    8.064 (the table accounting differs slightly).

## Outcome, index block sizes (added 2026-09-30, after the run; predictions 19-22 unchanged)

Data: `RESULTS.md` section 4, `results/blocks/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 19 | fixed width: 0.018-0.022 (512), 0.010-0.012 (1024), 0.005-0.007 (2048) | 0.0182-0.0194; 0.0097-0.0106; 0.0052-0.0057 | right (two files 0.0003 below at 1024) |
| 20 | 8-bit escapes in a minority of tensors at 512, most at 1024 and 2048; costlier than the fixed width from 1024 | at 512: 89, 53, 18, 22 of 113; at 1024: 61-113; at 2048: 95-113; costlier from 512 | half: Q8_0 (and nearly Q6_K) already escape in most tensors at 512 |
| 21 | 256 to 2048: each file 0.4-0.8 points smaller | Q8_0 0.34, Q6_K 0.44, Q4_K_M 0.56, IQ4_XS 0.60 | right for 3 of 4; Q8_0 below |
| 22 | Q8_0 at B = 64 within 0.01 of 8.064 | 8.0634 (idx8 index) | right |

Tally for 19-22: 2 right, 2 partly right (20, 21).

---

# Predictions: weight structure and neuron reordering, Qwen3-0.6B BF16 (IDEAS.md step 1)

Written 2026-09-30, before reading any weight value; committed before the run. Model:
Qwen/Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca (`model.safetensors` SHA-256
f47f7117...874b, equal to the Hugging Face LFS record), BF16, one of idx8's models: 28
layers, hidden 1024, FFN 3072, 16 query and 8 key/value heads of 128, tied embedding
(151936 x 1024). 197 matrices: 7 per layer and the embedding.

Measured per matrix: correlation between horizontally and vertically adjacent weights;
the share of energy in the low-frequency quarter of the 2D Fourier transform (|f| < 1/4
of the band on both axes; white noise gives 25%); the share of energy in the largest
10% and 25% of singular values; the BF16 exponent's entropy H(e) and its entropy given
the left or the upper neighbour's exponent. Then, per layer, the 3072 FFN neurons are
reordered (a greedy chain, each neuron followed by the most similar remaining one by
cosine similarity of its gate row, up row and down column together; the same order on
all three, which leaves the model's function unchanged) and the same is measured along
the reordered axis. Validity: the reordered model must generate the same tokens.

23. As stored, adjacent weights are nearly uncorrelated: |r| <= 0.05 on both axes in at
    least 95% of the 197 matrices.
24. Low-frequency energy 23-27% in at least 95% of the matrices (as for noise; a natural
    image puts most of its energy there, not measured here).
25. Largest 25% of singular values: 45-65% of the energy in a typical matrix; largest
    10%: 20-40%. Weights are far from low rank.
26. After reordering: correlation along the reordered axis 0.02-0.15, low-frequency
    energy at most 30%. So splats have almost nothing to fit, and step 2 (fitting) is
    not warranted on this evidence.
27. Lossless BF16: a coder that counts symbols regardless of position (DF11's and idx8's
    per-tensor Huffman) gains exactly nothing from any reordering, since the set of
    values is the same (a fact, stated here, not a prediction). A coder using the
    neighbour's exponent as context could gain H(e) - H(e | neighbour): under 0.01 bits
    per weight as stored, under 0.03 after reordering (under 0.2% of 16 bits).
28. The reordered model generates the same 20 greedy tokens as the original, logits
    within 0.1 (BF16 on CPU; only the order of a sum changes); a deliberately broken
    order (gate reordered, up not) changes them.

## Outcome, structure and reordering (added 2026-09-30, after the run; 23-28 unchanged)

Data: `RESULTS.md` section 5, `results/structure/`. Note: the file has 198 matrices, not
197: `lm_head.weight` is stored as a byte-identical copy of the tied embedding.

| # | prediction | measured | verdict |
|---|---|---|---|
| 23 | adjacent weights \|r\| <= 0.05 on both axes in >= 95% of matrices | 196 of 198 (99%); the embedding and its copy: vertical 0.121 | right |
| 24 | low-frequency energy 23-27% in >= 95% | 196 of 198; median 24.94%; embedding 28.2% | right |
| 25 | largest 25% of singular values 45-65% typical, largest 10% 20-40% | medians 60.5% and 32.5%; q_proj and k_proj above (0.72, 0.79); Gaussian noise of the same shapes gives 45.6-62.3% (measured after the run) | right for the typical matrix; the range turned out to be close to what noise gives, so it was a weak prediction |
| 26 | after reordering: correlation 0.02-0.15, low-frequency <= 30%; splats have almost nothing to fit | gate median 0.152 (max 0.180), up 0.060, down 0.104; low-frequency up to 30.1% (gate) | half: gate slightly above both bounds; the conclusion holds |
| 27 | exponent context gain < 0.01 bits as stored, < 0.03 after reordering | as stored median 0.0046 but q_proj 0.026 (max 0.061); after reordering max 0.013 | half: the as-stored bound fails for q_proj and k_proj |
| 28 | same 20 tokens, logits within 0.1; broken order changes them | same tokens; largest logit difference 0.29; broken order changes them | half: the logit bound was too tight |

Tally for 23-28: 3 right, 3 half.

---

# Predictions: a ternary model (bitnet_b1_58-large, TQ2_0)

Written 2026-10-01, after reading the layout (`results/gguf_layout_bitnet_TQ2_0.txt`) and
before measuring any value; committed before the measurement.

What the file is (read, not predicted): gianni-cor/bitnet_b1_58-large-TQ2_0, a TQ2_0
conversion of 1bitLLM/bitnet_b1_58-large (a BitNet b1.58 reproduction, 24 layers, hidden
1536, FFN 4096), 217,082,208 bytes. 168 TQ2_0 tensors (679,477,248 weights,
175,177,728 bytes), token_embd in Q6_K (49.2 M weights, 40,322,520 bytes), 97 F32. A
TQ2_0 block of 256 weights: 256 2-bit codes (0, 1, 2 for -1, 0, +1) and one FP16 scale
d; 2.0625 bits per weight. llama.cpp's denser ternary type TQ1_0 stores 1.6875.

Coding measured: the trits' entropy and a Huffman code on single trits; a Huffman code on
groups of 5 trits (243 symbols, the grouping TQ1_0 uses for packing); d as a field; the
index over the 5-trit groups at 64 to 2048 groups per block (as in section 4).

Reasoning: BitNet b1.58 rounds each weight to -1, 0, +1 after dividing by the tensor's
mean absolute value; for bell-shaped weights about a third become 0, so the three values
are close to equally likely and the entropy close to log2(3) = 1.585 bits. One scale per
tensor, so d repeats within a tensor.

29. Code 3 never occurs.
30. Share of zeros 0.30-0.40; -1 and +1 equally frequent within 0.02; trit entropy
    1.50-1.585 bits per weight.
31. Huffman on single trits: 1.60-1.70 bits per weight (lengths 1, 2, 2); on 5-trit
    groups: within 0.02 of the entropy.
32. d takes one value per tensor (or very few); coded, it costs under 0.001 bits per weight.
33. Index over 5-trit groups: about 0.028 bits per weight at 64 groups per block, under
    0.003 at 2048.
34. TQ2_0 tensors coded (best index): 1.55-1.62 bits per weight, 21-25% smaller than
    TQ2_0 and 4-8% smaller than TQ1_0. Whole file (token_embd coded as in section 4,
    header and F32 unchanged): 79-83% of the original.
35. zstd -3 on the file: 83-88% (bytes of 4 trits have about 6.3 bits of entropy).

## Outcome, ternary model (added 2026-10-01, after the run; predictions 29-35 unchanged)

Data: `RESULTS.md` section 6, `results/ternary/`.

| # | prediction | measured | verdict |
|---|---|---|---|
| 29 | code 3 never occurs | never (the script stops on it) | right |
| 30 | zeros 0.30-0.40; -1 and +1 within 0.02; entropy 1.50-1.585 | 0.366 overall (0.33-0.51 per tensor); within 0.005; 1.578 (1.484-1.585 per tensor) | right overall; attn_q/attn_k outside per tensor |
| 31 | single-trit Huffman 1.60-1.70; 5-trit groups within 0.02 of entropy | 1.634; 0.0016 above the trit entropy | right |
| 32 | d one value per tensor; coded under 0.001 bits per weight | one value (two in some tensors); first run 0.0039 (Huffman's 1-bit floor), 0.0004 after storing constant fields once | half: the fact right, the first coded cost a coder artefact |
| 33 | index about 0.028 at 64 groups, under 0.003 at 2048 | 0.0192 (fixed) / 0.0355 (idx8, escapes); 0.0009 / 0.0022 | half: idx8's field escapes on attn_q/attn_k |
| 34 | 1.55-1.62 bits per weight; 21-25% under TQ2_0, 4-8% under TQ1_0; file 79-83% | 1.581-1.599; 22.5-23.4%; 5.3-6.3%; 80.40-81.45% | right |
| 35 | zstd -3 83-88% | 83.30% | right |

Tally for 29-35: 5 right, 2 half.

---

# Predictions: similarity between consecutive layers, Qwen3-0.6B BF16

Written 2026-10-01, before measuring; committed before the run. Same model file as
section 5 of `RESULTS.md`.

Measured for each of the 7 matrices of a layer and each pair of consecutive layers (27
pairs, 189 in all): the cosine similarity of the two matrices position by position, and
the relative error left after subtracting the best multiple of the previous layer
(sqrt(1 - cos^2)); the exponent's entropy given the exponent at the same position in the
previous layer; and the correlation of the norm profiles along the hidden dimension (the
one dimension whose order is shared by all layers: the columns of q, k, v, gate, up and
the rows of o, down).

Reasoning: within a layer, rows and columns other than the hidden dimension are ordered
arbitrarily (section 5), so position-wise there is nothing in common between layers; the
hidden dimension is shared through the residual stream, so per-channel magnitudes may
repeat from layer to layer.

36. Position-wise |cos| < 0.02 for at least 95% of the 189 pairs; the residual after the
    best multiple of the previous layer is above 99.9% of the matrix: coding a layer as a
    difference from the previous one cannot help.
37. H(e) - H(e | same position in the previous layer) < 0.01 bits for at least 95% of the
    pairs.
38. Correlation of the hidden-dimension norm profiles between consecutive layers: median
    0.3-0.9: a per-channel structure, not a position-wise one.

> Moved 2026-10-01, before any measurement, at the author's request: this experiment and
> the low-rank and fine-tune ones that follow belong to the magic number hunt, in
> mantissa_compression `side_quests/the_magic_number_hunt/` (private). The text above is
> unchanged and dated by gguf-compression commit db3d90b; results are recorded there.

---

# Predictions: a real Q8_0 container, written and decoded (2026-10-28)

Written 2026-10-28, before any code of the container exists, committed on its own (NORMS 3.1).
Not to be edited after the run; the check goes below, dated, one line per prediction.

Question: the whole-file sizes so far are code lengths added up (`RESULTS.md` section 8,
"estimated"). Does a file actually written, with every field coded and indexed, have that size,
and does it decode back to the original GGUF byte for byte?

What will be built (`gguf_pack.py`, CPU, numpy): for `Llama-3.2-1B-Instruct-Q8_0.gguf`, the header
(bytes up to the data offset) compressed with zstd level 3; for each Q8_0 tensor, q coded with a
per-tensor canonical Huffman code and indexed every B symbols (the smaller of idx8's 8-bit field
and the fixed-width field, as in section 4), and d coded with a Huffman code of its 16-bit value
(or raw when smaller) indexed every 64 values (2048 weights) the same way; everything else (F32
tensors, padding) stored raw. Code lengths capped at 24 bits (the model used 32; Q8_0's q codes
reach 11). The decoder reads only the file it is given and finds every block from the written index.
Runs: B = 64 and B = 256.

- C1. Decoding gives back the original file byte for byte (SHA-256 equal), at B = 64 and 256.
- C2. File size at B = 64: 94.33-94.39% of the original (section 8 estimate 94.29%, plus the d index,
  0.6-1.1 MB, plus per-tensor headers and byte padding, under 0.1 MB).
- C3. File size at B = 256: 93.28-93.34% (estimate 93.24% plus the same).
- C4. The d index costs 0.004-0.007 bits per weight.
- C5. The coded q and d streams (without index and tables) equal the size model's Huffman bits to
  within 8 bits per stream (byte padding), i.e. the cap at 24 bits changes nothing.
- C6. A flipped bit in a q stream, a wrong index field and a wrong superblock offset each make the
  decoded file differ from the original (tests and a mutant run).
- C7. Encode and decode each take under 30 minutes on this machine (i5-3470T, 4 threads), peak RSS
  under 3 GB.

> Check 2026-10-28, after the runs (`RESULTS.md` section 9, `results/container/`):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | C1 | decodes byte for byte at B = 64 and 256 | SHA-256 equal and `cmp` identical, both | right |
> | C2 | B = 64: 94.33-94.39% | 94.3403% | right |
> | C3 | B = 256: 93.28-93.34% | 93.2893% | right |
> | C4 | d index 0.004-0.007 bits/weight | 0.004579 | right |
> | C5 | streams within 8 bits per stream of the model | 0 bits difference in every tensor | right |
> | C6 | flipped stream bit, wrong field, wrong superblock offset change the output | tests fail on each; 7 of 7 mutants caught | right |
> | C7 | encode and decode under 30 min, peak RSS under 3 GB | pack 252 / 633 s, unpack 108 / 98 s; RSS 5.39-5.78 GB (pack), 3.37-3.42 GB (unpack) | half: time right, memory missed (the whole largest tensor and its per-symbol arrays are held at once) |
>
> Tally: 6 right, 1 half. Not predicted: the first B = 256 run failed before writing anything because B
> was stored in one byte (`results/container/run_B256_failed_u8_block_field.log`); the field is u16
> since, and a whole-file test at B = 256 and 1000 now covers it.

---

# Predictions: the container for every format (2026-10-29)

Written 2026-10-29, before the code, committed on its own (NORMS 3.1). Check goes below, dated.

What will be built: `gguf_pack.py` made generic (format GQZ2) over `kquants.py`'s fields, for the four
other files (Q6_K; Q4_K_M = Q4_K + Q6_K; IQ4_XS = IQ4_XS + Q5_K + Q6_K; bitnet TQ2_0 + Q6_K token_embd)
and Q8_0 again. Per tensor: q coded as in section 4 (TQ2_0 in 5-trit groups, B counted in groups) with
its index every B symbols; each metadata field coded with a Huffman code and its own index every 64 values
when that is smaller than storing it raw at its stored width, stored once when constant, else raw (raw
fields need no index: fixed width). Header zstd -3, F32 and padding raw. Runs at B = 64 and 256.
Estimates from: section 8 (header compressed, metadata unindexed) plus a metadata index of 0.11-0.17 bits
per coded metadata value (Q8_0's d index measured 0.147, section 9), times the coded values per weight of
each file (from the JSON files: Q6_K 0.066, Q4_K_M 0.069, IQ4_XS 0.042, TQ2_0 0.0048).

- D1. Every file decodes back to the original byte for byte (SHA-256), at B = 64 and 256.
- D2. Written size, % of the original (B = 64 / B = 256):
  Q6_K 97.60-97.67 / 96.24-96.31; Q4_K_M 97.71-97.80 / 96.00-96.09; IQ4_XS 98.93-98.99 / 97.17-97.23;
  TQ2_0 81.24-81.27 / 80.47-80.50. Q8_0 within 0.001 points of section 9.
- D3. The q streams and every coded metadata stream have the size model's Huffman bits exactly (0 bits
  difference, tables excluded).
- D4. Metadata index: 0.11-0.17 bits per indexed value in each file.
- D5. IQ4_XS at B = 64 stays larger than zstd -3 of the whole file (98.71%); every other file and B
  stays smaller than zstd -3 and -19.
- D6. With the per-symbol arrays kept in 8 or 16 bits and processed in chunks, peak RSS under 3 GB for
  pack and unpack of every file (C7 missed this at 5.4-5.8 GB).
- D7. Each pack and unpack under 30 minutes on this machine.

> Check 2026-10-29, after the runs (`RESULTS.md` section 10, `results/container/table.txt`):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | D1 | every file decodes byte for byte, B = 64 and 256 | 10 of 10 SHA-256 equal, `cmp` identical | right |
> | D2 | Q6_K 97.60-97.67 / 96.24-96.31; Q4_K_M 97.71-97.80 / 96.00-96.09; IQ4_XS 98.93-98.99 / 97.17-97.23; TQ2_0 81.24-81.27 / 80.47-80.50; Q8_0 within 0.001 of section 9 | 97.6306 / 96.2749; 97.7479 / 96.0408; 98.9555 / 97.1925; 81.2530 / 80.4825; Q8_0 +226 bytes (0.00002 points) | right, all ten |
> | D3 | q and coded metadata streams equal the model's Huffman bits | 0 bits difference in every tensor and field | right |
> | D4 | metadata index 0.11-0.17 bits per indexed value | 0.133-0.140 | right |
> | D5 | IQ4_XS at B = 64 larger than zstd -3; every other file and B smaller than zstd -3 and -19 | IQ4_XS B = 64 larger than both; Q4_K_M B = 64 smaller than zstd -3 (0.24 points) but larger than zstd -19 by 0.08 points (97.7479% against 97.6728%) | half: one case missed |
> | D6 | peak RSS under 3 GB, pack and unpack | at most 2.68 GB (pack), 1.14 GB (unpack) | right |
> | D7 | each pack and unpack under 30 minutes | at most 255 s and 106 s | right |
>
> Tally: 6 right, 1 half. Not predicted: the first TQ2_0 run (before the fix) put the short last block of
> each stream in the index fields and came out at 81.5061%, outside D2; the predictions are checked on the
> fixed code, and the first run is kept (`results/container/README.md`). The disk filled once (restored
> copies), so two runs were repeated.

---

# Predictions: a format-aware zstd baseline (2026-10-29)

Written 2026-10-29, before the code, committed on its own (NORMS 3.1). Check goes below, dated.

Question (review 2026-10-28, U2): how much of the containers' lead over whole-file zstd (section 10)
comes from separating the fields rather than from the per-tensor Huffman code and index?

What will be measured (`zstd_fields.py`, zstd 1.5.7 command line, `-T0`, levels 3 and 19): each file's
quantized tensors split into kquants.py's fields, one byte per value for q and the 6- and 8-bit fields,
two for FP16 (TQ2_0's q as 5-trit groups, one byte each, as the container codes them); then
- Z1: one zstd stream per (type, field), all tensors of that type concatenated in file order;
- Z2: one zstd stream per (tensor, field);
plus the header with zstd at the same level and the F32 tensors raw. Neither has random access inside a
stream; sizes are the compressed bytes plus 8 bytes per stream for its length.

- Z-P1. Z1 at -19 is smaller than whole-file zstd -19 by at least 1 point on every file.
- Z-P2. Z1 at -19 is within -0.6 to +0.3 points of the B = 256 container (section 10) on the four Llama
  files (zstd's literal Huffman adapts per block and has no index; it pays block headers and tables),
  and within +-0.3 points on TQ2_0.
- Z-P3. Z2 is within 0.1 points of Z1 at the same level.
- Z-P4. Z1 at -3 is 0-0.5 points larger than Z1 at -19.
- Z-P5. Each file's run (both variants, both levels) takes under 30 minutes.

---

# Predictions: a GPU decoder for the GQZ2 container (2026-10-29)

Written 2026-10-29, before the code, committed on its own (NORMS 3.1). Speed predictions for each GPU
will be written before its own session, in their own commit; these are about correctness only.

What will be built (`gpu_kernels.py`, `gpu_decode.py`): one kernel source in C with a few macros,
compiled as OpenCL C (pyopencl: Intel, AMD, NVIDIA, and pocl on a CPU) and as CUDA/HIP (cupy). Kernels:
index fields to block starts (one work-item per block, sum within its superblock), Huffman decode of each
block from its start (one work-item per block; a window table for codes up to 12 bits, canonical decode
above), fixed-width unpack for raw fields, and the repack of every type's fields into the GGUF block
bytes. The host parses the container's small headers and tables only; streams, index fields and offsets
go to the device as written.

- G-P1. On pocl (this machine's CPU), the decoder restores all ten section-10 containers to the original
  files byte for byte (SHA-256).
- G-P2. The same source compiles with NVRTC for sm_61 and sm_80 without errors.
- G-P3. Every kernel mutant of a set of at least 8 (index, decode, fixed unpack, each repack) makes the
  tests fail.
- G-P4. The GPU path and `gguf_pack.py unpack` produce the same bytes for every tensor (a second check,
  beside the SHA-256 against the original).
- G-P5. On pocl, decoding a whole file takes under 10 minutes.

> Added 2026-10-29, after seeing Z1 at -3 on IQ4_XS (100.13% of the file, larger than whole-file zstd -3,
> 98.71%: one byte per 4-bit value doubles zstd's input and its literal code does not win it back) and
> before running it: a third variant, so the effect of separating the fields is measured apart from the
> effect of widening them.
> - Z3: one zstd stream per (type, byte range of the GGUF block), every block's range concatenated in file
>   order, the values left in GGUF's own packing (Q8_0: d | qs; Q6_K: ql+qh | scales | d; Q4_K: d+dmin |
>   scales | qs; Q5_K: d+dmin | scales | qh+qs; IQ4_XS: d | scales_h+scales_l | qs; TQ2_0: qs | d), with
>   `zstd_ranges.py`, levels 3 and 19.
> - Z3-P1. Z3 at -19 is smaller than whole-file zstd -19 on every file.
> - Z3-P2. Z3 at -19 is larger than the B = 256 container (section 10) on every Llama file, by 0.5-2.5
>   points, and within +-0.5 points of it on TQ2_0.
> - Z3-P3. Z3 at -19 is smaller than Z1 at -19 on IQ4_XS and Q4_K_M (4-bit q), and within 0.5 points of
>   it on Q8_0 (the same bytes).

> Added 2026-10-29, after the Z1 results (zstd -19 on one byte per value beats the per-tensor Huffman code
> by 0.63-0.75 points on Q6_K, Q4_K_M and IQ4_XS, 0.03 on Q8_0) and before testing why. Hypothesis L:
> zstd re-derives its literal Huffman table for each block of at most 128 KiB, and the distribution of q
> changes within a tensor, so order-0 statistics per chunk are lower than per tensor.
> - L-P1. The order-0 entropy of q summed over 131,072-value chunks (`chunk_entropy.py`) is lower than the
>   per-tensor entropy by 0.4-1.0 points of the file on Q6_K, Q4_K_M and IQ4_XS, and by under 0.15 points
>   on Q8_0.
> - L-P2. On those three files, chunk entropy plus a table cost of 5 bits per symbol of the alphabet per
>   chunk is still below the per-tensor Huffman code.

> Check 2026-10-29 of the zstd baseline (`RESULTS.md` section 11, `results/zstd_fields/table.txt`):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | Z-P1 | Z1 -19 at least 1 point under whole-file zstd -19, every file | 1.61 (IQ4_XS) to 3.29 (Q6_K) points | right |
> | Z-P2 | Z1 -19 within -0.6 to +0.3 of the B = 256 container on Llama, +-0.3 on TQ2_0 | Q8_0 -0.03, Q6_K -0.63, Q4_K_M -0.75, IQ4_XS -0.75, TQ2_0 -0.10 | miss: three Llama files further under (the container's indexes, 0.67-0.84 points) |
> | Z-P3 | Z2 within 0.1 of Z1 at the same level | 9 of 10; Q8_0 at -19 0.20 larger | half |
> | Z-P4 | Z1 -3 0-0.5 points above Z1 -19 | Q6_K 0.08, TQ2_0 0.07; Q8_0 0.72, Q4_K_M 3.62, IQ4_XS 3.68 | miss (2 of 5): -3 does not recover one byte per 4-bit value |
> | Z-P5 | each file under 30 minutes | at most 28.3 minutes (IQ4_XS) | right |
> | Z3-P1 | Z3 -19 under whole-file zstd -19, every file | every file | right |
> | Z3-P2 | Z3 -19 0.5-2.5 points above the container on Llama, +-0.5 on TQ2_0 | Q8_0 -0.03, Q6_K +1.94, Q4_K_M +0.23, IQ4_XS -0.21; TQ2_0 +0.41 | miss (2 of 5) |
> | Z3-P3 | Z3 -19 under Z1 -19 on IQ4_XS and Q4_K_M; within 0.5 on Q8_0 | IQ4_XS +0.54, Q4_K_M +0.98 above; Q8_0 equal | miss (1 of 3): one byte per value is better for zstd at -19 |
> | L-P1 | chunk entropy 0.4-1.0 points under per-tensor on Q6_K, Q4_K_M, IQ4_XS; under 0.15 on Q8_0 | 0.008, 0.006, 0.008; Q8_0 0.021 | miss: hypothesis L refuted |
> | L-P2 | chunk entropy + tables under the per-tensor Huffman code | above it on every file | miss |
>
> Tally: 3 right, 1 half, 6 miss. What the misses located: the containers' coding is not worse than zstd's
> (without indexes the container is smaller than Z1 in every file); Z1's lead over the container is the
> cost of random access.

> Check 2026-10-29 of the GPU decoder on pocl (`RESULTS.md` section 12):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | G-P1 | all ten containers restore byte for byte on pocl | 20 of 20 runs, SHA-256 equal | right |
> | G-P2 | compiles with NVRTC for sm_61 and sm_80 | after one fix (helpers needed `__device__`): sm_61, sm_80, sm_90, 10 kernels | right after a fix (the first compile failed, kept) |
> | G-P3 | at least 8 kernel mutants, all caught | 14 of 14 | right |
> | G-P4 | GPU path equals `gguf_pack.py unpack` for every tensor | 10 of 10 files, every tensor | right |
> | G-P5 | whole file under 10 minutes on pocl | at most 27.5 s | right |

---

# Predictions: the GPU decoder on a GTX 1050 Ti, CUDA through cupy (2026-10-30)

Written 2026-10-30, before the run, committed on its own (NORMS 3.1). Machine: the Windows desktop's WSL2
Ubuntu, GTX 1050 Ti 4 GB (compute capability 6.1, 112 GB/s memory bandwidth by specification), driver
560.94, cupy 14.2.0 (CUDA runtime 12.9). The ten section-10 containers, copied there and checked by SHA-256;
restored files checked against `results/model_sha256.txt`. First run of the CUDA dialect on a GPU.
Estimates from: one thread per index block decoding serially with byte loads and strided writes
(uncoalesced: each thread writes its own block), against the 0.6-4.4 s of the same kernels on pocl.

- N1. All ten containers restore byte for byte (SHA-256 equal to the original's).
- N2. Total kernel time per Llama file at B = 256: 0.6-3.0 s; TQ2_0: 0.2-1.5 s.
- N3. Kernel time at B = 64 is 0.5-1.0 of B = 256's (four times the threads, chains four times shorter).
- N4. decode is the largest kernel in every Llama file; on TQ2_0 repack_tq2_0 is at least a third of the
  kernel time (on pocl it is 70%).
- N5. Kernel output rate (GGUF bytes per kernel second) 0.3-2.5 GB/s, under 3% of the card's bandwidth.
- N6. The kernels take 1.5-6x less time than on pocl (section 12) for the same container.
- N7. Wall time per file 5-40 s (host parsing, transfers and the file write dominate).

> Check 2026-10-30, after the run (`RESULTS.md` section 13, `results/gpu_decode/gtx1050ti/`):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | N1 | all ten restore byte for byte | 20 of 20 runs; every tensor equal to the CPU decoder (10 of 10) | right |
> | N2 | B = 256 kernel time 0.6-3.0 s (Llama), 0.2-1.5 s (TQ2_0) | 3.29-4.43 s (Llama); 0.58 s (TQ2_0) | miss on Llama: every file above the range |
> | N3 | B = 64 / B = 256 kernel time 0.5-1.0 | Q8_0 0.43; Q6_K 0.60, Q4_K_M 0.58, IQ4_XS 0.57, TQ2_0 0.83 | half (4 of 5) |
> | N4 | decode the largest kernel in every Llama file; repack_tq2_0 at least a third on TQ2_0 | at B = 64 repack_q6_k and repack_iq4_xs are larger; TQ2_0 45-54% | half |
> | N5 | 0.3-2.5 GB/s | 0.20-0.94; four B = 256 Llama runs under 0.3 | half |
> | N6 | 1.5-6x less kernel time than pocl | B = 64 1.58-3.08, TQ2_0 3.2-3.9; B = 256 Llama 0.83-1.17 | half: at B = 256 the GPU is no faster than the CPU |
> | N7 | wall 5-40 s per file | 7.8-17.8 s; TQ2_0 2.1 s (under) | half |
>
> Tally: 1 right, 5 half, 1 miss. The misses say the kernels are far slower on this GPU than the estimate
> from pocl assumed; the access pattern (byte loads, strided writes) is the hypothesis to test next.

---

# Predictions: the GPU decoder on an Intel HD Graphics 500, OpenCL (2026-10-30)

Written 2026-10-30, before the run, committed on its own (NORMS 3.1). Machine: the Intel box (Celeron
J3455, HD Graphics 500, Gen9, 12 execution units, up to 750 MHz, memory shared with the CPU), Intel compute
runtime (NEO) through pyopencl 2026.1.4. The box runs other services and has about 1 GB of RAM free, so
only the TQ2_0 containers (the smallest; its largest tensor has 49 M weights) are run; the Llama files
would need over 1 GB for their 262 M-weight embedding.

- I1. Both TQ2_0 containers (B = 64, 256) restore byte for byte; the 22 GPU-decoder tests pass on this
  device if pytest is present (the venv is not changed to add it).
- I2. Kernel time 1-8 s per container (pocl on the i5-3470T: 1.84-1.88 s; GTX 1050 Ti 0.48-0.58 s).
- I3. Peak RSS under 700 MB.

> Check 2026-10-30, after the run (`RESULTS.md` section 14, `results/gpu_decode/hd500/`):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | I1 | both TQ2_0 containers byte for byte; tests if pytest is present | 4 of 4 runs identical, 2 of 2 equal to the CPU decoder; pytest absent, tests not run | right (tests SKIP, as allowed) |
> | I2 | kernel time 1-8 s | 4.81 and 5.12 s | right |
> | I3 | peak RSS under 700 MB | 435-542 MB | right |

---

# Predictions: kernels v2, the access-pattern hypothesis (2026-10-30)

Written 2026-10-30, before the code, committed on its own (NORMS 3.1). Hypothesis (RESULTS section 13):
the v1 kernels are limited by their memory access pattern (byte loads, strided writes, one thread per
quantization block in the repack). v2: decode reads the stream as aligned 32-bit words into a 64-bit bit
buffer, keeps each work-group's 64 blocks of output in local memory (for B up to 256) and writes them
out coalesced; the repack kernels use one work-item per output byte group, so neighbouring work-items read
neighbouring values; TQ2_0's trits come from a 243 x 5 digit table. Same container format, same outputs.
Measured on the GTX 1050 Ti, v1 and v2 in the same session on every container, alternating.

- V1. v2 restores all ten containers byte for byte on pocl and on the GTX 1050 Ti, and passes the same tests
  plus the v1 mutants carried over to v2.
- V2. On the GTX 1050 Ti, v2's decode kernel takes 3-10x less time than v1's at B = 256, and 2-6x less at
  B = 64.
- V3. v2's repack kernels take 3-15x less time than v1's on every type.
- V4. Total kernel time per Llama file falls 2.5-8x; output rate 1-6 GB/s of GGUF bytes.
- V5. On pocl, v2 takes 0.5-2x v1's kernel time (a CPU gains less from coalescing).
If V2 fails (decode under 2x faster), the access pattern is not the main limit of decode, and the serial
dependence of each block's symbol chain is the next suspect.

> Check 2026-10-30, after the runs (`RESULTS.md` section 15):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | V1 | v2 byte for byte on pocl and the GTX 1050 Ti; tests and carried-over mutants | 40 of 40 on each; 20 of 20 check runs equal to the CPU decoder on each; 44 GPU tests pass; 25 mutants caught (one equivalent one replaced) | right |
> | V2 | decode 3-10x faster at B = 256, 2-6x at B = 64 | 3.2-6.2x; 2.3-3.2x | right |
> | V3 | repack 3-15x faster on every type | Q8_0 4.2-4.6, TQ2_0 6.6-6.8; Q4_K 17.2-17.3, IQ4_XS 19.1, Q6_K 35.3-35.6 | half: three types beyond the range (the v1 repack was worse than estimated) |
> | V4 | total 2.5-8x faster per Llama file; 1-6 GB/s | 3.1-7.7x; 1.22-2.84 GB/s | right |
> | V5 | on pocl v2 takes 0.5-2x v1's time | 0.71-1.31x | right |
>
> Tally: 4 right, 1 half. The access-pattern hypothesis of section 13 holds.

---

# Predictions: decode3, the occupancy hypothesis (2026-10-31)

Written 2026-10-31, before the code, committed on its own (NORMS 3.1). Hypothesis (RESULTS section 15):
decode2 is limited by occupancy. Its static local tile is 64 x 256 ushort = 32 KiB per work-group of 64
work-items whatever B is; on the GTX 1050 Ti (96 KiB of shared memory per SM, specification) that allows
at most 3 work-groups, 192 threads, per SM (9% of the 2048 it can hold). decode3: the same per-block decoding,
staged in chunks of 64 symbols per block (8 KiB per work-group for any B, so B is no longer limited to 256);
each chunk written out coalesced before the next. Kernels v3 = decode3 + v2's other kernels. Measured on the
GTX 1050 Ti, v2 and v3 alternating within each container; cupy's kernel attributes (registers, static
shared memory) recorded.

- O1. v3 restores all ten containers byte for byte on the GTX 1050 Ti, passes the tests, and its mutants are
  caught.
- O2. decode3 takes 1.5-4x less time than decode2, at B = 64 and at B = 256.
- O3. Total kernel time per Llama file falls 1.3-3x from v2; output rate 2-8 GB/s.
- O4. decode2's recorded static shared memory is 32,768 bytes and decode3's 8,192.
If O2 fails (under 1.3x), occupancy is not the main limit, and the next suspect is the latency of each
work-item's serial symbol chain.

> Check 2026-10-31, after the runs (`RESULTS.md` section 16; medians of five rounds):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | O1 | v3 byte for byte on the GTX 1050 Ti, tests pass, its mutants caught | 140 of 140 restores, tests pass; 3 of 4 decode3 mutants caught after poisoning the buffers; the barrier-race mutant survives | half |
> | O2 | decode3 1.5-4x less time than decode2, B = 64 and 256 | 1.36-2.38x; under 1.5 for IQ4_XS and TQ2_0 at B = 64 | half (8 of 10) |
> | O3 | total per Llama file 1.3-3x less; 2-8 GB/s | 1.22-2.07x (IQ4_XS B = 64 under); 2.30-4.39 GB/s | half |
> | O4 | static shared memory 32,768 (decode2) and 8,192 (decode3) bytes | 32,768 and 8,192 | right |
>
> Tally: 1 right, 3 half. Occupancy was a limit, not the main one. The first single-run session was too
> noisy to judge; the tests' blindness to stale buffers was found and fixed (poisoned buffers).

---

# Predictions: other models (2026-10-31)

Written 2026-10-31, before any of these files is downloaded in full, committed on its own (NORMS 3.1).
Question: do the container's sizes and the GPU decoder (kernels v3) carry over from Llama-3.2-1B to other
models? Files (bartowski's GGUF repos, Q8_0, Q6_K, Q4_K_M and IQ4_XS of each; tensor types read from the
headers: Q8_0, Q6_K, Q4_K, Q5_K, IQ4_XS and F32 only, all handled by the container):
Qwen2.5-1.5B-Instruct (another family, similar size), gemma-2-2b-it (another family; a 590 M-weight
embedding), Meta-Llama-3.1-8B-Instruct (the same family, 8x the size). Containers written and decoded on
the CPU of the desktop (WSL2), the GPU decoder on its GTX 1050 Ti. Reference values, Llama-3.2-1B (RESULTS
sections 4 and 10): container B = 256 Q8_0 93.29%, Q6_K 96.27, Q4_K_M 96.04, IQ4_XS 97.19; zstd -3 on the
whole file 95.55, 99.40, 97.92, 98.56; v3 output rate 2.30-4.39 GB/s.

- M1. All 24 containers (12 files, B = 64 and 256) restore byte for byte on the CPU decoder.
- M2. Container size at B = 256 within 2 points of Llama-3.2-1B's for the same format, on all 12 files.
- M3. The container is smaller than zstd -3 on the whole file for all 12 files, by 1-4 points.
- M4. Llama-3.1-8B is within 1 point of Llama-3.2-1B at each format (size does not move it).
- M5. v3 on the GTX 1050 Ti restores all 24 byte for byte (tensors equal to the CPU decoder), the largest
  tensors (525-590 M weights) included, within the 4 GB of device memory.
- M6. v3 output rate 2-6 GB/s on every file; Llama-3.1-8B's rate at least Llama-3.2-1B's for the same
  format (larger tensors fill the GPU better).

# Predictions: kernels v2 and v3 on the Intel HD Graphics 500 (2026-10-31)

Same commit. Same box and runtime as section 14. pytest is added to the box's Python environment (it was
not changed in section 14). Kernels v1, v2 and v3 alternating; the TQ2_0 containers first, then the Llama
files that fit in memory (another service session is stopped to make room, a 1.5 GB memory cap on the
run).

- J1. The GPU-decoder tests (66) pass on this device; v2 and v3 restore both TQ2_0 containers byte for byte.
- J2. On TQ2_0, v2 takes 1.5-5x less kernel time than v1 (v1: 4.81-5.12 s).
- J3. decode3 takes 1.0-2x less time than decode2 (64 KiB of local memory per subslice: 2 work-groups of
  decode2 at most).
- J4. The decode3 barrier-race mutant (missed on the GTX 1050 Ti) is caught here: a work-group of 64 runs
  as several SIMD8/16 hardware threads.
- J5. Under the 1.5 GB cap, at least Llama-3.2-1B IQ4_XS restores byte for byte; Q8_0 does not fit.

> Check of J1-J5, 2026-10-31, after the run (`RESULTS.md` section 17):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | J1 | 66 GPU tests pass; v2, v3 restore TQ2_0 byte for byte | 98 tests pass (66 GPU); 84 of 84 restores identical, v1-v3 | right |
> | J2 | v2 1.5-5x less kernel time than v1 on TQ2_0 | 1.92 (B = 64), 2.05 (B = 256) | right, but all of it from the repack: v2's decode is 2-3x slower than v1's |
> | J3 | decode3 1.0-2x less time than decode2 | 2.14, 2.08 | half (just over) |
> | J4 | barrier-race mutant caught here | missed, 28 of 29 caught | miss |
> | J5 | under 1.5 GB at least IQ4_XS restores; Q8_0 does not fit | IQ4_XS, Q4_K_M, Q6_K fully; Q8_0's timing passes fit, its check pass was killed | half |
>
> Tally: 2 right, 2 half, 1 miss. Not foreseen: on this GPU v1's decode beats decode2 and, at B = 64, decode3.

> Check of M1-M6, 2026-11-01, after the runs (`RESULTS.md` section 18):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | M1 | 24 containers byte for byte on the CPU decoder | 22 at first; gemma Q8_0 refused by the packer (a stream past the u32 offsets); 24 of 24 after the wide-offset change | half: the format had a limit the prediction did not foresee |
> | M2 | B = 256 within 2 points of Llama-3.2-1B, same format | +0.14 to +0.96 | right |
> | M3 | container smaller than zstd -3 whole file by 1-4 points | 0.66-3.23; Qwen IQ4_XS under 1 | half (11 of 12 in range) |
> | M4 | Llama-3.1-8B within 1 point of Llama-3.2-1B | +0.39 to +0.96 | right |
> | M5 | v3 restores all 24, largest tensors within 4 GB | 120 of 120 runs, checks equal; peak 2,994 MiB | right (gemma Q8_0 after the format change) |
> | M6 | 2-6 GB/s on every file; 8B at least 1B's rate | 1.63-4.52, 4 of 24 under 2; same-session control: 8B at 0.82-0.86 of 1B | half, and the second part a miss |
>
> Tally: 3 right, 3 half (one with a miss in it). Not foreseen: the u32 limit of the superblock offsets.

---

# Predictions: why Llama-3.1-8B decodes slower than Llama-3.2-1B (2026-11-01)

Written 2026-11-01, before the runs, committed on its own (NORMS 3.1). Section 18's same-session control
gave the 8B file 0.82-0.86 of the 1B file's kernel rate (v3, B = 256, GTX 1050 Ti). What is already known
from the recorded data: for Q8_0 the two q codes are alike (7.69-7.75 bits per symbol, longest code 11 bits,
so no symbol leaves the 12-bit window table); tensors of the same size are about 10% slower in the 8B run;
the repack kernel, which does not depend on the code, is slower too (0.72 of the 1B rate). In the 1 Hz
nvidia-smi samples taken while the GPU was busy the SM clock had a median of 1556 MHz in the 1B Q8_0 runs and
1303 MHz in the 8B runs; within an 8B run it steps between 480 and 1594 MHz. The 8B run spends 2.5 s in
kernels out of about 190 s of wall time, the 1B run 0.3 s out of about 6 s.

Hypothesis H: the cause is the GPU's clock control, not the model. The 8B run leaves the GPU idle most of the
time between kernels for long enough that the driver lowers the SM clock, and its kernels run at that lower
clock; the 1B run ends within the high-clock period after start.

Test (`clock_probe.py`, Q8_0, B = 256, three rounds alternating): the SM clock measured on the GPU before
every decode3 and repack launch (a one-thread kernel timing clock64 against globaltimer), in five
conditions: 1B; 8B; 1B with a sleep before each tensor (0.8 s, the 8B run's idle time per tensor); 8B and 1B
with a keep-alive thread that runs a one-block spin kernel on its own stream about half of the time.

- K1. All restores byte for byte.
- K2. Plain runs repeat the gap: 8B kernel rate 0.75-0.92 of 1B's.
- K3. The probed SM clock at decode3 launches has a lower median in the 8B runs, and the ratio of the
  medians (8B / 1B) is within 0.06 of the ratio of the rates.
- K4. Per SM cycle (decode3 symbols per cycle, 16.8 M-weight tensors, the size both models have), the 8B
  run is within 5% of the 1B run.
- K5. The 1B run with sleeps falls to 0.75-0.92 of the plain 1B rate, with a lower probed clock.
- K6. With the keep-alive, the 8B run's rate is 0.95-1.05 of the 1B run's with keep-alive.

> Check of K1-K6, 2026-11-01, after the run (`RESULTS.md` section 19):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | K1 | all restores byte for byte | 17 of 17 | right |
> | K2 | plain 8B at 0.75-0.92 of 1B's rate | 0.71 (runs 0.61-0.79) | miss (gap larger than in section 18) |
> | K3 | probed clock lower for 8B; ratio of medians within 0.06 of the rate ratio | 1269 / 1684 MHz = 0.75, rates 0.71 | right |
> | K4 | 8B within 5% of 1B per SM cycle | 1.10 without keep-alive (8B higher), 0.98 with it | half: within 5% at equal clocks, not at different clocks |
> | K5 | 1B with sleeps at 0.75-0.92 of plain 1B, lower clock | 0.21, clock 607 MHz | half: direction right, effect four times larger |
> | K6 | 8B with keep-alive at 0.95-1.05 of 1B with keep-alive | 1.19 | miss: the 8B file is faster at equal clock |
>
> Tally: 2 right, 2 half, 2 misses. H holds: the gap is the clock. Not foreseen: that the probes alone keep
> the clock up, and that the clock can still drop under the keep-alive.

## Clock thresholds and IQ4_XS (written 2026-11-03 before the run; committed on their own)

Section 19's open points. GTX 1050 Ti, driver 560.94, WSL2, as section 19. `clock_threshold.py`: after 1 s of
load, a host sleep of 0-2000 ms (12 gaps, three rounds, shuffled), then probes between 2 ms spin kernels for about
300 ms; "before" = the probe at the end of the load. IQ4_XS: `clock_probe.py` on Llama-3.2-1B and Llama-3.1-8B
IQ4_XS, B = 256, plain and with keep-alive, three rounds alternating.

- T1. Gaps of 10 ms or less: median first probe after the wait at least 0.95 of the median "before" clock.
- T2. Gaps of 500 ms or more: median first probe at most 0.6 of "before" (section 19: 607 MHz at decode3 with
  0.8 s sleeps, 0.36 of 1684).
- T3. The shortest gap whose median first probe is below 0.9 of "before" is in 20-300 ms.
- T4. After the 2000 ms gaps, the clock is back to at least 0.95 of "before" within 5-200 ms of load (median).
- T5. IQ4_XS, every restore byte for byte; plain runs: the 8B median probed clock at decode3 below the 1B one;
  with keep-alive the 8B run's rate at least 0.95 of the 1B run's (section 18's gap, 0.86, closes).

> **Check, 2026-11-03** (`results/clock_threshold/table.txt`; `RESULTS.md` section 20):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | T1 | gaps of 10 ms or less: first probe at least 0.95 of before | 0.9994-1.0038 | right |
> | T2 | gaps of 500 ms or more: first probe at most 0.6 of before | 0.9980-1.0005 | miss: no drop |
> | T3 | first gap below 0.9 of before in 20-300 ms | none up to 2000 ms | miss |
> | T4 | after 2000 ms, back to 0.95 within 5-200 ms | never fell; first probe at 0.38-0.41 ms | miss (no drop to recover from) |
> | T5 | restores exact; plain 8B clock below 1B's; keep-alive 8B rate at least 0.95 of 1B's | 12 of 12; 1684.1 against 1684.4 (one run of three lower); 1.244 | half: the clock part holds in one run of three |
>
> Tally: 1 right, 1 half, 3 misses. The wrong assumption: that the length of one wait sets the drop (section 19's
> 607 MHz came from a run idle most of the time for tens of seconds, not from one 0.8 s wait).

## GQZ2 read by llama.cpp (written 2026-11-03 before any code of it; committed on their own)

Plan `LLAMACPP_GQZ_PLAN.md`. Dev box (i5-3470T, 4 cores). Python's `unpack` restores these files at 8-13 MB/s
(section 10 logs).

- F1. `llama-gqz-unpack`: 10 of 10 containers restore to files with the original sha256.
- F2. Logits from the .gqz and from the .gguf (Q4_K_M and Q8_0, B = 256) byte-identical; KLD 0, same top 100%.
- F3. C++ decode with 4 threads at 80-600 MB/s of GGUF bytes (estimate: Huffman decode with a table, one core
  about 50-150 M symbols/s), so 2-20 s per 1B file.
- F4. Each of the four decoder mutants changes the sha256 of at least one of the 10 files; the mutant of the
  TQ2_0 trit order changes only the TQ2_0 files, the Q4_K one only Q4_K_M (its Q4_K tensors) files.

> Check of F1-F4, 2026-11-03, after the run (`RESULTS.md` section 21):
>
> | | prediction | measured | verdict |
> |---|---|---|---|
> | F1 | 10 of 10 restore with the original sha256 | 10 of 10 | right |
> | F2 | logits byte-identical, KLD 0, same top 100% | identical (Q4_K_M, Q8_0), 0.000000, 100% | right |
> | F3 | 80-600 MB/s on 4 threads | in memory 150.5 and 233.1; tool to disk 61.6-97.6 (3 of 10 below 80) | half |
> | F4 | every mutant caught; TQ2_0 one only TQ2_0, Q4_K one only Q4_K_M | all caught; TQ2_0 right; Q4_K one also IQ4_XS (its Q5_K tensors) | half |

## Long waits, low duty cycles, and the 8B / 1B rate at full clock (written 2026-11-04 before the run; committed on their own)

Questions left by section 20. GTX 1050 Ti, driver 560.94, WSL2, as sections 19-20. `clock_idle.py`: after 1 s of
load and a probe ("before"), either one host sleep of 5, 10, 20, 40 or 80 s and a ramp of probes, or 30 s of bursts
every 800 ms (a probe, then a spin kernel of 1, 10, 100 or 400 ms); two rounds, shuffled.

- L1. Idle 5 s: first probe after the sleep at least 0.95 of before (median of two rounds).
- L2. Idle 20, 40 and 80 s: first probe at most 0.6 of before.
- L3. Bursts of 1 and 10 ms every 800 ms: median burst-start clock after the first 10 s at most 0.6 of before.
- L4. Bursts of 400 ms every 800 ms: median burst-start clock after 10 s at least 0.95 of before.
- L5. Where an idle period dropped the clock, the ramp is back to 0.95 of before within 500 ms (median).

The 8B / 1B gap. Hypothesis H-W, from section 20's per-launch data (post hoc, so tested here on new runs):
the decoder's cost is per weight (per symbol), not per GGUF byte; Llama-3.1-8B IQ4_XS stores fewer bytes per
quantized weight than Llama-3.2-1B IQ4_XS (whose embedding is Q6_K, 29% of its bytes), so at equal speed per
weight it gives fewer GB/s. Hypothesis H-K: the keep-alive adds a fixed delay to every launch, which weighs more on
the 1B file's short kernels. `clock_probe.py`, kernels v3, B = 256: IQ4_XS and Q8_0 of both models, plain and
with keep-alive, five rounds alternating.

- W1. IQ4_XS plain, runs whose median decode3 probe is at least 1650 MHz: 8B / 1B in GB/s 0.88-0.96, in quantized
  weights per kernel second 0.95-1.05.
- W2. Q8_0 plain, same clock condition: 8B / 1B within 0.93-1.07 in weights per second.
- W3. With keep-alive, kernels that take under 0.05 ms in the plain run of the same file take 0.05-0.2 ms longer
  (median over matched launches), in both models and both formats.
- W4. decode3 on q streams of 16.8-58.7 M symbols: 8B within 5% of 1B in symbols per second (IQ4_XS, plain, full
  clock).

## Kernels v4: what limits decode3 (written 2026-11-04 before any GPU run of v4; committed on their own)

Section 16 left a hypothesis: decode3 is limited by each work-item's serial chain of dependent lookups (H-chain,
latency). Arithmetic from section 20's data says the chain alone is too short to explain the time: on the GTX 1050
Ti, decode3 does 6.7 G symbols/s on IQ4_XS q streams at 1684 MHz, 0.66 symbols per SM cycle; with 12 work-groups of
64 resident per SM (8 KiB of static local memory each, 96 KiB per SM), that is one symbol per about 1,160 cycles per
work-item, against about 100-200 for one window-table hit in L1 and its shifts (*estimate*). Two throughput suspects
(H-lsu): (a) the tile write `tile[LID * CH + k]` with CH = 64 ushort puts the 32 lanes of a warp in one bank (32-way
conflict on every symbol); (b) the window-table read is a gather of 32 different addresses per warp from global
memory. Candidates (`gpu_kernels.py` v4): decode4p (tile rows padded to CH + 2), decode4s (+ table in local memory),
decode4i (+ two blocks per work-item, two chains), decode4si (both), decode4n (no tile, diagnostic). Bench
`gpu_v4_bench.py` on the GTX 1050 Ti: up to 4 q streams of at least 1 M symbols per container, Llama-3.2-1B and
Llama-3.1-8B Q8_0 and IQ4_XS, B = 256 and 64, five rounds, variants shuffled, a clock probe before each launch.

- V1. Occupancy sweep (extra dynamic local memory): decode3 time at 6 resident work-groups per SM within 1.3x of
  the time at 12, and from 2 to 12 resident work-groups the time falls less than 3x (a latency limit would give
  about 6x). H-chain is then not the main limit.
- V2. decode4p / decode3 time 0.55-0.85 on every stream (B = 256).
- V3. decode4s / decode4p 0.60-0.95.
- V4. decode4i / decode4p 0.85-1.10.
- V5. The fastest candidate decodes the q streams at 1.4-2.5 times decode3's symbols per second (B = 256).
- V6. Every candidate's output equals decode3's on every stream and round; the 200 pocl tests pass; every v4
  mutant is caught on pocl, except possibly the barrier one (as decode3's, section 16).

## GQZ2 read by llama.cpp in one pass (written 2026-11-04 after a first logits check, before the measurement run; committed on their own)

Section 21 restored the whole container into a memory file, then loaded it: two copies at load (peak RSS 1.28x
the .gguf's for Q4_K_M, 1.45x for Q8_0). The one-pass reader (`llama-gqz.cpp`, LLAMACPP_GQZ_STREAM in
`llamacpp_gqz/`): the GGUF reader gets a sparse memory file holding only the header; each tensor is decoded from the
container in slices of quantization blocks (about 2 M weights, each slice starting on an index block of every field)
straight into its buffer (or into one staging buffer the size of the tensor for a non-host buffer). Done before
these were written: one check, Q4_K_M, 1 chunk, logits identical. Dev box (i5-3470T, 4 threads), CPU build.

- S1. `llama-gqz-unpack` (now through the slice decoder): 10 of 10 containers restore with the original sha256.
- S2. Logit files of the .gqz (B = 256) and the .gguf byte-identical for Llama-3.2-1B Q8_0, Q6_K, Q4_K_M, IQ4_XS and
  bitnet TQ2_0 (4 chunks of 512 of C1p, 4 threads).
- S3. Peak RSS of the one-pass .gqz run at most 1.05x the .gguf run with `--load-mode none` (both copies of the
  data now one), for Q4_K_M and Q8_0; and below the section 21 path's (LLAMA_GQZ_FULL=1) for both.
- S4. Decode rate during load 120-260 MB/s of GGUF bytes (section 21: 150-233 MB/s into memory), Q4_K_M and Q8_0.
- S5. Each of four mutants of the slice code (slice start off one index block; slice length one block short;
  a range that does not start on a block accepted from the wrong block; the header copied one byte late) makes
  at least one of S1's ten files or S2's five logit files differ, or fails with an error.

## Ternary models trained from scratch against ternary models converted from full precision (written 2026-11-04 before any statistic of the new files was computed; committed on their own)

Section 6 measured one ternary model, bitnet_b1_58-large (trained ternary from scratch, 1bitLLM's reproduction):
zeros 0.366, trit entropy 1.5778 bits, 5-trit Huffman with the index every 64 groups 1.5990 bits per weight. New
files (revisions and SHA-256 in `results/ternary2/sha256.txt`, all equal to the Hugging Face LFS records):

- trained ternary from scratch: microsoft BitNet b1.58 2B4T (TQ2_0 GGUF converted by Synapticode from Microsoft's
  bf16 master weights), tiiuae Falcon-E-1B-Base (packed 2-bit safetensors);
- converted from a full-precision model by continued training: tiiuae Falcon3-1B-Instruct-1.58bit (from
  Falcon3-1B-Instruct; packed safetensors), HF1BitLLM Llama3-8B-1.58-100B-tokens (from Llama-3-8B-Instruct, 100 B
  tokens; TQ2_0 GGUF by brunopio).

No ternary model quantized after training without retraining was found to compare (the user's "post-training"
group is represented by the two converted models). Measured on the ternary linear tensors only (embeddings and
output layers are not ternary in these files), with section 6's code (`kq_measure.py`'s TQ2_0 path; the safetensors
unpacked to TQ2_0 codes, rows in their stored order). Basis for the guesses: absmean ternarization of a Gaussian
weight gives 2 Phi(0.399) - 1 = 0.31 zeros (*estimate*).

- TT1. Share of zeros: the two converted models in 0.28-0.36; the three trained-from-scratch models in 0.33-0.45.
- TT2. Every model's ternary tensors code to 1.56-1.60 bits per weight with the index every 256 groups (76-78% of
  TQ2_0's 2.0625, 92-95% of TQ1_0's 1.6875).
- TT3. Every model: 5-trit groups gain at most 0.01 bits per weight over single trits (neighbouring trits nearly
  independent).
- TT4. Trained-from-scratch and converted models differ by less than 0.03 bits per weight in coded size (the
  within-group spread at most as large).
- TT5. The two new GGUF files: containers at B = 64 and 256 restore byte for byte.
- TT6. In every model, the tensor type with the highest median share of zeros is attn_q or attn_k.

## Idle periods without load, repeated (written 2026-11-04 after section 22's first run, before this one; committed on their own)

Section 22's first run: bursts of 1 or 10 ms every 800 ms lowered the clock to 131 MHz in every trial, from 3.20 s
on; one idle period of 80 s lowered it in 2 of 2 rounds, of 5-40 s in 3 of 8, and after a drop the clock was not
back to 0.95 of before within the 0.3 s ramp. `clock_idle.py --idle-only --rounds 6 --probes 1500` (about 3.2 s of
ramp), the start time of every trial recorded, nvidia-smi at 4 Hz.

- I1. Idle 80 s: first probe at most 0.6 of before in at least 5 of 6 rounds; idle 5 s and 10 s: in at most 2 of 6
  each.
- I2. In every trial whose first probe is at most 0.6 of before, nvidia-smi shows P5 or P8 during the sleep; in
  every trial without a drop, P0 throughout the sleep (the drop happens during the wait, not at the first kernel).
- I3. After a drop, back to 0.95 of before within 0.5-3 s of load (median).

## Kernels v4, round 2: more chains per SM (written 2026-11-04 after round 1's results, before round 2's run; committed on their own)

Round 1 (V1-V6): every candidate was as slow as decode3 or slower, and the occupancy sweep on Llama-3.2-1B showed
time growing as fewer work-groups fit per SM (12 resident: 1.00; 6: 1.68; 2: 3.64, against 2.0 and 6.0 for a pure
latency limit), so decode3 is largely latency-bound and the candidates lost by taking more local memory or registers
per chain. The 8B streams of round 1 ran with the card's memory full (WDDM paging) and are not used. Round 2
(`gpu_kernels.py` decode5_*): chunks of 32 or 16 symbols (4 or 2 KiB of tile per work-group, so registers, 48 per
work-item, limit residency to 21 work-groups), and the same with registers capped by `__launch_bounds__` so 24 or 32
fit. Bench `gpu_v5_bench.py`: each stream measured when the restore decodes it (no streams kept, free device memory
logged on every row), Llama-3.2-1B and Llama-3.1-8B Q8_0 and IQ4_XS.

- V7. decode5_32 / decode3 in 0.65-0.90 on q streams of at least 16 M symbols, B = 256 and B = 64.
- V8. decode5_16 within 0.05 (relative) of decode5_32 (both limited by registers at 21 work-groups).
- V9. decode5_16r compiles without register spills (no local memory) and is faster than decode5_16; decode5_16r /
  decode3 in 0.50-0.85.
- V10. Every output equal to decode3's; the 300 tests pass on pocl and on the GTX 1050 Ti.
- V11. Free device memory at least 0.5 GiB on every bench row.

### One pass, second run (written 2026-11-04 after S3 failed and the fix, before the second run; committed on their own)

S3 failed in the first run (`results/llamacpp_gqz_stream/run1_before_release/README.md`): the container's own
mapped pages stayed resident. Fix: each chunk's container pages released after it is read (MADV_DONTNEED). Done
before these were written, so they are not blind: one Q4_K_M run (peak RSS 1,287,492 kB against the .gguf without
mmap's 1,275,620) and, on an idle machine, two timings of each format (3.8-3.9 s for Q4_K_M and Q8_0).

- S6. Peak RSS of the one-pass run at most 1.05x the .gguf run without mmap, Q4_K_M and Q8_0; below the
  LLAMA_GQZ_FULL=1 path's by at least the restored file's size minus 5% (it holds that copy and the one-pass run
  does not).
- S7. Decode during load, on an idle machine (load average under 0.5 before each run): 180-400 MB/s of GGUF bytes
  for Q4_K_M and Q8_0, and at most 1.05x the time of the LLAMA_GQZ_FULL=1 path's restore.
- S1, S2 and S5 rerun with the fixed code: S1 and S2 hold again; every S5 mutant is caught.

### Check of L1-L5, W1-W4, I1-I3, 2026-11-04 (`results/clock_idle/table.txt`, `results/clock_idle2/table.txt`; `RESULTS.md` section 22)

| | prediction | measured | verdict |
|---|---|---|---|
| L1 | idle 5 s: first probe at least 0.95 of before (median of 2) | 0.995 and 0.399 (median 0.697) | miss |
| L2 | idle 20, 40, 80 s: at most 0.6 | 80 s 0.078 both; 20 s and 40 s 0.078 once, about 1.0 once | half |
| L3 | bursts of 1 and 10 ms per 800 ms: at most 0.6 after 10 s | 0.078 in all four, from 3.20 s | right |
| L4 | bursts of 400 ms per 800 ms: at least 0.95 | 0.987, 0.988 | right |
| L5 | after a drop, back to 0.95 within 500 ms | ramp ended at 0.32-0.40 s at 0.75-0.85 | not testable (I3: 577-729 ms) |
| W1 | IQ4_XS plain at full clock: GB/s 0.88-0.96, weights/s 0.95-1.05 | 0.958, 1.041 (one 1B run at full clock) | right |
| W2 | Q8_0 plain at full clock: weights/s 0.93-1.07 | no 1B Q8_0 plain run at full clock | not testable |
| W3 | keep-alive adds 0.05-0.2 ms to short launches | 0.041-0.057 ms per round, 14 of 20 under 0.05 | miss (smaller) |
| W4 | decode3 per symbol 8B within 5% of 1B | 1.016 | right |
| I1 | idle 80 s drops in at least 5 of 6; 5 s and 10 s in at most 2 of 6 | 80 s 6 of 6; 5 s 1 of 6; 10 s 4 of 6 | half (10 s missed) |
| I2 | drops show P5/P8 during the sleep, others P0 throughout | all 20 drops, all 10 others | right |
| I3 | back to 0.95 within 0.5-3 s | 577-729 ms | right |

Tally: 6 right, 2 half, 2 misses, 2 not testable. Wrong assumption (L1, L2, I1): that the drop follows from the
length of the idle period; it follows from the load over about 2.6-3.2 s, and an idle GPU does not always count as
idle to the driver (hypothesis: other GPU clients).

## Kernels v4, round 3: where decode3's time goes at B = 256 (written 2026-11-04 after round 2's bench, before round 3's run; committed on their own)

Round 2's bench (`results/gpu_v4/bench2.json`): at B = 64 the padded tile gives 0.69-0.71 of decode3's time and
decode5_16r 0.63-0.64; at B = 256 no candidate gains more than 10% (IQ4_XS) and Q8_0 gains nothing, although round
1's sweep showed time growing as residency falls below 12 work-groups. Hypothesis: at B = 256, with 12 or more
work-groups resident, another resource saturates, the window-table reads (32 lanes gathering from different
addresses). Diagnostic kernels (`gpu_kernels.py` diag_*, outputs not the decode): diag_notile (decode3's decode, no
tile, no write-out, a checksum per block), diag_notable (as diag_notile, codes read at the stream's mean length,
no table read), diag_norefill (as diag_notile, the bit buffer never refilled from memory), diag_nothing (neither).
Bench `gpu_v5_bench.py --variants ...`, q streams of at least 16 M symbols, B = 256, Llama-3.2-1B and Llama-3.1-8B
Q8_0 and IQ4_XS, five rounds.

- V12. diag_notile / decode3 in 0.75-1.00 (the tile and its write-out are a small part at B = 256).
- V13. diag_notable / diag_notile in 0.30-0.70 (the table reads are the largest part).
- V14. diag_norefill / diag_notile in 0.70-1.00 (the refill reads are a smaller part).
- V15. diag_nothing / diag_notile at most 0.30.

### Uneven rows, as a code (written 2026-11-04 after the row statistics, before the coded sizes; committed on their own)

`ternary_rows.py` found rows (and columns) of very uneven zero shares, 2.6-9.1x the binomial spread (median per
tensor), and in BitNet b1.58 2B4T 19,847 rows and 11,242 columns of zeros only; one distribution per row would lower
the trit entropy by 0.039 bits per weight there and 0.008-0.016 in the others (plug-in, side information not counted).
`ternary_rowclass.py` counts every bit of a real scheme (K row classes by share of zeros, a 5-trit Huffman code per
class, class ids, tables, optional one-bit flag per row for rows of zeros only).

- RC1. BitNet 2B4T: the best K (with or without the flags) is 0.02-0.04 bits per weight under K = 1.
- RC2. The other four models: the best saving is at most 0.012 bits per weight.
- RC3. The flags alone (K = 1 with flags, against K = 1) save at least 0.01 bits per weight in BitNet 2B4T and cost
  (not save) in both Falcon models.

## Kernels v4, round 4: the stream read through local memory (written 2026-11-04 after round 3's bench, before any code of round 4; committed on their own)

Round 3 (`results/gpu_v4/bench3.json`, B = 256, ten q streams): against decode3 without its tile (diag_notile),
taking out the stream reads leaves 0.14-0.27 of the time, taking out the table 0.28-0.71, both 0.07-0.14: the
per-work-item stream reads are the largest cost. Each work-item reads its own block's 32-bit words, and blocks are
about 120-250 bytes apart in the stream, so a warp's 32 loads touch 32 sectors. decode6_<CH>: at every chunk of CH
symbols the work-group first copies each of its 64 blocks' next K words (K = CH / 2) into local memory with
consecutive work-items reading consecutive words of one block (coalesced), then each work-item decodes from local
memory (a global read only if a chunk needs more than K words). CH = 32 (K = 16) and CH = 16 (K = 8). Same bench as
round 2 (`gpu_v5_bench.py`), same files.

- V16. decode6_32 / decode3 in 0.45-0.80 on q streams of at least 16 M symbols at B = 256, Q8_0 and IQ4_XS.
- V17. decode6_32 / decode5_16r in at most 0.95 at B = 64 (the best of round 2 there).
- V18. Every output equal to decode3's; the tests pass on pocl and on the GTX 1050 Ti; mutants of the staging (wrong
  word of the block; staged words used past K) caught.

### Check of S1-S7, 2026-11-04 (`results/llamacpp_gqz_stream/`; `RESULTS.md` section 25)

| | prediction | measured | verdict |
|---|---|---|---|
| S1 | 10 of 10 restore with the original sha256 | 10 of 10, two runs | right |
| S2 | logits byte-identical, five formats | identical, five formats, two runs | right |
| S3 | peak RSS at most 1.05x the .gguf without mmap | first run 1.43x and 1.57x (the container's pages resident) | miss |
| S4 | decode 120-260 MB/s | first run's times taken with another of our jobs running | not usable |
| S5 | each of four slice mutants caught | all four; every file differs (one by an error) | right |
| S6 | one pass at most 1.05x; section 21's path above it by the restored size | 1.010x, 1.005x; section 21's path 1.000x | half |
| S7 | 180-400 MB/s, at most 1.05x section 21's path's time | 196-205 and 336-338 MB/s; 0.93-1.01x | right |

Tally: 4 right, 1 half, 1 miss, 1 not usable. Wrong assumptions: that the container's mapped pages would not count
(S3), and that section 21's excess was the restored copy (S6).

### Check of V1-V18, 2026-11-04 (`results/gpu_v4/table.txt`, `table_rounds2-4.txt`; `RESULTS.md` section 23)

| | prediction | measured | verdict |
|---|---|---|---|
| V1 | 6 resident within 1.3x of 12; 2 to 12 falls less than 3x | 1.68x; 3.64x (1B Q8_0) | miss: largely latency-bound |
| V2 | decode4p / decode3 0.55-0.85 (B = 256) | 0.99-1.05 (1B, round 1) | miss |
| V3 | decode4s / decode4p 0.60-0.95 | about 1.9-2.4 | miss (occupancy lost) |
| V4 | decode4i / decode4p 0.85-1.10 | about 1.35-1.7 | miss |
| V5 | fastest candidate 1.4-2.5x decode3 (B = 256) | none faster | miss |
| V6 | outputs equal; tests pass; v4 mutants caught except a barrier one | equal; 200 pass; 40 of 42, two barrier mutants | right |
| V7 | decode5_32 / decode3 0.65-0.90, B = 256 and 64 | B = 64 0.70-0.71; B = 256 0.90-1.06 | half |
| V8 | decode5_16 within 0.05 of decode5_32 | 1.08-1.41 against 0.90-1.06 at B = 256 | miss |
| V9 | decode5_16r no spills, faster than decode5_16, 0.50-0.85 of decode3 | no spills; faster and 0.63 at B = 64, slower and 1.07-1.51 at B = 256 | half |
| V10 | outputs equal; tests pass on pocl and GPU | equal; 300 pass on both | right |
| V11 | free memory at least 0.5 GiB | 0.20 GiB (rates normal, no paging) | miss |
| V12 | diag_notile / decode3 0.75-1.00 | 0.66-1.10 | half |
| V13 | diag_notable / diag_notile 0.30-0.70 | 0.28-0.71 | half |
| V14 | diag_norefill / diag_notile 0.70-1.00 | 0.14-0.27 | miss: the stream reads are the largest part |
| V15 | diag_nothing / diag_notile at most 0.30 | 0.07-0.14 | right |
| V16 | decode6_32 / decode3 0.45-0.80 (B = 256) | 0.94-0.98 | miss |
| V17 | decode6_32 / decode5_16r at most 0.95 (B = 64) | about 1.41 | miss |
| V18 | outputs equal; tests pass; staging mutants caught | equal; 364 pass on the GPU; 44 of 46 mutants caught, both staging mutants | right |

Wrong assumptions, in order: that throughput (bank conflicts, table gathers) limited decode3 (round 1 showed
latency); that more resident groups would keep helping (round 2: not beyond 12 at B = 256); that the table reads
dominate (round 3: the stream reads do); that staging those reads through local memory would hide them (round 4:
the copy's latency is exposed between barriers).

### Check of TT1-TT6 and RC1-RC3, 2026-11-04 (`results/ternary2/table.txt`, `rowclass_*.json`; `RESULTS.md` section 24)

| | prediction | measured | verdict |
|---|---|---|---|
| TT1 | zeros: converted 0.28-0.36, trained from scratch 0.33-0.45 | 0.297, 0.357; 0.366, 0.422, 0.411 | right |
| TT2 | every model 1.56-1.60 bits per weight (index every 256 groups) | 1.5579 (BitNet 2B4T), others 1.5752-1.5909 | miss for BitNet 2B4T |
| TT3 | 5-trit groups gain at most 0.01 bits per weight | 0.0005-0.0025; BitNet 2B4T 0.0129 | miss for BitNet 2B4T |
| TT4 | groups differ by less than 0.03; within-group spread at least as large | group means 1.5730 and 1.5893 (0.016); spread among the trained 0.028 | right |
| TT5 | the new GGUF containers restore byte for byte at B = 64 and 256 | 4 of 4 | right |
| TT6 | the most-zero tensor type is attn_q or attn_k in every model | yes in the three trained from scratch; attn_v in both converted | miss for the converted models |
| RC1 | BitNet 2B4T saves 0.02-0.04 bits per weight | 0.0241 | right |
| RC2 | the others save at most 0.012 | 0.0041-0.0072 | right |
| RC3 | flags alone save at least 0.01 in BitNet 2B4T, cost in both Falcon models | 0.0186; +0.0003 and +0.0004 | right |

Tally: 6 right, 3 misses. BitNet 2B4T, with its rows and columns of zeros, is the exception in TT2 and TT3; TT6
assumed the converted models would keep the trained models' pattern, and they do not.

## GQZ2 in one pass with the model on the GPU (written 2026-11-04 before the run; committed on their own)

Section 25 measured the one-pass reader on a CPU build only. With the weights offloaded to the GPU, section 21's path
keeps the whole restored file in a memory file (host RAM) while the tensors are copied to the device; the one-pass
reader decodes each tensor into one staging buffer the size of the tensor. Desktop (Ryzen 3 1300X, GTX 1050 Ti 4 GiB,
WSL2), our llama.cpp clone b11727 + `llamacpp_gqz/gqz_stream.patch`, CUDA 12.6 build for sm_61; Llama-3.2-1B Q4_K_M
and Q8_0 (B = 256), `-ngl 99`, one chunk of 512 of C1p (as section 25), one run each of: .gguf with mmap, .gguf with
`--load-mode none`, .gqz one pass, .gqz with LLAMA_GQZ_FULL=1.

- G1. Logit files of the .gqz (one pass) and the .gguf byte-identical on the GPU, both files.
- G2. Peak host RSS of the one-pass run at most 1.10x the .gguf run with `--load-mode none`; the LLAMA_GQZ_FULL=1
  run's at least that plus 0.9 of the restored file's size.
- G3. Every run's perplexity value identical across the four ways of loading the same model.

Result, added 2026-11-04 (`RESULTS.md` section 26). G1 held. G2 first part missed in the first run (1.30x on Q8_0; Q4_K_M
did not run, wrong container path) and held after the slice upload (1.024-1.025x); G2 second part missed in both runs
(0.34 and 0.55 of the restored file, against at least 0.9). G3 held.

## Kernels v4, round 5: the next stream word requested one refill ahead (written 2026-11-04 after the code and its pocl tests, before any GPU run; committed on their own)

Round 4 (`RESULTS.md` section 23): the best at B = 256 is about 1.1x decode3, with the stream reads the largest cost
(round 3). decode7_<CH> (`gpu_kernels.py`): decode5's chunks, with a register double buffer: at each refill the word
already loaded is used and the following one requested, so a load's latency overlaps the symbols decoded until the next
refill. It reads one word past what decode3 reads (the stream buffer is padded). CH = 64, 32 and 16 (32 registers). Same
bench and files as round 4 (`gpu_v5_bench.py`), GTX 1050 Ti. The kernels were written before these predictions; no
timing of them exists yet.

- V19. decode7_32 / decode3 in 0.70-0.95 on q streams of at least 16 M symbols at B = 256, Q8_0 and IQ4_XS.
- V20. decode7_16r / decode5_16r at most 0.95 at B = 64 (the best of round 2 there).
- V21. Every output equal to decode3's; the tests pass on the GTX 1050 Ti; the mutant "the prefetched word not advanced"
  caught there.

Result, added 2026-11-04 (`RESULTS.md` section 27). V19 held (0.739-0.914). V20 held (0.844-0.849). V21 held.

## A product over ternary weights decoded while multiplying (written 2026-11-04 before any timing; committed on their own)

Until now a .gqz is decoded once, at load, so RAM holds TQ2_0. The question is what the zero mask + sign stream of section 7
costs when a CPU reads it during the product. `ternary_dot/ternary_dot.cpp`: one matrix-vector product over real tensors
(the largest TQ2_0 tensor, ffn_down, and attn_q, of bitnet_b1_58-large and BitNet 2B4T), against a Q8_K vector of Gaussian
values. tq2_ggml and tq1_ggml are ggml's own kernels at llama.cpp b11727; mask_scalar walks the mask's set bits;
mask_avx2_lut and mask_avx2_pdep do 32 weights at a time, expanding the signs by a 64 KiB table or by pdep. Dev box
(i5-3470T: no AVX2, so ggml's generic kernels) and desktop (Ryzen 3 1300X: AVX2, and pdep is known to be slow on this
family). 1 and 4 threads, medians of 7 rounds, time A / time B on the same tensor. The sizes are already known from the check
run (TQ1_0 1.6875; mask 1.50-1.66 bits per weight with each distinct d stored once) and are not predicted.

- D1. Desktop, 1 thread: mask_avx2_lut / tq2_ggml in 1.1-1.6.
- D2. Desktop, 1 thread: tq1_ggml / tq2_ggml in 1.5-3.0.
- D3. Desktop, 1 thread: mask_avx2_lut / tq1_ggml in 0.5-0.9.
- D4. Dev box, 1 thread: mask_scalar / tq2_ggml in 1.0-2.0, tq1_ggml / tq2_ggml in 1.5-3.0.
- D5. Desktop: mask_avx2_pdep / mask_avx2_lut at least 1.3.
- D6. Each of these ratios at 4 threads within 15% of its value at 1 thread.
- D7. Every kernel equals the scalar product of the trits on every row; mutants of the sign offset, a dropped mask bit (AVX2)
  are caught.

Result, added 2026-11-04 (`RESULTS.md` section 28, second run). D1 missed (6.68-7.29). D2 held (2.00-2.11). D3 missed (3.33-3.49). D4 half: mask_scalar / tq2_ggml 12.9-17.5
missed, tq1_ggml / tq2_ggml 2.07-2.14 held. D5 held (2.97-3.74). D6 missed (for example 6.99 at 1 thread, 3.95 at 4). D7 held.


## F16 and BF16 in the container; decode7 as the GPU default (written 2026-11-04 before any run on a real file; committed on their own)

`gguf_pack.py` now codes F16 and BF16 tensors: one 8-bit field coded (BF16 exponent; F16 exponent and its three low mantissa bits), the
other (sign and seven high mantissa bits) raw unless coding shrinks it; a tensor that would not shrink stays a raw chunk. Tested on
synthetic files only so far. Files: BitNet 2B4T TQ2_0 (one F16 tensor, 55% of the file; `.gqz` at B = 256 was 88.61%, zstd -3 76.32%), and
`model-bf16.gguf` of `mixed-precision-quantization` (Llama-3.2-1B, 197 BF16 tensors). The estimate for 2B4T comes from the entropies of
section 24; here it is 847.0 MB plus the F16 index, about 1.4 MB at B = 256 and 5.3 MB at B = 64.

Note added 2026-11-05: that file is Qwen3-0.6B (`general.architecture` qwen3, 596.05 M parameters, 28 layers; `results/llamacpp_gqz_decode/model-bf16_gpu_r1.log`), not Llama-3.2-1B. The label was mine and wrong; no number changes. L11's "Llama-3.2-1B files and BF16" reads the same way.

- F1. BitNet 2B4T: B = 256 in 70.3-70.8% of the file, B = 64 in 71.0-71.5%.
- F2. `model-bf16.gguf`: B = 256 in 66.0-67.5% of the file; zstd -3 of the file in 72-80%, so at least 4.5 points above the container.
- F3. Every container restored byte for byte by `gguf_pack.py unpack`, by `llama-gqz-unpack` and by the GPU decoder (v3 and v5).
- F4. Logits of the `.gqz` (B = 256) and the `.gguf` byte-identical in llama.cpp on the dev box's CPU, both files.
- F5. Peak RSS of the `.gqz` in one pass at most 1.05x the `.gguf` with `--load-mode none`, both files, one chunk.
- F6. `llama-gqz-unpack`, dev box, 4 threads: BitNet 2B4T at 55-110 MB/s of GGUF bytes (the TQ2_0 file of section 25 was 52; the F16 half has
  short codes and raw bytes), `model-bf16.gguf` at 80-200 MB/s.
- F7. Mutants of the C++ reassembly (F16 low bits, BF16 exponent shift, the 8-bit raw path, the alphabet of m) change the restored bytes.

Then the GPU default. `gpu_decode.py --kernels 5` picks decode7_16r when B <= 64 and decode7_64 otherwise (section 27's best on each, except
IQ4_XS at B = 256, where decode7_32 won some streams). GTX 1050 Ti, whole restores of `bitnet-2b4t` and `model-bf16` and of the five files of
section 10, B = 64 and 256, v3 and v5 alternating, three rounds, medians of kernel time (time v5 / time v3 on the same container).

- R1. Decode kernels only, B = 256, the four Llama-3.2-1B quantized files: 0.75-0.95.
- R2. Decode kernels only, B = 64, same files: 0.50-0.75.
- R3. TQ2_0 (never timed with decode7; about 8 bits per symbol, as Q8_0): decode kernels 0.75-0.95 at B = 256, 0.50-0.80 at B = 64.
- R4. All kernels (index, decode, repack, map): the ratio at most 0.05 above the decode-only ratio of R1-R2 on at least 8 of the 10 Llama-3.2-1B
  and bitnet-large containers, since decoding took most of the kernel time in the runs I recall (not checked before writing this).
- R5. The F16/BF16 q streams (about 2.65 bits per symbol, the shortest codes tried so far): v5 / v3 decode kernels in 0.70-1.00, and decode3 at
  least its Q8_0 rate in symbols/s (6 G symbols/s at B = 256), since a word read holds more symbols.
- R6. The 2B4T restore fits in the GPU's 4 GiB (three 16-bit arrays of 328 M values, about 2 GB, plus the inputs).
- R7. The tests pass on the GTX 1050 Ti and pocl; the new mutants (rule swapped, f16 and bf16 repack) are caught on both.

Added 2026-11-04 after R1-R7 ran, before this bench: on `model-bf16` at B = 256 decode7_64 / decode3 was 1.087 on decode kernels (R5 expected at most 1.00). These q streams average 2.66 bits per symbol, against about 7.4 for Q8_0.

- R8. On the F16 and BF16 q streams at B = 256 (at least 16 M symbols; `gpu_v5_bench.py`, clock probed on every row, medians of five rounds), decode7_32 or decode7_16r is at least 5% faster than decode7_64, and the fastest of the three is at most 0.95 of decode3's time.

Result of R8, added 2026-11-04: held. decode7_32 / decode3 0.669 on BF16's largest stream, 0.660 on the F16 stream; decode7_64 0.870, 0.868; decode7_16r 0.902, 0.909. Note decode7_64 / decode3 was 1.087 over the whole BF16 restore and 0.87 here, a gap not located.

Rule changed on this result, before the second restore: at B > 64, decode7_32 when the stream's mean code is under 5 bits, decode7_64 otherwise (5 is a choice between IQ4_XS, about 3.9, where decode7_32 won some streams, and Q8_0, about 7.4; no stream near 5 was timed). Second run of the restores, as R1-R7 but only B = 256:

- R9. Decode kernels, v5 / v3: `model-bf16` 0.75-0.95, 2B4T 0.60-0.80, Q4_K_M and IQ4_XS 0.70-0.90; Q8_0, Q6_K and bitnet-large within 0.05 of the first run (rule unchanged for their q streams).
- R10. Every restore identical to the recorded sha256; the tests pass; the two mutants of the rule are caught.

Result of F1-F7 and R1-R7, R9-R10, added 2026-11-04 (`RESULTS.md` section 29). F1 held (70.65, 71.36). F2 held (66.72; zstd -3 77.93). F3, F4 held. F5 held (1.012, 1.004). F6 missed upward (136-139, 330-418 MB/s). F7 held (5 of 5). R1 missed narrowly (0.747-0.871). R2 held (0.564-0.684). R3 held (0.781, 0.647). R4 missed (4 of 10). R5 half (1.087 on BF16; decode3 6.76 G symbols/s held). R6 held (2,715 MiB). R7 held. R9 missed for BF16 (0.727), 2B4T (0.824), bitnet-large (0.636 against 0.781); held for Q4_K_M, IQ4_XS, Q8_0, Q6_K. R10 held.

## GQZ2 tensors decoded by GPU kernels inside llama.cpp (written 2026-11-04 after a CPU build, before any CUDA compile or run; committed on their own)

With the model on the GPU the loader's coded tensors now go to `ggml/src/ggml-cuda/gqz-decode.cu`: the streams, index fields and tables uploaded, decode7 chosen as in `gpu_decode.py` v5, repack written straight into the tensor's device memory. `LLAMA_GQZ_NOGPU=1` keeps the CPU path. `LLAMA_GQZ_GPU_CHECK=1` reads each tensor back and compares it with the CPU decoder. Desktop, GTX 1050 Ti, B = 256, one 512-token chunk, -ngl 99. Section 26 for Q8_0: `.gguf` without mmap 2.65 s elapsed, `.gqz` on the CPU 7.19 s, 4.68 s of it decoding. Three rounds, medians.

- L1. Logits identical to the `.gguf` and every tensor equal to the CPU decoder, on Q8_0, Q6_K, Q4_K_M, IQ4_XS, bitnet-large, BitNet 2B4T, BF16.
- L2. Time in the loader's GPU path (uploads + kernels + allocations), Q8_0: at most 1.5 s, at most 0.33 of the CPU decode's time.
- L3. Elapsed of the whole run, `.gqz` GPU / `.gguf` without mmap: at most 1.3 on each file; `.gqz` GPU / `.gqz` CPU: at most 0.7 on each file.
- L4. Uploads take more than the kernels on each file (host to GPU over PCIe, about 1 GB for 0.1-0.3 s of kernels).
- L5. Peak host RSS, `.gqz` GPU / `.gguf` without mmap: at most 1.05 on each file.
- L6. All coded tensors decoded on the GPU, none falling back, within the 4 GiB, on each file, including 2B4T's 656 MB embedding.
- L7. Mutants caught with the check on: the code tables' first code, the tail flag, the map of FP16 values, the type dispatch, the stream padding. The short-code rule changes speed only, so its mutant must leave the output equal. A forced "oom" falls back to the CPU and logits stay identical.

Result of the first run, added 2026-11-04 (`results/llamacpp_gqz_decode/run1_device_tensors_only/`). L1 held. L2 held (1,028 ms, 0.21 of 4,806). L3 missed: `.gqz` GPU / `.gguf` 1.53-1.84 on the Llama-3.2-1B quantized files apart from Q6_K's 0.81, which the `.gguf`'s own bimodal time produced, 1.55 on BF16, 1.31 and 1.93 on the ternary files; `.gqz` GPU / `.gqz` CPU 0.40-0.67, but 1.01-1.06 on the ternary files. L4 held on the five files with tensors on the GPU. L5 missed (1.065-1.154). L6 missed: all device tensors decoded with no fallback, but `token_embd` and every TQ2_0 tensor live in host buffers (ggml's CUDA backend does not take TQ2_0), so bitnet-large and 2B4T did not use the path at all, against what I assumed. L7: first code, FP16 map, dispatch caught; tail flag and stream padding survived. No coded stream of Q4_K_M at B = 256 has a short last block. The padding is a margin against reads past the allocation, and those do not fault or change the output here.

Second design, before its first run: a tensor in a host buffer is decoded on the device and copied back, and scratch memory is reused between tensors and freed after the last. Same runs, five rounds; the `.gguf`'s elapsed was bimodal (2.3 or 5.3 s), so its lowest and median are both reported.

- L8. All coded tensors on the GPU, no fallback, on all seven files; logits identical; every tensor equal to the CPU decoder.
- L9. Time in all of decoding at load: Q8_0 at most 1.3 s (was 1.86); bitnet-large at most 0.6 s (was 2.37); 2B4T at most 2.0 s (was 7.83); BF16 at most 1.3 s (was 1.54).
- L10. Elapsed, `.gqz` GPU / `.gqz` CPU at most 0.75 on every file, including the ternary ones.
- L11. Elapsed, `.gqz` GPU / lowest `.gguf` at most 1.5 on the Llama-3.2-1B files and BF16.
- L12. Peak host RSS, `.gqz` GPU / `.gguf` without mmap at most 1.2 on every file (first run up to 1.154, and copying back keeps no second host copy).
- L13. On Q4_K_M at B = 1000, a container with short last blocks, the check passes; the tail-flag, first-code, FP16-map, dispatch, copy-back and scratch mutants are caught; the padding and rule mutants survive with equal output; a forced "oom" falls back with identical logits.

Note on L13, added 2026-11-04 before the mutants ran: the dev box's memory-pressure guard stopped the pack of Q4_K_M at B = 1000, and it was not restarted. `gguf_pack.py` used about 131 M symbols per encoding step at that B; the step is now capped (`MAX_STEP`). The mutants run instead on two existing containers at B = 256: Q4_K_M, and bitnet-large, whose 5-trit groups leave short last blocks. The check and the mutants' expected outcomes in L13 are otherwise unchanged. Results of L8-L12, from the run before this note: L8 held; L9 held (793, 400, 1,295, 610 ms); L10 held (0.38-0.71); L11 held (1.19-1.36); L12 held (1.002-1.143).

Result of L13, added 2026-11-04 (`results/llamacpp_gqz_decode/run_mutants.log`, `RESULTS.md` section 30). Held on the two containers of the note above: the check passes, the six named mutants are caught, padding and rule survive with equal output, forced "oom" falls back with identical logits.

## decode7 and the 16-bit types on the Intel HD Graphics 500 (written 2026-11-04 before any run there; committed on their own)

`gpu_decode.py` now defaults to v5 on OpenCL too, and decode7 has only run on the GTX 1050 Ti and pocl. Section 17's Intel box (Celeron J3455, HD 500, NEO 24.35, about 1 GB free, so the bitnet-large containers only), v3 and v5, three rounds, medians of kernel time, plus the tests of v3 and v5 on all eight types.

- I4. The tests of v3 and v5 pass; restores of bitnet-large at B = 64 and 256 equal the recorded sha256.
- I5. Decode kernels v5 / v3 at most 1.0 at B = 64 and within 0.8-1.2 at B = 256. Section 17 found this GPU behaves differently from the GTX 1050 Ti, so decode7's chain latency gain may not carry over; a ratio over 1 keeps the default in question for Intel.

Result, added 2026-11-04 (`RESULTS.md` section 29). I4 held (71 tests, 12 of 12 restores). I5 held (0.607, 0.882).

## Weights decoded during inference in llama.cpp, stage 1 (written 2026-11-05 before any code of it ran; committed on their own)

`LLAMACPP_LIVE_PLAN.md`. GTX 1050 Ti, Qwen3-0.6B: `model-bf16.gguf` (28 layers; model buffers 1,137 MiB on the GPU, of which the output matrix 297 MiB, so layers about 840 MiB, section 30's logs) and an F16 file quantized from it, B = 256. `live 1` = `LLAMA_GQZ_LIVE=1`, `resident` = the `.gguf` without mmap. Eval time = elapsed after the load ends, from the log's timestamps. The estimates use section 29's 66.72% of the file and section 30's 262 ms of kernels for the whole BF16 file (so about 190 ms for the layers).

- M1. `live 1` and `live 2` logits equal the `.gguf`'s, by `cmp`, at batch 512 and at batch 1, on both files.
- M2. Each live tensor decoded by the live path equals the CPU decoder's bytes (`LLAMA_GQZ_GPU_CHECK=1`), on both files.
- M3. BF16, sum of the model's device memory in `live 1` (resident tensors + store + slot + scratch), by the loader's log: at most 0.85 of 1,137 MiB (estimate 297 + 560 + 30 + 12 = about 900 MiB, 0.79). Peak `memory.used` by `nvidia-smi` lower than `resident` by at least 150 MiB.
- M4. `live 2` needs more device memory than `resident`, on BF16 (slot 297 MiB + scratch about 594 MiB + store about 760 MiB). So the output matrix is not worth it on this model.
- M5. BF16, batch 512: eval time `live 1` / `resident` within 1.05-1.40.
- M6. BF16, batch 1: time per token `live 1` / `resident` within 4-15; added time per token 150-300 ms. So at batch 1 this path is too slow to be the end of the road, and idx8's fused kernel is what must fix it.
- M7. The F16 file: size within 2 points of BF16's 66.72% (the exponent field has the same entropy to within 0.01 bits, `results/ternary2/f16_split.txt`, on other tensors for F16), M5 and M6's ranges also hold.
- M8. Mutants, each with the check off where it would hide them. Slot never decoded, layer number off by one, residency marked without decoding: logits differ. A second layer read by a node with the abort in place: abort, not wrong logits. Decoding on the default stream instead of the node's: may survive (a race, not a certainty), recorded either way.

Note added 2026-11-05 after the first run (`results/llamacpp_live/run_live.log`), before the second: `LLAMA_GQZ_LIVE=2` did nothing, because a tied output matrix is named `token_embd.weight`, so M4 is unmeasured; the flag is fixed. Peak `memory.used` of the whole run was above `resident` at batch 1 (1,971-2,397 MiB against 1,487), and steady memory only 158 MiB lower (1,329 against 1,487), since the store's last 64 MiB block is partly empty and the output matrix and embedding need up to about 890 MiB of scratch while decoded on the GPU at load. Second design: with live on, a tensor over 64 MiB not kept coded is decoded on the CPU, and the store's blocks are 16 MiB.

- M9. Batch 1, BF16: peak `memory.used` of the whole run lower than `resident`'s by at least 100 MiB (was higher); while busy, lower by at least 195 MiB (was 158; estimate 1,137 - 297 - 30 - 12 - 577 = 221, less up to 16 of block). Elapsed of a run at batch 512 grows by at most 2.5 s (two 297 MiB tensors on the CPU, section 30's 3.19 s for the file, so about 1.7 s).
- M4 stands as written, on the fixed flag.

## Weights decoded during inference in llama.cpp, stage 2: the idx8 kernels (written 2026-11-05 before any of this code ran or compiled; committed on their own)

`LLAMACPP_LIVE_PLAN.md`. `model-idx8.gguf` of `mixed-precision-quantization` (Qwen3-0.6B, 0.6773 of BF16, block 64). `LLAMA_GQZ_LIVE=1` on an idx8 file decodes each layer into the slot with decode_idx8_v4s3 (256 threads); with `LLAMA_IDX8_FUSED=1` also a product by one vector goes through fused_mmvf_idx8, new here: fused_moe_idx8_v4 over F32 activations and output, at most 256 threads because 512 would not fit a Pascal GPU's shared memory. Reference: BF16 resident (`.gguf`), as stage 1. Run on the same 1050 Ti with the same text.

- N1. Slot decode: logits at batch 512 and at batch 1 equal the BF16 `.gguf`'s, by `cmp`; each tensor equals the CPU decoder (`LLAMA_GQZ_GPU_CHECK=1`).
- N2. Fused at batch 1: logits not byte-equal (the kernel sums in another order than llama.cpp's mul_mat_vec), mean KLD against the `.gguf` at most 1e-5; slot decode still used for prompts above batch 1, whose logits stay equal.
- N3. Slot decode, one pass over the layers, batch 1, timed: 40-110 ms (stage 1's GQZ2 path: see section 31). So 1.1-3x faster than GQZ2's, since one kernel writes the BF16 directly and the 1050 Ti decodes idx8 v4 at about 1.45x DF11 (idx8-kernels README Result 18).
- N4. Fused at batch 1, time per token / BF16 resident: 1.1-2.5 (1.12 on an A40, 0.88 on an L40S under torch, against a BF16 path with CUDA graphs; here a Pascal GPU, 256 threads, no graphs). This is the number that decides whether on-the-fly is usable at batch 1.
- N5. Fused at batch 1, at most 2x slower than the slot decode's per-token time is not expected; time per token fused / slot at most 0.6.
- N6. Steady device memory while busy, batch 1, against the `.gguf`: lower by at least 200 MiB (store about 0.6773 x 840 = 569 MiB, slot 30, no scratch), the same order as GQZ2's.
- N7. Mutants: fused kernel with the sign of the weights flipped: KLD large; x read at a wrong offset: KLD large; multi_lut symbol count off: the check catches it; fused kernel's rows offset by one block: KLD large.

## Weights decoded during inference in llama.cpp, stage 3: overflow to the CPU (written 2026-11-05 before any run; committed on their own)

The author asked for the cost to be proportional when llama.cpp puts part of the model on the CPU. `-ngl` 99, 21, 14, 7 and 0 at batch 1, 128 tokens, Qwen3-0.6B, desktop (Ryzen 3 1300X, 4 threads; GTX 1050 Ti): `.gguf` BF16 resident, idx8 slot, idx8 fused. A CPU layer of an idx8 file is decoded at load, on the CPU, and runs as the `.gguf`'s.

- P1. At each `-ngl`, time per token idx8 fused less `.gguf` is proportional to the layers on the GPU, within 40% of (extra at `-ngl` 99) x layers / 28. Same for idx8 slot. Added cost is the GPU layers' decoding, nothing else.
- P2. `-ngl` 0: idx8 fused and slot / `.gguf` within 0.95-1.05, since nothing is live; logits equal the `.gguf`'s at `-ngl` 0.
- P3. Device memory while busy falls with `-ngl` on each path, and idx8 is below `.gguf` by about 0.32 x the layers' bytes on the GPU, within 60 MiB.
- P4. Slot logits equal the `.gguf`'s at `-ngl` 14. A large gap against P1 goes to `LLAMACPP_MARGINS.md`.

Results of stage 1, added 2026-11-05 (`RESULTS.md` section 31). M1 held at batch 512 and 1 for `live 1`; `live 2` compared at batch 512 after its fix. M2 held (198 and 197 tensors, none differing). M3: the sum by the log held (916 MiB, 0.806); the peak missed in the first design (higher than `resident`) and held in the second (158 MiB lower). M4 held (1,669 MiB by the log, 3,063 against 2,437 while busy). M5 held (1.08-1.15). M6: the ratio held (6.57-6.96), the added time missed low (about 110 ms per token, not 150-300: section 30's 262 ms was the whole file at another clock). M7 held (66.73%). M8 held, and the default-stream mutant, which might have survived, was caught; a mutant not predicted, no look-ahead, survived. M9: peak held (158 lower), while busy missed (158 lower, at least 195 predicted; about 69 MiB not located), elapsed held (+1.2 s).

Results of stage 2. N1 held. N2 held (KLD below 0.000005). N3 held (56.3 ms, 2.15x faster than GQZ2's 121.3). N4 held (1.62). N5 held (0.56). N6 missed (170 MiB lower, at least 200 predicted). N7 held.

Results of stage 3 (`run5/`). The prediction said "layers on the GPU", which are `-ngl` less one (the output layer counts). P1 on medians: slot held (29.1, 11.0, 9.9 against 26.6, 17.3, 8.0, within 40%); fused held at 21 and 14 (6.6, 3.6 against 8.6, 5.6) and missed low at 7 (0.1 against 2.6, cheaper than predicted). P2: logits held; the times missed on medians (0.86-0.88, because the `.gguf`'s rounds spread over 5.25-8.68 s) and held on minima (1.00). P3 missed: 170, 106-132, 58-76, 18 MiB below the `.gguf` against 269, 192, 125, 58 within 60 (the 30 MiB slot was left out, and about 69 MiB are not located). P4 held.

## The whole of real generation, prompt to output (written 2026-11-05 before the profiler existed; committed on their own)

The author asked to look at each step from the prompt to the output, with variations, to find where speed can be gained now that the codes are near entropy, and to check idx8 being below 1.0x at batch 512 (section 31). New: `tools/gqz-prof` (tokenize, decode the prompt, greedy generation, timers), host timers in `llama_context::decode` and `ggml_backend_sched_compute_splits`, and `GGML_CUDA_PROF=1`, which waits after each node and adds up its time by operation and path. Qwen3-0.6B, GTX 1050 Ti: `.gguf` BF16, GQZ2 per layer, idx8 per layer, idx8 fused. Section 31 ran `llama-perplexity`, which asks for the logits of every token; generation asks for the last one.

- Q1. Greedy generation of 128 tokens: identical tokens for the `.gguf`, GQZ2 and idx8 per layer; idx8 fused identical in at least 126 of 128. `llama-completion` at temperature 0 gives the same text as `gqz-prof`.
- Q2. Time per generated token, against the `.gguf`: fused 1.3-2.0, idx8 per layer 2.3-3.5, GQZ2 per layer 5-9 (section 31's 1.62, 2.89, 6.96).
- Q3. Host phases during generation: waiting for the GPU at least 80% of the time of a token; graph build at most 1% (the graph is reused); inputs and logits each at most 5%; sampling (argmax over 151,936 values) at most 1 ms per token.
- Q4. GPU nodes at batch 1, `.gguf`, with a wait after each node: MUL_MAT at least 70% of node time; the output matrix (155.6 M of the 596 M weights) the largest node, at least 25%. The wait after each node adds at most 50% to the total.
- Q5. idx8 below 1.0x at batch 512 was noise: with 15 rounds per path in turn, last token's logits only, median idx8 per layer / `.gguf` within 1.02-1.15, with the rounds' spreads not overlapping after the first pass of each process is dropped. The same test with all logits, as `llama-perplexity`: within 0.98-1.10.
- Q6. A prompt of 512 tokens with last-token logits takes at most 0.5 of the time with all logits, since those download about 311 MB and multiply by the output matrix 512 times.
- Q7. Across prompt lengths 32, 128, 512, 2,048 and `n_ubatch` 32, 128, 512, the best `n_ubatch` for time per prompt token is 512 on the `.gguf`, and the cost of decoding per layer falls as a share as `n_ubatch` grows.

Anything found goes to `LLAMACPP_MARGINS.md` with its measured size.

Results of Q1-Q7, added 2026-11-05 (`results/generation/table.txt`, `run_gen.log`). Q1 held, and more: 128 of 128 tokens equal on every path including fused; `llama-completion` gives the same text on the `.gguf` and on fused, and the same as `gqz-prof`. Q2 held (fused 1.64, idx8 per layer 2.92, GQZ2 per layer 5.75). Q3 held (waiting 86% of a token, 19.1 of 22.1 ms; build 5 us; inputs 7 us; logits queue 13 us; argmax about 0.12 ms); split copies 0.68 ms were not foreseen. Q4: MUL_MAT 71% held; the output matrix was not the largest as measured (15%, behind the fused gate and up at 17.5%), and it is the largest once the wait is taken off (about 27%, estimate); the wait added 78%, not at most 50%. Q5 held: 1.098 and 1.073 after the first pass, and 1.098 and 1.072 on the first; last-token spreads overlap slightly (381-390 ms), quartiles do not. **idx8 below 1.0x in section 31 was noise, from a single pass per process at five rounds.** Q6 missed: 0.78 on later passes, 0.53 on the first (731 ms against 473 with all logits: the first pass costs 258 ms more, cause not located). Q7 held: 512 best on the `.gguf`; idx8 per layer / `.gguf` 1.62 at 32, 1.13 at 512.

## Where the time goes, second round (written 2026-11-05 before any of these runs; committed on their own)

From the profile: waiting for the GPU is 86% of a token, the host is not the limit, threads do not matter, and fused's gate, up and down lose llama.cpp's fusions. Knobs added: `GQZ_BENCH=1` (empty kernels and logits transfer), `LLAMA_IDX8_T`, `LLAMA_IDX8_DECODE_T`. Baselines in the same run, in turn.

- E1. An empty kernel: launched in a chain of 2,000, 5-20 us each; with a wait after each, 40-70 us (the size of the profile's wait). At about 370 kernels a token the chain costs 2-7 ms of the 21. A 607 KB logits download with a wait: at most 1 ms.
- E2. `GGML_CUDA_DISABLE_FUSION=1` on the `.gguf`: 1.02-1.25x per token, because of more kernels. So what fused loses by not fusing is bounded by that.
- E3. 512-token prompt, `.gguf`: forcing cuBLAS to BF16 instead of the F32 that this GPU picks above 128 rows: at most 1.0x, and BF16 slower than F32 by at least 1.05x (no fast BF16 instructions on Pascal, which is why llama.cpp converts). Decoding would then gain nothing from avoiding that conversion.
- E4. Fused threads: T of 64, 128, 192, 256: the best within 5% of 256, at most 1.2x between extremes. Decode threads 128, 256, 512 in the slot path: best at 256 (idx8-kernels Result 18's setting) within 5%.
- E5. The output matrix also fused (`LLAMA_GQZ_LIVE=2`, idx8): adds 8-14 ms per token, 155.6 M weights at section 31's fused speed less what the resident product costs. Device memory by the log: less than `LIVE=1` by nothing, while the slot must still hold the matrix.
- E6. `-ub` 1024 and 2048 on a 2,048-token prompt: at most 0.9x of `-ub` 512, or out of memory.

Results of E1-E6, added 2026-11-05 (`results/generation/round2/`). E1 held (chain 3-18 us, about 4-10 once warm; with a wait 50-80 us; logits 130 us). E2 held (1.07 on the `.gguf`; on fused 1.01, so its lost fusions cost at most about 1.5 ms). E3 held (BF16 1.31x F32). E4 missed: fused 64.9, 42.8, 34.7, 34.9 ms per token at T of 64, 128, 192, 256, a factor of 1.87; the excess over the `.gguf` falls about as 1/T from 64 to 192, which points at what each CUDA block pays, the tables copied to shared memory (hypothesis). Slot 128 threads 73.1, 256 60.5; 512 aborted (over 48 KiB of shared memory). E5 missed low: the output matrix fused adds 3.1 ms per token, not 8-14, so all the weights can stay coded. E6: 0.907 and 0.898, 0.9 narrowly missed at 1024.

## Third round: what each block pays, and all the weights coded (written 2026-11-05 before these runs; committed on their own)

`fused_mmvf_idx8` now loads the tables once per CUDA block and loops over tiles, like variant 5 (which was slower on an H200, Result 15, so this can fail): `LLAMA_IDX8_BLOCKS` = CUDA blocks per launch. `LLAMA_IDX8_TILES` does the same for the decode kernel, which already had tiles. `LLAMA_GQZ_LIVE=2` on idx8 with the fused kernel gives the output matrix no device memory for its decoded form until a product needs it. An F32 file of the same model is the control for what conversion costs at batch 512.

- F1. Fused, best number of blocks: at most 1.40x the `.gguf` per token (1.65 before), and at most 0.85 of the kernel with one tile per block. Tokens equal to the `.gguf`'s.
- F2. Slot, best tiles: at most 0.80 of one tile per block, at most 2.3x the `.gguf`. Logits equal (`cmp` by hash of tokens, and the check).
- F3. Output matrix fused without a slot: time per token within 1.15x of the fused path with it decoded; device memory while busy lower than the `.gguf` by at least 280 MiB (1,137 - 771 - 30 = 336, less the 69 not located), about 0.75 of the model's. An all-logits prompt still works, with logits equal: it decodes the matrix then.
- F4. F32 file, `.gguf`: 512-token prompt at most 0.85 of BF16's (conversion is at most 15% of a prompt), generation at most 1.2x BF16's (mul_mat_vec reads twice the bytes), and logits within a KLD of 1e-5.
- F5. Mutants of the tile loop: rows off by one, tiles stepped by 1 instead of the grid: logits or tokens change. Blocks limited to one per SM do not change the tokens.

Results of F1-F5, added 2026-11-05 (`results/generation/round3/table.txt`). F1 missed: best 32.2 ms per token at 48 blocks, 1.46x, 0.93 of one tile per block; 3 and 6 blocks are much slower (82.8, 46.8), and T of 128 stays slower at any number of blocks. So the tables per block are a small part; the 1/T of E4 was not what I said, and it is not located. F2 missed: best 0.98 (2 tiles), and 32 tiles 1.59x slower. F3: 1.09x held; memory 252 MiB lower, at least 280 missed (1,675 against 1,927 while busy; about 84 MiB not located); all logits work, logits equal, 197 tensors equal to the CPU decoder. F4 held: F32 prompt 0.937, generation 1.19, KLD zero to five decimals, at 3,063 MiB. So conversion costs about 6% of a prompt. F5: rows off by one and tiles from zero change the tokens; tiles stepped by one changes only the time (7.4x slower, same tokens), since it recomputes the same rows, and I had predicted it would change them. Fewer blocks do not change tokens, held.

## Fourth round: the floor (written 2026-11-05 before these runs; committed on their own)

Is llama.cpp's own product near what this GPU can do? `LLAMA_BF16_MMV=1` replaces it for a BF16 matrix by one vector with `mmv_bf16`, the fused kernel's arithmetic reading BF16 from VRAM and decoding nothing, at `LLAMA_BF16_T` threads. `LLAMA_IDX8_VARIANT=4` is the fused kernel with each thread's 64 sign and mantissa bytes loaded before the decode, as variant 4 in idx8-kernels. Same run, in turn.

- G1. `mmv_bf16` / llama.cpp's mul_mat_vec per token: within 0.90-1.10 at its best T. If below 0.90, llama.cpp's kernel has a margin that applies to every BF16 and F16 file, and goes to `LLAMACPP_MARGINS.md`.
- G2. Fused / `mmv_bf16`, both at their best: at most 1.6. That ratio is what decoding really costs, without the differences between the kernels.
- G3. Variant 4 / the current fused kernel: at most 0.97, on 12 blocks. On the A40 it was faster; on Pascal not measured.
- G4. Tokens equal to the `.gguf`'s on all of these, or differing in at most 2 of 128.

Results of G1-G4, added 2026-11-05 (`results/generation/round4/table.txt`). G1 held: floor 20.03 ms per token at T of 256, 12 blocks, 0.939 of llama.cpp's 21.33; 22.40 with one tile per block, 23.82 at 48 blocks. So llama.cpp's kernel is within 6% of the floor found here. G2 held: fused 31.89 / floor 20.03 = 1.59. G3 missed: variant 4 is 1.03x slower here. G4 held: 128 of 128 on all.

## Fifth round: without the shared-memory stage (written 2026-11-05 before these runs; committed on their own)

`LLAMA_IDX8_VARIANT=3` is the fused kernel multiplying 8 weights at a time as it decodes, as variant 3 in idx8-kernels: a thread stages 20 bytes, not 68, so 512 threads fit in a block.

- H1. Variant 3 at its best T and number of blocks / the current fused kernel at 256 and 12: at most 0.95. It was not the best on larger GPUs; there were no results on Pascal.
- H2. Tokens equal to the `.gguf`'s in at least 126 of 128.
- H3. The floor at 6, 12, 24 blocks and T of 192, 256: nothing below 19 ms per token. So the 6% stands as the size of that margin.

Results of H1-H3, added 2026-11-05 (`results/generation/round5/table.txt`). H1 held by more than expected: variant 3, T of 256, 24 blocks, 27.10 ms per token, 1.237x the `.gguf`, 0.80 of the current fused kernel (33.87 at 12 blocks); at 6 blocks 52.67. H2 held: 128 of 128 on all. H3 held: lowest floor 19.38-19.90 ms at T of 192, 24 blocks, 0.91 of llama.cpp's. Blocks per launch matter more than any other setting so far, on every kernel; why is not located (static tiles, and more blocks than fit in the SMs at once, should not help).

## Sixth round: the best point, and its checks (written 2026-11-05 before these runs; committed on their own)

- I1. A sweep of variant 3 over T of 192, 256, 384, 512, 768 and 1,024 and blocks 12, 24, 48, 96: the best at most 1.20x the `.gguf`, and not below 25.7 ms (5% under 27.10): the excess is mostly decoding work by now.
- I2. All weights coded at that point: at most 1.35x the `.gguf`; memory as F3.
- I3. Logits against the `.gguf`'s at batch 1: mean KLD below 0.00001, same top token 100%. Tokens equal in at least 126 of 128 on three texts of other kinds (Catalan and code are not on the desktop: at least three other offsets of C1p).
- I4. Mutants of variant 3: the sign flipped, activations at a wrong offset, the carried symbols dropped: tokens or PPL change.
- I5. Floor sweep: T of 96, 128, 192, 256 and blocks 24, 48, 96, 192: nothing below 18.5 ms.

Results of I1-I5, added 2026-11-05 (`results/generation/round6/table.txt`). I1: the best is T of 256, 24 blocks, 26.80 ms per token, 1.26x: at most 1.20 missed, not below 25.7 held. I2 held: all weights coded 27.92 ms, 1.31x, no slower than with the output matrix decoded (28.12), and 252 MiB less while busy (1,675 against 1,927). I3 held: KLD 0.00000 to five decimals, same top token 100%, 128 of 128 tokens on three other prompts (1.15-1.36x). I4 held: the three mutants change the tokens. I5: lowest median 18.98 at T of 96, 48 blocks; the lowest single round 18.41, under the 18.5 predicted.

## Why blocks per launch matter (written 2026-11-05 before these runs; committed on their own)

The sweeps of `results/generation/round5` and `round6`, read by threads per launch (T x blocks) instead of by T and blocks apart: variant 3 falls from 52.67 ms at 1,536 threads to about 27 at 6,144 and stays there; the floor kernel falls from 25.49 at 1,536 to 18.98 at 4,608, then rises to about 23 from 9,216 on. T alone explains little. llama.cpp's mul_mat_vec launches one block per row, thousands of blocks, the far right of that curve. Hypothesis: the GPU needs a certain number of threads in flight, and past that more blocks only cost their own start. `GQZ_BENCH=2` runs the floor kernel over 64 M weights in VRAM with each block stamping `%globaltimer` at its start and its end.

- J1. The most blocks seen running at once x T is about constant over T and blocks once it is reached, at 3,000-6,000 threads, and mean concurrency in threads stops growing there.
- J2. Past that point total time grows with the number of blocks, at a measurable cost per block start, at least 0.2 us per block and at most 5 us.
- J3. At the same threads per launch, T changes the time by at most 10% (6 pairs), both in this bench and in the sweep above.
- J4. The bench's best T x blocks is within a factor of 2 of the sweep's 3,072-4,608, so one bench at load could set it on any GPU.

Results of J1-J4, added 2026-11-05 (`results/generation/round7/bench2.txt`; 64 M weights). J1 held, with the number: at most 9,216 threads at once, 6 x 1,536, at T of 96 to 512, and 6,144 at T of 32 and 1,024 (192 blocks; one block per SM). Throughput grows nearly in proportion to threads up to about 4,600, then stays at 35-37 GW/s, about 73 GB/s, which looks like the memory. J2 missed: on this size more blocks cost nothing up to 3,072. J3 missed narrowly at some T: at 6,144 threads 1.84, 1.81, 1.85, 1.89 ms at T of 32, 256, 512, 1,024; at most 7%, but at 3,072 and T of 1,024 only 3 blocks fit in the run. J4 held: the bench's knee, 4,608, is the sweep's best (T 96, 48 blocks).

## Short matrices (written 2026-11-05 before this run; committed on their own)

The sweep's floor rises past 4,608 threads (19 to 23 ms) and the 64 M bench does not. A token is mostly short matrices: 1 to 3 M weights. `GQZ_BENCH=3` chains 300 launches of the floor kernel, no wait between them, on matrices of 1 M, 3 M and 16 M weights.

- K1. At 1 M and 3 M, time per launch has a minimum at a lower T x blocks than at 64 M (at most 3,000 threads at 1 M), and it rises past that by at least 10%, because blocks that have not started when the matrix ends only cost their start.
- K2. At 16 M the curve is like 64 M's.
- K3. Setting threads per launch by matrix size (`LLAMA_BF16_THREADS_RULE=1` after this bench) gives the floor kernel at most 0.97 of the fixed best, in generation.

Results of K1-K2, added 2026-11-05 (`results/generation/round7/bench3.txt`). K1 missed: at 1 M and 3 M the minimum is at 6,144 threads too, T of 32 and 192 blocks: 34 us per launch at 1 M, 86 at 3 M, against 38 and 97 at T of 256; a bump appears only where blocks exceed what fits (T of 256 at 48 blocks, 129 us at 3 M). K2 held. So short matrices want no fewer threads, and smaller blocks are better, about 11%, likely because T of 32 needs no barrier and no shared memory beyond a warp's. K3 is replaced by L1.

## A rule for the geometry (written 2026-11-05 before this run; committed on their own)

`LLAMA_BF16_THREADS=N`: per matrix, T is the smallest multiple of 32 and of a row's blocks, or `LLAMA_BF16_T` if larger, and blocks = N / T. `LLAMA_IDX8_THREADS=N` the same for fused variant 3.

- L1. The floor kernel, N of 6,144, smallest T: at most 18.5 ms per token (18.98 was the best fixed), tokens equal.
- L2. Fused variant 3 under the rule at its best T: at most 26.5 ms (26.80 fixed); a smaller T carries a full table in shared memory per block, so it may lose.
- L3. Direct test of how shared memory limits blocks: at T of 256, shared of 1, 8, 16, 24, 32, 48 KiB: blocks at once fall as about 64 KiB per SM divided by the shared size. If they do not, table size is not what limits fused here.

Results of L1-L3, added 2026-11-05 (`results/generation/round8/`). L1 missed narrowly: 18.73 ms at 4,608 threads, smallest T; 18.92 at 3,072, and a jump to 22.21 at 6,144 and 23.53 at 9,216, in generation, which the 64 M and short benches did not show. L2 missed narrowly: 26.72 at T of 512, 12 blocks; 27.30 for the default. L3 held in form with another number: blocks at once = min(1,536 / T, 96 KiB / shared) per SM (T of 32: 32, 12 at 8 KiB, 6 at 16 KiB, 3 at 32 KiB, 2 at 48 KiB; T of 256: 6, 4 from 20 KiB; T of 512: 3). Variant 3 asks about 23.5 KiB at T of 256, so 4 per SM, 24 blocks: the point the sweep found. More threads do not help it (T of 512 at 12 and 24 blocks, capped at 18: 26.72, 26.94), so a smaller table in shared memory would not either; that idea is dropped.

## The floor kernel by default (written 2026-11-05 before this run; committed on their own)

The rule: for a BF16 matrix by one vector with rows a multiple of 64 weights, `mmv_bf16` at the smallest T and SMs x 768 threads (4,608 here), unless `LLAMA_BF16_MMV=0`. It replaces llama.cpp's mul_mat_vec and its fusions for those nodes.

- M10. `.gguf` per token, rule / `LLAMA_BF16_MMV=0`: 0.85-0.92; tokens equal 128 of 128 on the four prompts.
- M11. Logits at batch 1 against `LLAMA_BF16_MMV=0`: mean KLD below 0.00001, same top token 100%. At batch 512 byte-equal: the kernel does not run there.
- M12. idx8 per layer gains from it too: at most 0.95 of its time with `LLAMA_BF16_MMV=0`.
- M13. `-ngl` 14: tokens equal to the `-ngl` 14 run with `LLAMA_BF16_MMV=0`.
- M14. Mutants: sign of the weights, activations offset, rows off by one: tokens change.

Results of M10-M14, added 2026-11-05 (`results/generation/round9/table.txt`, `run_m.log`). M10 held: 19.44 against 21.46 ms, 0.906, and 0.87-0.89 on the three other prompts, 128 of 128 tokens. M11 held: KLD below 0.000005, Δp RMS 0.004%, batch 512 logits byte-equal. M12 missed: 0.963. M13 held: 128 of 128, 0.94. M14 held: three mutants change the tokens; the no-mutant control does not.


## Fewer instructions per symbol (written 2026-11-05 before these kernels compiled or ran; committed on their own)

`results/generation/sim_lookups.py` on the real exponents (`round10/sim_lookups.txt`, estimates): a warp pays per group the most lookups of any of its 32 threads, 0.43 iterations per weight now (3 symbols, groups of 8), 0.40 with groups of 16, 0.40 with 5 symbols per entry in groups of 8. Exponents of each tensor span at most 28 values except for 1-5 weights of exponent 0 (`round10/exponent_range.txt`). `LLAMA_IDX8_VARIANT=16` and `32`: variant 3 with those groups. `LLAMA_IDX8_VARIANT=5`: 5 symbols of 5 bits per entry, in a 64-bit register with no store to shared memory, exponent 0 by the slow path. `LLAMA_IDX8_CHECK=1` multiplies by each basis vector and compares each weight with the decoder's.

- R1. Per token, all coded, against variant 3 (27.38 ms): groups of 16 at most 0.99; groups of 32, at 18 blocks because 3 fit per SM, at most 1.00.
- R2. Variant 5 at T of 256, 24 blocks: at most 25.5 ms per token, at most 0.95 of variant 3.
- R3. The best of them / `mmv_bf16`, in the same run: at most 1.30 (1.41 now).
- R4. `LLAMA_IDX8_CHECK`: 0 wrong weights on every fused tensor, for variants 3 and 5. Mutants of variant 5: exponent 0 not marked, base off by one, the 5-symbol count wrong: wrong weights above 0 on each.
- R5. Tokens equal to the `.gguf`'s, 128 of 128, on all variants that pass R4.

Results of R1-R5, added 2026-11-05 (`results/generation/round10/`; five processes in turn, median of each run's third round). All coded per token: variant 3 26.67 ms, groups of 16 26.18, groups of 32 at 18 blocks 28.61, variant 5 27.77, variant 5 at T of 512 and 18 blocks 32.71; `.gguf` with `mmv_bf16` 18.85. R1: groups of 16 held at 0.98; groups of 32 missed, 1.07. R2 missed: variant 5 is 1.04x slower than variant 3, against 0.95 at most. So the stores to shared memory were not the cost I assumed, and 5 symbols per entry did not repay the expansion back to bytes and the 64-bit shifts. R3 missed: 26.18 / 18.85 = 1.39 against 1.30 at most. R4 held: 595,984,384 weights over 197 tensors, 0 wrong on variants 3, 5, 16 and 32; mutants of variant 5: 221, 595,984,163 and 448,439,508 wrong; the first of them is the rare exponents the token test would not see. R5 held: 128 of 128 on all.

## What a launch pays before decoding (written 2026-11-05 before this run; committed on their own)

The lookup model left out each launch's copy of the tables to shared memory, 18.5 KiB per block, 24 blocks. `LLAMA_IDX8_PHASE=1` chains 300 launches on one tensor: the whole fused kernel, the same kernel with 0 blocks to decode (tables, barriers, partial sums), and `mmv_bf16` on the decoded weights. Groups of 16.

- S1. The empty launch costs 10-30 us; at 1 M weights that is at least 10% of the whole launch.
- S2. Whole fused / floor at 3 M weights is at least 1.5, higher than the 1.39 of a token, because a token also holds what neither kernel does.

Results of S1-S2, added 2026-11-05 (`results/generation/round10/phase.log`; round 2 of each tensor of `blk.1`). S1 held: empty launch 6-11 us; at 1 M weights whole 47 us, so 13-20%; at 3 M weights 10-11 of 116-142 us. S2 missed: whole / floor 1.41 at the 3 M `ffn_up` (116.2 / 82.5), 1.48 at 1 M (47.3 / 31.8). Over a layer the empty launches add up to about 60 us of the 683 us of the seven fused products, about 1.7 ms per token (estimate), of which an empty kernel without tables would keep part. A table of 10 bits would load 1/4 but needs about 12% more iterations (`sim_lookups.txt`); not tried.

## idx8 for F16 (written 2026-11-05 before any of this code ran or compiled; committed on their own)

An F16 value is written to df11pack as a BF16 value with the same sign and exponent bits and the mantissa moved: first byte (bits 14-7) = 5-bit exponent, then the 3 low mantissa bits; second byte = sign, then the 7 high mantissa bits. So the compressor and the decoders stay, a header word marks the tensor as F16, and the kernels move the bits back and convert F16 to F32 with the GPU's conversion. `model-f16.gguf` (Qwen3-0.6B from BF16, low 3 bits mostly zero) and `model-f16n.gguf`, the same with those 3 bits pseudorandom, which is what an F16 trained or converted from F32 should look like; `model-f16n` tests speed and exactness only. `mmv_f16` is `mmv_bf16` over F16.

- T1. `.gguf` F16 per token, `mmv_f16` / llama.cpp's product: at most 0.95, tokens 128 of 128.
- T2. Sizes: `model-f16` idx8 within 1% of `model-idx8.gguf`'s 811,483,200 bytes; `model-f16n` idx8 about 3 bits per weight more: 1,020-1,050 MB.
- T3. `LLAMA_IDX8_CHECK`: 0 wrong weights on both files. CPU decode byte-equal to the source F16 on both. Mutants, on `model-f16n`: low bits dropped, a mantissa bit misplaced, sign lost: wrong weights above 0 on each.
- T4. All coded, fused / `mmv_f16`: at most 1.50 on `model-f16` and at most 2.0 on `model-f16n` (symbols of about 5.65 bits, half as many per lookup).
- T5. Tokens: fused on `model-f16` equal to its `.gguf`; fused on `model-f16n` equal to its own `.gguf`; 128 of 128.
- T6. All coded F16 / all coded BF16 on the same model: at most 1.15, the cost of the conversion and of moving bits.
- T7. Per layer on `model-f16` (`LLAMA_GQZ_LIVE=1`, no fused kernel): tokens 128 of 128, at most 1.15x the BF16 idx8 per layer.

Results of T1-T7, added 2026-11-05 (`results/generation/round11/`: `run_t.log`, `table.txt`). Five held; two held in part, and their misses are kept:
- T1 held: 18.625 / 21.133 = 0.881, tokens 128 of 128.
- T2 held: 811,494,752 bytes, 0.0014% above; `model-f16n` 1,034,436,928.
- T3 held: 0 wrong on both, 197 of 197 tensors byte-equal to the source on both; mutants 521,474,371, 590,809,415 and 298,216,444 wrong.
- T4 half: 1.413 on `model-f16` holds; **3.166 on `model-f16n` misses** the 2.0. Half as many symbols per lookup was the wrong reason: section 35.
- T5 held: one token hash over all 45 runs. Hash equal between the two files is not a claim about their logits.
- T6 held: 26.320 / 26.041 = 1.011.
- T7 half: tokens 128 of 128; **72.185 / 55.268 = 1.306 misses** the 1.15.

## llama.cpp's own product on quantized GGUFs, on Pascal (written 2026-11-05 before any of this ran; committed on their own)

Reading `mmvq.cu`: on this GPU the generic table gives 4 warps (128 threads) per block at one output column, and a thread takes one K block per iteration on Q8_0. A width-2048 row of Q8_0 has 64 K blocks, so half of the 128 threads have no block (estimate from the code) yet hold a place among the 1,536 threads per SM. The table is one constant for all these widths and is not measured against Pascal here, as far as the code shows.

Sweep: warps per block 1, 2, 4 (the table), 8 at compile time, each kernel's `small_k` as chosen, and also forced off at 2 and 4. Files: Llama-3.2-1B Q8_0 and Q4_K_M; Qwen2.5-1.5B Q8_0, Q6_K, Q4_K_M, IQ4_XS; gemma-2-2b Q8_0, Q4_K_M. Greedy, 128 tokens, processes in turn.

- Q1. `mul_mat` is at least 70% of the time per token on each of the 8 files (`GGML_CUDA_PROF`, default table).
- Q2. Some variant is at most 0.95 of the default on at least 4 of the 8 files, and no variant goes below 0.75 of it on any file.
- Q3. On Llama-3.2-1B Q8_0 the fastest variant is 2 warps.
- Q4. `small_k` off with 4 warps on the Q8_0 files is at least 1.05x the default: the table's choice there is sound.
- Q5. Tokens are the same across variants of a file, 128 of 128. KLD below 0.00001 against the default on Llama-3.2-1B Q8_0 and Qwen2.5-1.5B Q4_K_M for each of 1, 2 and 8 warps. A mutant that skips the last K block of a row changes the tokens.
- Q6. 8 warps is no faster than the default on any of the 8 files.

### Is the change of logits under other warps an error? (written 2026-11-05, after the sweep of Q1-Q6 gave KLD of 0.0013-0.0038 and different tokens, before any of the tests below ran; committed on their own)

The sweep's results come later, in their own note; what prompted this is in `results/generation/round12/run_q.log`. Warps only change how partial sums are grouped, so the integer sums are the same and only float rounding should differ. Hypothesis: a change of rounding size flips some rounding of the activations to Q8_1 in the next layer, and those flips are large, so the noise reaches the size of the activation error.

- Q7. Control: the default against itself in another process, KLD below 0.000001. If it fails, the KLD above says nothing about warps.
- Q8. The default with only the order of adding the warps reversed (a rounding change, nothing else): KLD against the default at least 0.0001 on Llama-3.2-1B Q8_0.
- Q9. First plain product of a generation step, same inputs in every variant: output of 1, 2 and 4 warps within 0.00001 of each other in relative L2 norm, on Llama-3.2-1B Q8_0, Qwen2.5-1.5B Q6_K and Q4_K_M. On Q8_0 each within 0.00001 of the sum computed exactly on the host in double (`results/generation/mmvq_exact.py`), a check that shares no code with the kernel.
- Q10. KLD against the same file on the CPU (`-ngl 0`, an independent path, itself not free of its own activation error): 1 and 2 warps within 1.2x of the default's, or lower, on Llama-3.2-1B Q8_0, Qwen2.5-1.5B Q6_K and Q4_K_M.
- Q11. Without `LLAMA_MMVQ_LOG`, which in the sweep wrote a line at most launches, 1 or 2 warps remain at most 0.92 of the default on all 8 files.

Results of Q1-Q11, added 2026-11-05 (`results/generation/round12/`, `round13/`; RESULTS section 36):
- Q1 missed on one file: 0.688 on gemma-2-2b Q4_K_M; 0.710-0.781 on the other seven.
- Q2: at most 0.95 on 8 of 8 files held. "No variant below 0.75" missed: 0.693, 0.720, 0.726, 0.737 on Qwen2.5-1.5B.
- Q3 held, 0.879 against 0.889 at 1 warp, but its reason was wrong: Q8_0 has qi/vdr = 2, two threads per K block, so 64 K blocks fill 128 threads and none is idle. The estimate at the head of these predictions is wrong.
- Q4 missed: 0.997, 1.001, 1.002. `small_k` does not matter on Q8_0 here; its log shows it was already off there.
- Q5: tokens missed, they differ between warps on most files. KLD missed: 0.00127-0.00382. Mutant held, it changes the tokens.
- Q6 held: 1.32-3.33.
- Q7: printed 0.00000 at five decimals, Δp RMS 0.001%, so below 0.000005; 0.000001 cannot be told from these logs.
- Q8 held: 0.00063.
- Q9 held on the output matrix, the only product dumped: 1.1e-7 at most between builds, 8.3e-8 at most to the exact sum, and a mutant that skips a K block 0.24 and 0.13. The exact part ran only in `run_q3.sh`: in `run_q2.sh` it was skipped silently, a constant had Q8_0 as type 7 (NORMS 5.2).
- Q10 held: at 1 and 2 warps / default, 1.00 and 1.12 on Llama-3.2-1B Q8_0, 0.99 and 1.03 on Qwen2.5-1.5B Q6_K, 1.01 and 0.99 on its Q4_K_M.
- Q11 held: fastest of 1 and 2 warps 0.696-0.880.

### Default on Pascal (written 2026-11-05 before it ran; committed on its own)

`MMVQ_PARAMETERS_PASCAL`: 1 warp at one column on Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS, the generic table otherwise.

- Q12. On the 8 files the new default gives the same tokens as the sweep's 1-warp library, its log shows 32 threads for those types, and time per token is within 2% of that library's. Qwen3-0.6B BF16, which runs no quantized product, keeps its token hash 6388da2c51ce.

Result of Q12, added 2026-11-05 (`results/generation/round14/`): held. Same tokens on 8 of 8, 0.998-1.003 of the library's time, 32 threads in the log for all five types, BF16 hash 6388da2c51ce.

## llama.cpp's quantized product on Pascal, batches: 2-8 columns and `mmq.cu` (written 2026-11-06 before any of this ran or compiled; committed on their own)

From the code, on a GTX 1050 Ti built for arch 61: up to 8 output columns go to `mmvq` (table: 4 warps at 2-4 columns, 2 at 5-8, 2 rows per block); more go to `mmq`, one Pascal table with 256 threads, occupancy 2, I 64 for all the types here and one block per tile. Tiles do not reduce across warps as `mmvq` does; each (row, column) accumulates its K blocks in one order, whatever the tile (estimate from the code).

Workload: `llama-batched-bench`, per process. Prompts: 1 sequence, `-npp` 128 and 512, `-ub` 512. Generation: `-ntg` 64, `-npl` 2, 3, 4, 6, 8, 16, 32. Files for the sweep: Qwen2.5-1.5B Q8_0, Q6_K, Q4_K_M; Llama-3.2-1B Q8_0. Compile-time variants of `mmq`: threads 128, 512; I 128; threads 512 with I 128; occupancy 1, 4; `stream_k` on. Of `mmvq` at 2-8 columns: 1, 2, 4 warps. At run time: `mmvq` off so `mmq` takes every batch; `mmq` off so cuBLAS takes them after dequantizing. A picked default is then run in turn against the table on 8 files.

- R1. At a prompt of 512 tokens, `mmq` takes the weights' products with 512 columns, and at `-npl` 2-8 `mmvq` takes them (logged).
- R2. At 2 columns, 1 warp is at most 0.95x the table's generation time on at least 3 of the 4 files. At 8 columns, where the table already has 2, 1 warp is at most 0.98x on at least 2 of the 4.
- R3. In `mmq`, threads 128 are at least 1.05x the table on prompts of 512 on at least 3 of the 4 files; threads 512 are at most 0.95x on at least 2. Reason: threads in flight per SM, min(1,536 / T, 96 KiB / shared).
- R4. Occupancy 1 and 4 stay within 3% of the table on every file: a bound on registers, which these kernels are not short of on this GPU (hypothesis).
- R5. `stream_k` on stays within 5% of the table on prompts of 512.
- R6. Against dequantize + cuBLAS: `mmq` is faster at 16 and 32 columns on all 4 files, and at most 1.0x at 512 on at least 3 of the 4.
- R7. Where `mmvq` hands over: with the warps of R2, `mmvq` is faster than `mmq` at 2 and 4 columns on all 4 files. At 8 columns `mmq` is faster on Q6_K and Q4_K_M and within 5% on Q8_0.
- R8. Exactness on Q8_0, 2 files, same inputs. Every `mmq` variant gives output bit-identical to the table's (relative L2 0), since it does not change the order of each sum. 1 and 2 warps at 8 columns differ from the table by at most 2e-7 and from the sum in double by at most 5e-7, as at one column. A kernel mutant that skips K blocks is at least 1e-3 from the exact sum in each of `mmq` and `mmvq`.
- R9. A picked default gives KLD against the table under 0.003 with `llama-perplexity` on 3 files; where R8 predicts identical output on Q8_0, KLD is 0 on Llama-3.2-1B Q8_0.

Note, 2026-11-06, before any run: threads 512 did not compile at J 8 (`J/nwarps` sizes an array in `mmq-vec-dot.cuh`, `results/generation/round15/`). The sweep macro now leaves tiles narrower than the warp count at the table's value. J 8 is only reached below 9 columns, by the `mmvq`-off run, which uses the table's library, so R3 is unaffected.

### More of `mmq`, and where `mmvq` should hand over (written 2026-11-06 after the first sweep of R1-R8, whose comparison is in `results/generation/round15/table.txt`, before this ran; committed on their own)

Threads 128 gave 0.84-0.93x at 16 and 32 columns, tiles J 16 and 32, but 1.42x on Q6_K at 512, tile J 64. I 128 gave 0.82-0.84x on Q8_0 at 512 and 1.35-1.75x on the k-quants. `mmq` at 8 columns gave 0.56-0.86x the table's `mmvq`. Widths added: 24, 48, 64, and 5 and 7. New builds: threads 128 with I 128; occupancy 1 with threads 128 and with I 128. The handover also runs `mmq` at threads 128.

- R10. Threads 128 is at most 0.95x the table at 24 columns on at least 3 of the 4 files, and above 0.95x at 64 on at least 3. A rule on J holds: smaller tile, fewer threads.
- R11. At prompts of 512 on Q8_0, threads 128 with I 128 is within 3% of I 128 alone; on Q6_K it is at least 1.2x the table. Occupancy 1 changes I 128 on Q8_0 by less than 5%.
- R12. On the 8 files, comparing 1 warp `mmvq` with the faster of the two `mmq`: Q4_K_M and Q6_K hand over at 5 or 6 columns, Q8_0 and IQ4_XS at 7 or 8. `mmq` at threads 128 is faster than the table's `mmq` at each of 2-8 columns on at least 6 of the 8 files.
- R13. The picked default against the table, 8 files, in turn: at most 0.90x at 8 and at 32 columns on each file; on prompts of 512 at most 0.90x on Q8_0 and within 3% of the table on Q6_K and Q4_K_M.

Note, 2026-11-06, after the second sweep (`results/generation/round16/`) and before the confirming run: threads 128 gave 0.94x on Llama-3.2-1B Q8_0 at 32 columns, so R13 at 32 columns is expected to miss on that file. R13 stands as written. R9 is run at `-b 512` and also at `-b 8`, where the default swaps `mmvq` for `mmq`.

### The picked default for Pascal (written 2026-11-06 after the second sweep, before the confirming run; committed on its own)

Picked from `results/generation/round16/`, on Q8_0, Q6_K, Q4_K and IQ4_XS only: `mmvq` at 1 warp at 2-8 columns; `mmvq` up to 4 columns on Q8_0 and 3 on the others, then `mmq`; `mmq` tiles without fallback at threads 128 up to J 32; on Q8_0 I 128 from J 40. Other types, and the fallback tiles, keep the table. J 40 and IQ4_XS above J 8 were not measured when picked. The comparison is against the table's build at the same source, 8 files, in turn. Also run at 1, 5, 7 and 40 columns.

- R14. Default / table at each of 2-8 columns on each of the 8 files: at most 1.02x (56 cells). At 1 column, where nothing changed: within 2% on each file.
- R15. At 16, 24 and 32 columns: at most 0.95x on IQ4_XS and on the Gemma 2 Q8_0 and Q4_K_M files, none measured with these values above J 8.
- R16. At 40, 48 and 64 columns: at most 0.95x on the 3 Q8_0 files, within 3% on the 5 others. On prompts of 128, as at 512 in R13.
- R17. On Q8_0, 2 files, first product of the width, same inputs: bit-identical to the table's output at 16, 32 and 64 columns; within 2e-7 of the table at 2 and 3; at 5 and 8, where one uses `mmq` and the other `mmvq`, within 5e-7 of the table and of the sum in double. The kernel mutant is at least 1e-3 from the sum in double at each width. On Q6_K, Q4_K_M and IQ4_XS, with no exact sum: 0 at 16 and 64 columns, within 5e-7 at 4 and 8.

### The handover and the min term (written 2026-11-06 after the confirming run, `results/generation/round17/`, before this one; committed on its own)

The confirming run gave, at 4-8 columns, a difference from the table of 3-4e-4 on Q8_0 and 5-6e-3 on Q4_K_M, each path within 1.1e-7 of the sum in double on Q8_0 for its own inputs, and KLD against the table at `-b 8` of 0.00068, 0.00183 and 0.00540. Reading the code: on Q4_K and Q5_K `mmvq` uses the sum of the quantized activations for the min term and `mmq` the sum of the unquantized ones, the entry at the top of `LLAMACPP_MARGINS.md`. `GQZ_MMQ_MIN_QSUM` puts the quantized sum in `mmq`, as `mixed-precision-quantization` did on 2026-10-26. Against the CPU, at `-b 8` and `-b 512`, 5 files; timed on the 3 Q4_K_M files.

- R18. At `-b 8`, KLD against the CPU: the default is at least 0.002 above the table on the 2 Q4_K_M files tested, and within 0.0005 of it on Llama-3.2-1B Q8_0 and Qwen2.5-1.5B Q6_K, which have no min term. At `-b 512` the default equals the table.
- R19. With the quantized sum, on Q4_K_M: KLD against the CPU within 0.001 of the table's at `-b 8`, and lower than the table's at `-b 512`; the first product at 4 and 8 columns within 5e-4 of the table (5-6e-3 without it); on Q8_0 and Q6_K-only files nothing changes.
- R20. The quantized sum costs at most 1.10x against the default on the 3 Q4_K_M files, at 4, 8, 16 and 32 columns and on prompts of 512.

Note, 2026-11-06, after that run (`results/generation/round18/`): at `-b 512` the base called CPU in `run_v.sh` was not the CPU. llama.cpp's `offload_op` sends any operation of at least 32 rows to the GPU whatever `-ngl` says, which is why the table prints KLD 0.00000 against it on 5 files. At `-b 8` and `-b 1` the base is the CPU. So R18 at `-b 512` and R19 at `-b 512` are not tested by that run; `run_w.sh` repeats them with `CUDA_VISIBLE_DEVICES=` set to nothing.

### The quantized sum only where the path changed (written 2026-11-06 after `round18`, before this run; committed on its own)

The default now uses the quantized sum on Q4_K at J 8 below Volta, the widths it took from `mmvq`, and llama.cpp's sum elsewhere: `GQZ_MMQ_MIN_QSUM` 2. Compared with the table, the previous default (`def`) and the quantized sum at all widths (`qs`).

- R21. On the 3 Q4_K_M files, against the table: at most 0.90x at each of 4-8 columns. Against `def`: at most 1.12x at 4-8 columns, and within 3% at 16 and 32, where the kernel is the same.
- R22. First product on 2 Q4_K_M files: within 5e-4 of the table at 4 and 8 columns; 0 at 16. KLD against the real CPU at `-b 8` within 0.001 of the table's; at `-b 512` equal to the table's.
- R23. Against the real CPU at `-b 512`: on the 2 Q4_K_M files `qs` is at least 0.001 below the table; on Llama-3.2-1B Q8_0 and Qwen2.5-1.5B Q6_K the same to every printed digit.

Results of R1-R23, added 2026-11-06 (`RESULTS.md` section 37; `results/generation/round15/` to `round19/`, ratios in each `table.txt`). Measured, one GTX 1050 Ti.

- R1 half shown. `mmvq` at 2-8 columns held: the log of `-npl` 2-64 has `mmq` only at 16, 32, 64. `mmq` at 512: the log prints once per (J, rows), so it shows 128 columns at J 64 and not 512. The times of the `mmq` variants at 512 show it runs there.
- R2 half. At 2 columns, 2 of 4 at most 0.95x (0.864, 0.919; 0.960, 0.970): missed. At 8 columns, 3 of 4 at most 0.98x: held.
- R3 missed on both and the reason was wrong. Threads 128 were at least 1.05x on 1 of 4 files at 512 (1.42 on Q6_K, 0.94-1.01 elsewhere). Threads 512 were 1.12-1.32x on all 4. The capacity rule of section 33 does not predict `mmq`.
- R4 missed. Occupancy 1 0.92-0.99x, occupancy 4 up to 1.17x at 512.
- R5 held. R6 held: cuBLAS 1.5-5.2x.
- R7 half. `mmvq` was faster than the table's `mmq` at 2 and 4 columns on all 4 files; at 8 columns `mmq` was faster on the k-quants, and on Q8_0 by 14% against 1 warp, not within 5%.
- R8 held except `stream_k`, not bit-identical on Llama-3.2-1B (3.4e-8).
- R9 half. At `-b 512` KLD 0 on the 3 files. At `-b 8` the first default gave 0.00068, 0.00183 and 0.00540: missed on Q4_K_M, which led to R18-R23. The final default was compared with the table at `-b 8` only through the CPU (R22).
- R10 held on all 4 files: 0.823-0.899x at 24 columns, 0.967-1.642x at 64; 3 of 4 above 0.95x would have sufficed.
- R11 mostly missed. Threads 128 with I 128 on Q8_0 at 512: 0.956-0.978x, against 0.826-0.841x for I 128: not within 3%. On Q6_K 2.07x: held. Occupancy 1 with I 128 on Q8_0: 1.096-1.112x, not within 5% of I 128: missed.
- R12 half. The handover came earlier than predicted: 4 columns on the k-quants, IQ4_XS and Qwen2.5-1.5B Q8_0, 5 on the other 2 Q8_0 files. Threads 128 faster than the table's `mmq`: 56 of 56 cells, held.
- R13 half, final default. At 8 columns 0.465-0.724x: held on 8 of 8. At 32 columns at most 0.90x on 5 of 8 (others 0.918-0.938): missed. Prompts of 512: Q8_0 0.829-0.838x, Q6_K 0.987x: held. Q4_K_M 1.005, 1.008, 0.945x: missed on one, by being faster, with the same kernels.
- R14 half. 56 cells at 2-8 columns, at most 0.981x: held. At 1 column, kernels unchanged, 2 of 8 outside 2% (1.029, 1.021): missed; this is a measure of the noise of this session.
- R15 held except Gemma 2 Q8_0 at 16 columns, 0.960x.
- R16 half. At 48 and 64 columns the 3 Q8_0 files 0.856-0.950x: held. At 40 columns 0.991, 0.899, 1.051x: missed on 2. The 5 others: 0.969-1.028x, one 0.001 outside 3%. Prompts of 128: Q8_0 0.819-0.832x, Q6_K 0.986x held; Q4_K_M 1.031, 1.023, 0.953x, missed on 2.
- R17 half. Bit-identical at 16, 32, 64 on Q8_0 and at 16, 64 on the others: held. Within 7e-8 of the table at 2, 3: held. Mutant 0.041-0.33 from the sum in double: held. At 5 and 8 columns within 1.1e-7 of the sum in double: held, but 2.6-4.3e-4 from the table: missed, the prediction assumed the two paths quantize activations alike. Others at 4 and 8: 8e-5 on Q6_K and IQ4_XS, 5-7e-3 on Q4_K_M: missed. Two `mm_exact.py` tracebacks on the IQ4_XS file come from the script of the run passing a second dump of a Q5_K tensor, with other shape; the lines before them are valid.
- R18 half. At `-b 8` the first default was 0.00257 above the table on Qwen2.5-1.5B Q4_K_M: held. 0.00111 on Llama-3.2-1B Q4_K_M: missed. Within 0.0005 on Q8_0 and Q6_K: held. At `-b 512` equal to the table: held: in `round19`, against the real CPU, the table and `q8`, whose kernel at J 64 is `def`'s, agree to every digit.
- R19 held. Within 0.00016 of the table at `-b 8`; 0.01209 and 0.00212 against 0.01514 and 0.00349 at `-b 512`; first product 9.5e-8 to 3.7e-5 from the table; Q8_0 and Q6_K to every digit.
- R20 missed. The quantized sum at all widths cost 1.00-1.17x, above 1.10x on prompts of 2 of 3 files and in 2 generation cells.
- R21 half. Against the table 0.504-0.914x at 4-8 columns: one cell, Llama-3.2-1B at 4 columns, above 0.90x. Against `def` 1.020-1.041x; 0.992-1.009x at 16 and 32: held.
- R22 held. R23 held: 0.00305 and 0.00137 below the table; Q8_0 and Q6_K to every digit.

## What section 37 left unexplained, by measurement (written 2026-11-06 before any of this ran; committed on its own)

Hardware counters are not available: `nvprof --metrics` fails under WSL2 with error 4211 on this GPU (`results/generation/round20/`). So each cause below needs a static reading of the compiled kernels, a probe that isolates it, or an intervention. Already read, before these runs, in `results/generation/round20/` (`kernel_resources.py`, `kernel_frames.py`): registers, code size and instruction counts per kernel. Threads 512 and occupancy 4 cap kernels near 64 registers; threads 512 with I 128 has 536-543 stack accesses on the k-quants at J 64 against 56 on Q8_0, I 128 alone 121-141 against 0; threads 128 with I 128 reaches 60-70 KiB of code on the k-quants.

- S1, registers limit what runs at once. Blocks in flight per SM are min(1,536 / T, 96 KiB / shared, B / (T x registers)), with B about 65,536 (estimate: threads 512 at 2 per SM, and threads 256 at 4 per SM, are capped by the compiler at 64 registers). `GQZ_BENCH=6`, T of 256: 36 blocks at 32 registers or fewer, 24 at 64, 12 at 128, 6 at 232, each within one step of the SM count. T of 32: 288 up to about 42, falling after. The registers named are those read from the ELF of the probe.
- S2, code size. `GQZ_BENCH=7` shows a jump of at least 1.3x in time per operation as the loop grows, once, at a size between 16 and 40 KiB; no jump below 16 KiB. That size also separates, within 5 KiB, the big-code variants that are slower than the model of S4 from those that are not.
- S3, stack accesses cause the 9x. Threads 512 with I 128 and occupancy 1 has at most 10 stack accesses at J 64 on Q6_K and Q4_K, and at most 2.2x the table at prompts of 512 on those files (9.0-9.4x at occupancy 2).
- S4, total warp instructions. The time of `mmq` follows warps x instructions per warp / (I / 64), where a kernel has no stack accesses, at most 128 registers and code under the size of S2. New test, threads 64, not measured or read when written: at 8, 16 and 32 columns with `mmvq` off, on Llama-3.2-1B Q8_0, Qwen2.5-1.5B Q6_K and Q4_K_M, the ratio to threads 256 is within 0.10 of that model in each eligible cell. The model is printed by the run before any timing.
- S5, Q8_0 at the handover. In the dumps of `mm_scales.py`: `mmq` keeps the activation scale as a float and `mmvq` as a half, so scales differ by 2-3e-4 in relative L2, at most 4.9e-4 per block; fewer than 1e-3 of the quantized values differ. The sum in double with each path's activations differs by what the kernels differ, within 10%; using `mmq`'s values with its scale rounded to half brings it below 5e-5. On Q6_K and IQ4_XS, where the difference is 8e-5, no prediction of the cause.
- S6, rounding grows through the activations' quantization. A change of relative size x in an activation block moves the 8-bit rounding of about x * 127 of its values by one step, so the error becomes about sqrt(x / 127), which has a fixed point near 1/127. With `LLAMA_GQZ_PERTURB` on `l_out-0` at 1e-7, 1e-5, 1e-3: on Q8_0, Q6_K and Q4_K_M files the last layer's output differs by at least 1e-3 at all three, and within 3x between 1e-7 and 1e-5. On the BF16 file, which quantizes no activation, by at most 1e-4 at 1e-7. Unperturbed against itself: 0.
- S7, GPU against CPU on k-quants. The CPU's Q8_K takes one scale per 256 activations, the GPU's Q8_1 one per 32, while on Q8_0 the CPU also uses 32. With `GQZ_Q8_1_SCALE_256` at `-b 1`, against the CPU with the GPU hidden: KLD on Qwen2.5-1.5B Q6_K and Q4_K_M falls from about 0.012 to at most 0.004; on Llama-3.2-1B Q8_0 it rises from 0.00065 to at least 0.003.
- S8, `-ngl 0` at `-b 8`. `GGML_SCHED_DEBUG=2` shows at least one `MUL_MAT` on the GPU on Qwen2.5-1.5B Q4_K_M, which is why the base moved with the GPU visible.
- S9, bimodal elapsed time. Over 20 processes on `model-bf16.gguf` and Llama-3.2-1B Q8_0, elapsed of the slow rounds, if there are any, goes with a mean graphics clock at most 0.7x that of the fast rounds, in at least 80% of them. If not, the clock is not the cause.

### Second round on the same questions (written 2026-11-06 after `results/generation/round21/`, before this one; committed on its own)

Read from `round21`, compared with S1-S9 in `RESULTS.md` section 38: blocks at once follow threads x registers at most about 65,536 per SM, which also gives the compiler's register caps, and by that rule threads 128 on Q8_0 runs 16 warps per SM up to J 32 at 126 registers and 12 from J 48 at 134 and 146 registers, where it turned slower than the table's 16.

- S10. Threads 128 with occupancy 4 caps Q8_0 at J 48 and 64 to at most 128 registers, with at most 10 stack accesses at J 48 and 30 at J 64. Against threads 128 at occupancy 2 on the 2 Q8_0 files: at most 0.95x at 48 and 64 columns. At 16 and 32 columns within 3%, since it does not change their blocks. If it is within 3% of the current default at those two widths or better, that is reported, and the default is not changed in this round.
- S11. Section 33's probe of threads in flight (`gqz_mmv_probe`) reads 33 to 42 registers: that range is what threads 256, 512 and 1,024 at 6, 3 and 1 blocks per SM require under this rule, so 1,536 / T was this limit, for that kernel's registers.
- S12. Exploratory, no prediction: where the difference from the real CPU starts, layer by layer, on Qwen2.5-1.5B Q6_K, Q4_K_M and Q8_0, and Llama-3.2-1B Q4_K_M and Q8_0.
- S13. S8 repeated with the log at level 4, since the first run printed no scheduling lines.

Results of S1-S13, added 2026-11-06 (`RESULTS.md` section 38; `results/generation/round21/`, `round22/`, `round22/tables.txt`). Measured, one GTX 1050 Ti.

- S1 held in form, with the cap wrong. Blocks at once match floor(65,536 / (T x registers)) per SM at T of 256 and 128 and within a step at T of 32, with up to 65,024 thread-registers measured per SM. Read registers were not the N asked: 22, 37, 70, 109, 141 and up to 254. The prediction's points differ with that: 48 blocks at 22 registers (launched limit), 36 at 37, 18 at 70, 12 at 109, 6 from 141. T of 32 stops at 192 blocks, 32 per SM, not 288.
- S2 half. A jump of 3.5x between 22 and 43 KiB: held, no finer than 27 KiB. No jump below 16 KiB: missed, a step of 1.39x lies between 5.6 and 8.3 KiB. The kernels slower than S4's model start at 25-27 KiB of code: held.
- S3 half. 9.0-9.4x falls to 1.24x and 1.41x: held. Stack accesses at most 10: missed, 19 on Q4_K and 129 on Q6_K, which is the slower of the two.
- S4 not tested as written, and its test was badly chosen: threads 64 reached 158-220 registers, so no cell was eligible; those cells are 1.01-1.97x, above a model of 0.33-0.81. Read after the fact, on threads 128 up to J 32, the 12 eligible cells measured are 0.015-0.134 above the model and never below it.
- S5 half. Scales differ by 1.9-2.1e-4, at most 4.6e-4, and `mmvq`'s equal `mmq`'s rounded to half, to the bit: held. Values that differ 2.4-7.8e-4: held. The sums in double reproduce the kernels' difference to 4 digits: held. With the scale rounded to half the sum falls below 5e-5: missed, it stays at 2.5-3.8e-4, so on Q8_0 the difference comes from the values rounded differently. On Q6_K and IQ4_XS no value differs and the 8.5e-5 is the scale's.
- S6 half. On the quantized files the last layer differs by 1.2-3.2e-2 at all three sizes, and within 3x: held. On the BF16 file 2.0e-3 at 1e-7, not at most 1e-4: missed. Without the activations' quantization the error still grows. The first step does separate them: at 1e-7, the first layer after the change moves 1.4e-5 to 1.3e-4 on quantized files, 2.8e-5 being sqrt(x / 127), and 7.3e-7 on BF16. Unperturbed against itself: 0, held.
- S7 missed, and the hypothesis is withdrawn. One scale per 256 raises KLD against the CPU: 0.01200 to 0.01499 on Q6_K, 0.01250 to 0.01581 on Q4_K_M. On Q8_0 it rises to 0.00205, below the 0.003 predicted.
- S8 and S13 not shown: `GGML_SCHED_DEBUG=2` printed no assignment lines at any log level tried, in this build. Why the base moved at `-b 8` stays open.
- S9 missed as a cause: slow rounds, 3 of 40, have a mean clock like the fast ones (1,560-1,650 MHz against 1,630). Located in the log instead: 1.4-1.6 s more in device start before the model loads, in 2 rounds, and after the last log line, in 1. Decoding is not slower.
- S10 missed. Registers capped at 128 with 6 and 30 stack accesses: held. Time 1.28-1.72x threads 128, not at most 0.95x, because code grows from 16 to 27 KiB at J 48 and from 18 to 36 KiB at J 64, past the limit of S2. So this test did not isolate the warps; it does not show or refute that 12 warps cost threads 128 at J 48 and 64.
- S11 held. 40 registers.
- S12 exploratory. Result in `RESULTS.md` section 38.

### The fused kernel's code size (written 2026-11-06, before reading its disassembly; committed on its own)

`RESULTS.md` section 38 left a lead: the fused idx8 kernels are 9.3-10.6 KiB, past the step at 5.6-8.3 KiB, which costs 1.39x in a probe, and the fused kernel costs 1.39x. The probe's kernel is almost all one loop, so its step may belong to the size of a loop and not of a kernel. Estimates from reading the source of `fused_mmvf_idx8_v3g16`.

- S14. In the disassembly for sm_61 of `fused_mmvf_idx8_v3g16`, the loop over groups of 16 weights, with its fast path and without the slow lookup, takes at most 4 KiB. If so, the kernel's size does not place it past the step, and the lead as written is wrong.
- S15. `mmv_bf16` with at least 5 KiB of code added behind a branch never taken, so past 8.3 KiB in all, takes at most 1.03x the time of `mmv_bf16` as it is, per token over 5 processes in turn on `model-bf16.gguf`. If it takes 1.2x or more, the size of a kernel costs on its own and the lead stands.

Results of S14-S15, added 2026-11-06 (`RESULTS.md` section 39; `results/generation/round23/`). Measured, one GTX 1050 Ti.

- S14 held. The loop over groups is 1,656 bytes, under 4 KiB. Even all that runs per pass is 5,192 bytes.
- S15 half. Padded to 14,016 bytes: 1.086x over the 5 pairs written, not at most 1.03x; 1.029x in medians over 15 more, with minima 1.063x and 1.069x. Not 1.2x either, so the lead does not stand. What was wrong: it assumed code never run costs nothing. It was run again because the first 5 pairs fell inside the spread of one binary, 18.6-20.2 ms.


### Table bits in the fused kernels in groups of 16 (written 2026-11-06, before building them; committed on its own)

The kernels read one table of 2^12 entries, 16 KiB, into shared memory at each launch. A smaller table costs less to load and lets more blocks run at once, and reads fewer symbols per lookup. Estimates from `results/generation/sim_lookups.py` (`round24/sim_*.txt`), warp iterations per weight in groups of 16, on `blk.0.ffn_down.weight` of `model-bf16`: 0.4947, 0.4452, 0.4234, 0.4005, 0.3895 at 9 to 13 bits; on `blk.0.attn_q.weight` of `model-f16n`: 0.9028, 0.8023, 0.7456, 0.6562 at 10 to 13 bits. Blocks at once per SM: min(floor(65,536 / (256 x 48)) = 5, 96 KiB / shared). 14 bits does not fit the 48 KiB per block of this GPU and is not built.

Per token, last round of each process, medians over 8 processes in turn, all weights coded, against 12 bits at 24 blocks.

- W1. BF16: the best of 10 bits at 24 or 30 blocks is 0.96-1.04x; I expect no gain above noise.
- W2. BF16: 11 bits at 30 blocks is 0.95-1.02x, and the best of the sizes tried.
- W3. BF16: 9 bits at 30 blocks is slower than 10 bits at 30 blocks.
- W4. BF16: 13 bits at 12 blocks is at least 1.05x: the 12 blocks cost more than 3% fewer iterations gain.
- W5. `model-f16n`: 13 bits at 12 blocks is at most 0.95x, against the 3.17x of section 35. It stays at least 2.5x `mmv_f16`, so this is not the main cause of that cost.
- W6. `LLAMA_IDX8_CHECK=1`: 0 wrong over 197 tensors at each size, all tensors fused. A mutant of the table at another size gives wrong weights.

Results of the table-bits series, added 2026-11-06 (`results/generation/round24/table.txt`, `run_aa.log`). Measured, one GTX 1050 Ti, 8 processes in turn. This is a second series named W; W1-W4 above it belong to an earlier one, and in the next lines W means this one.

- W1 held: 10 bits at 30 blocks 0.967x, at 24 blocks 1.049x.
- W2 half: 11 bits at 30 blocks is the best, at 0.945x, just past the 0.95 end of the range.
- W3 held: 9 bits at 30 blocks 1.020x.
- W4 held: 13 bits at 12 blocks 1.420x.
- W5 half: 13 bits at 12 blocks 0.949x and 2.97x `mmv_f16`, as written. Its reading, that this is not the main cause of the 3.17x, is wrong: 11 bits at 30 blocks, not predicted, is 0.637x, 37.20 against 58.42 ms, 1.995x `mmv_f16`. Lookups do not explain this; the model has 11 bits with more iterations than 12.
- W6 held: 0 wrong over 197 tensors at each size on both files tried; the mutant at 10 bits gives 214,483,053 wrong.

### Why a smaller table gains so much on `model-f16n` (written 2026-11-06, after that table, before these runs; committed on its own)

Hypothesis: on `model-f16n` the slow table has more rows, so at 12 bits fewer blocks than launched fit at once, about 3 per SM against 24 launched; blocks that wait load their tables again, and a smaller table lifts the limit. Same measure: median over 6 processes in turn.

- X1. `LLAMA_IDX8_SHAPE` shows shared memory above 24 KiB on most tensors of `model-f16n` at 12 bits, and at most 24 KiB on `model-bf16`.
- X2. `model-f16n` at 12 bits: 18 blocks is at most 0.85x 24 blocks.
- X3. `model-f16n` at 11 bits: 36 and 48 blocks are within 0.98-1.10x of 30, as registers limit it to 5 per SM.
- X4. `model-bf16` at 11 bits: 36 blocks is at least 0.99x of 30.
- X5. Threads 128 at 11 bits and 60 blocks is at least 1.0x threads 256 at 30 blocks, on `model-bf16`.
- X6. `model-f16`, 11 bits at 30 blocks: 0.90-1.00x of 12 bits at 24.

Results of X1-X6, added 2026-11-06 (`results/generation/round25/table.txt`, `shape_*.txt`, `run_ab.log`). Measured, one GTX 1050 Ti, 6 processes in turn.

- X1 held. `model-f16n` at 12 bits: 169 of 197 tensors at 25,088-26,624 bytes, the others 23,808-24,832. `model-bf16`: at most 23,808.
- X2 held: 18 blocks 0.764x 24 blocks, 45.04 against 58.93 ms.
- X3 missed: 36 blocks 1.239x and 48 blocks 1.103x of 30, at 11 bits. Blocks past what fits cost more than I expected; they are not neutral.
- X4 held: 36 blocks 1.187x of 30.
- X5 held: threads 128 at 11 bits and 60 blocks 1.346x threads 256 at 30 blocks.
- X6 held: 0.943x.

### Blocks launched by the rule (written 2026-11-06, after that table, before these runs; committed on its own)

Below Volta the kernels in groups of 16 now read a table of 11 bits and launch min(32, floor(65,536 / (T x 48)), floor(96 KiB / shared)) blocks per SM, per tensor. Same measure, 6 processes in turn, against 12 bits at 24 blocks.

- Z1. `model-bf16` 0.92-0.96x, `model-f16` 0.92-0.96x, `model-f16n` 0.62-0.68x; same tokens. `LLAMA_IDX8_CHECK=1` 0 wrong on all three, with a build for sm_61, 80, 86, 89, 90 as well as for sm_61 alone; `LLAMA_IDX8_SHAPE` shows 18 or 30 blocks by shared memory, as the rule says.
- Z2. In a build for several architectures the sm_61 kernel uses 2,048 entries and the sm_80 kernel 4,096.
- Z3. `__launch_bounds__(256, 6)` caps the kernels at 42 registers or fewer, and at 11 bits and 36 blocks: at most 0.97x of the default on `model-bf16`, if stack accesses stay at 0. If there is stack, it is slower than the default.

Results of Z1-Z3, added 2026-11-06 (`results/generation/round26/table.txt`, `run_ac.log`). Measured, one GTX 1050 Ti, 6 processes in turn.

- Z1 half. `model-f16n` 0.631x, slightly past the range on the good side. `model-bf16` 0.971x and `model-f16` 0.976x, not 0.92-0.96x; on `model-bf16` 30 blocks on every tensor gave 0.931x the same day. The 28 tensors at T of 192 get 36-42 blocks by the rule, and I read this as the rule overshooting there; not shown yet. 0 wrong on all files; 2 of them also in the build for 5 architectures. Same tokens.
- Z2 held, read from immediates: sm_61 has 0x7ff or 0x800, sm_80-90 have 0xfff or 0x1000.
- Z3: registers and stack not read, as the tool filters by kernel name and missed these. At 36 blocks 0.861x, 22.51 ms, 1.198x `mmv_bf16`, well past the at most 0.97x predicted. At 30 blocks with the same kernel 0.932x. On `model-f16n` at 30 blocks 0.627x, against the default's 0.631x.

### Fewer registers, more blocks (written 2026-11-06, after that table, before these runs; committed on its own)

Same measure, 6 processes in turn. Occupancy n means `__launch_bounds__(256, n)`.

- Y1. Occupancy 6 at 11 bits: registers at most 42 and 0 stack accesses on both kernels.
- Y2. `model-bf16`, occupancy 7 and 10 bits at 42 blocks: 0.97-1.05x occupancy 6, 11 bits, 36 blocks. Occupancy 8 at 48 blocks is slower than that, with stack accesses.
- Y3. Capping at 6 per SM, so the tensors at T of 192 run 36 blocks and not 42, gains at least 1% over the rule at occupancy 6 and 11 bits on `model-bf16`.
- Y4. `model-f16n` at occupancy 6 and 10 bits, 36 blocks: 0.95-1.05x occupancy 6, 11 bits, 30 blocks.

Results of Y1-Y4, added 2026-11-06 (`results/generation/round27/table.txt`, `run_ad.log`). Measured, one GTX 1050 Ti, 6 processes in turn.

- Y1 held: 40 registers, 0 stack accesses on both kernels.
- Y2 half. Occupancy 7 falls to 32 registers with 21 stack accesses, so 7 and 8 are the same kernel: at 42 blocks 1.130x, not 0.97-1.05x of the 22.49 ms of occupancy 6 at 36 blocks. At 48 blocks 1.119x, slower with stack: held.
- Y3 missed, and the reading under Z1 goes with it: at occupancy 6 the rule, with 42 blocks on most tensors at T of 192, is 22.32 ms, and capped at 6 per SM 22.49. Why 48 registers at the same 42 blocks did worse is not located.
- Y4 held: 37.12 against 36.61 ms, 1.014x.

### Final default below Volta (written 2026-11-06, before this run; committed on its own)

11 bits, occupancy 6, blocks by the rule at 40 registers. Against 12 bits at 24 blocks and against each file's plain `.gguf`, 8 processes in turn.

- Y5. Time / old: `model-bf16` and `model-f16` 0.84-0.88x, `model-f16n` 0.60-0.65x. Time / `.gguf`: 1.15-1.25x on the first two, 1.85-2.05x on `model-f16n`. Same tokens. 0 wrong on all three in the build for sm_61 and in the build for 5 architectures. A mutant reading one table bit fewer gives wrong weights. KLD against llama.cpp on `model-f16` and `model-bf16` at the level of section 35's: -0.00000 mean difference at this printing.

Result of Y5, added 2026-11-06 (`results/generation/round28/table.txt`). Held on all parts: 0.853x, 0.852x, 0.624x; 1.192x, 1.198x, 1.957x; same tokens; 0 wrong in both builds; the mutant 452,414,750 wrong; KLD -0.00000.

### The fused kernel's rare paths (written 2026-11-06, before these builds; committed on its own)

Section 39: code that never runs, inside a tile's loop, cost `mmv_bf16` 1.03-1.09x. The fused kernel keeps its slow lookup inside the loop over groups, taken on about 0.2% of lookups, estimate. Against the default of section 40, 8 processes in turn, `model-bf16`.

- AF1. `__builtin_expect` on the fast path shortens the loop over groups below 1,656 bytes by at least 300 bytes in the disassembly; if not, the compiler ignores it here.
- AF2. Slow lookup in a `__noinline__` function: loop over groups at most 1,200 bytes; 0.97-1.01x, exact. Registers stay at 40 or the kernel drops a block per SM and is slower.

Results of AF1-AF2, added 2026-11-06 (`results/generation/round29/run_af.log`). Measured, one GTX 1050 Ti, 8 processes in turn.

- AF1 missed: `__builtin_expect` leaves the loops the same size, 1,664 bytes; 0.995x. The compiler ignores it here.
- AF2 half: a `__noinline__` slow lookup takes the loop to 1,472 bytes, not at most 1,200; time 1.002x, in the range; 40 registers; 0 wrong. No gain, so both are out of the patch; run_af.sh ran on the patch of commit 26c42b6.

### Input copies, and the two levels of one binary (written 2026-11-06, before these runs; committed on its own)

Section 32 has host copies of inputs at 0.68 ms per token. In the scheduler each user input waits on the backend, then `set_tensor` queues it and waits on the stream again, with the GPU idle. Same measure, 8 processes in turn.

- AG1. About 3 to 6 inputs per token at batch 1 (`LLAMA_GQZ_COPYLOG`), each with most of its time in the waits, not in bytes: under 64 KiB each except possibly the attention mask.
- AG2. `LLAMA_GQZ_INPUT_ASYNC`, queued without those waits: at most 0.985x on `model-bf16.gguf` and on Llama-3.2-1B Q8_0, a gain of 0.3 ms or more per token. Same tokens. Layer dumps `cmp`-equal to the waits' at 2 tokens; a perturbed run differs, so the comparison can fail.
- AG3. Exploratory, no prediction: `LLAMA_PROF` over 10 processes on `model-bf16.gguf`, to see in which part of a token the slow level of section 39 falls.

Results of AG1-AG3, added 2026-11-06 (`results/generation/round30/table.txt`, `run_ag.log`). Measured, one GTX 1050 Ti, 8 processes in turn.

- AG1 half: 7 inputs per token at batch 1, not 3 to 6. Up to 4,096 bytes, and the waits are the time: 41-115 us each with them, 1-26 us without. Held on where the time is.
- AG2 half: 0.991x on `model-bf16.gguf`, 0.987x on Llama-3.2-1B Q8_0, 0.993x all coded; 0.18, 0.20, 0.16 ms, not 0.3. Same tokens; layers `cmp`-equal, and the perturbed run differs. On by default now on CUDA.
- AG3: the slow level did not come as in section 39: last rounds 18.66-18.79 ms on all 10 processes. It showed in 2 single rounds that are not the last, 20.41 and 20.27 ms, with the process's other rounds at 18.7. So it is not fixed per process, which goes against memory placement per process, the hypothesis of section 39. Not located.

### Default with queued inputs, and what is left of the fused kernel (written 2026-11-06, before these runs; committed on its own)

- AH1. With a prompt of 512 tokens at batch 512, where inputs are larger, layers `cmp`-equal with `LLAMA_GQZ_INPUT_ASYNC=0` on `model-bf16.gguf`. Same KLD against llama.cpp at batch 1. Same tokens on 8 quantized files as without.
- AH2. `LLAMA_IDX8_PHASE` on `blk.1.` tensors at the new default: whole / `mmv_bf16` at most 1.35x on the 1 M weights and above; empty launches at most 12 us, so at most 2.4 ms per token over 197 launches. I expect the empty launch, tables included, to be about half of what is left of the cost above `mmv_bf16`.

Results of AH1-AH2, added 2026-11-06 (`results/generation/round31/run_ah.log`, `phase.log`). Measured, one GTX 1050 Ti.

- AH1 held: 512 tokens at batch 512 `cmp`-equal, and a perturbed run differs; KLD -0.00000; same tokens on 8 quantized files with and without.
- AH2 half. Whole / `mmv_bf16` 1.15-1.29x: held. Empty launches 5.87-13.21 us, one past the 12: missed narrowly. The half: missed. Whole minus `mmv_bf16` is 18.5-19.7 us at 3 M weights, 14.7-16.6 at 2 M and 5.6-7.4 at 1 M, about 6.4 us per million with an intercept near 0, so what is left is per weight, and `mmv_bf16`'s launch is not separated from the empty one. This is decoding, not tables or launches.

### Row scales read once in the k-quant `mmq` (written 2026-11-06, before this build; committed on its own)

Q6_K and Q4_K `mmq` kernels on DP4A read each row's scale inside the loop over K. Hoisted out, the arithmetic is the same. Same batched-bench as `run_y.sh` at J 16 to 64, and prompts of 512, 6 processes in turn, one Q6_K and one Q4_K_M file, against the build without.

- AI1. Layers `cmp`-equal at a prompt of 512 on both files, against a perturbed run that differs. If the base is not `cmp`-equal with itself on these files, the test says nothing, and I report that.
- AI2. Code at J 64 falls by at least 3%; registers stay, or the kernel loses blocks. Time at most 0.99x on prompts of 512 and at 48-64 columns, at most 1.01x elsewhere.

Results of AI1-AI2, added 2026-11-06 (`results/generation/round32/run_ai.log`). AI1 did not run: my script used `$f_` for `$f` and the commands failed with exit 1, shown in the log; since the change is dropped, I did not repeat it. AI2 missed: code at J 64 moves by at most 64 bytes, not 3%: the compiler already holds these values. Time 0.991-1.011x at 16-64 columns and about 1.00x on prompts of 512. Out of the patch; run_ai.sh ran on the patch of commit 7423a60.

### Q5_K at one warp (written 2026-11-06, before this run; committed on its own)

Section 37 left Q5_K in the list of one warp without measuring it alone. Two files quantized here from `model-f32.gguf`, Q5_K_M and Q5_K_S, with and without Q5_K in that list, 6 processes in turn.

- AJ1. One column: 0.70-0.95x. Columns 2 to 8: 0.70-1.00x. Same tokens at one column. If a cell at 2 to 8 columns is past 1.03x, Q5_K leaves the list above that width.

Result of AJ1, added 2026-11-06 (`results/generation/round33/table.txt`). Half. One column 0.715x and 0.709x; columns 2 to 8: 0.786-0.929x; 16 columns 0.999x and 1.002x. In range. Tokens are not the same: each variant has its own, stable, as on other quantized files (section 36); I should not have predicted equal tokens. Q5_K stays in the list.

### Q5_K handover and threads (written 2026-11-06, after that table, before this run; committed on its own)

At 6 to 8 columns Q5_K gains less than other k-quants, and it has llama.cpp's handover. Against the list as it is (q5on), 5 processes in turn.

- AK1. Q5_K to `mmq` from 4 columns (`ne11 <= 3`, as Q6_K and Q4_K): 0.80-1.00x at 4 to 8 columns, same at 2 and 3.
- AK2. And threads 128 up to J 32: at most 0.97x of that at 16 and 32 columns, and at 8.

Results of AK1-AK2, added 2026-11-06 (`results/generation/round34/table.txt`, `run_ak.log`, which holds a first attempt that did not build: my `sed` added a duplicate case in 4 other switches). 5 processes in turn.

- AK1 half. `mmq` at threads 256 against one-warp `mmvq`: 1.139x and 1.175x at 4 columns, past the range; 1.00x at 6; 0.83x and 0.82x at 8. 2 and 3 columns about the same.
- AK2 half. Threads 128 against threads 256: at 8 columns 0.943x and 0.917x, at 16 0.928x and 0.898x, at 32 0.986x and 0.970x; the first of those at 32 misses.

With threads 128 up to J 32, against the list before: 4 columns 1.07-1.08x, 6 columns 0.92-0.94x, 8 columns 0.76-0.79x, 16 columns 0.90-0.93x, 32 columns 0.97-0.99x. So Q5_K goes to `mmq` from 5 columns, and 5 was not measured.

### Q5_K, confirmed (written 2026-11-06, before this run; committed on its own)

- AK3. New default, against `q5on`, 5 processes in turn: 5 columns 0.90-1.05x; other cells as just listed, within 0.03; 4 columns about 1.00x, since it stays on `mmvq`.

Result of AK3, added 2026-11-06 (`results/generation/round35/table.txt`). Held: 5 columns 0.999x and 1.009x; 4 columns 1.005x and 1.013x; the others within 0.03 of the list.


### llama.cpp on the Intel HD Graphics 500, baseline (written 2026-11-07, before building it; committed on its own)

The author asked for the port of the path to Intel. Machine: Celeron J3455, HD Graphics 500 (Gen9, 12 EUs, 750 MHz, 64 KiB local memory), NEO 24.35, shared with other services. llama.cpp's OpenCL backend, built elsewhere for SSE 4.2. Qwen3-0.6B F16, since `ggml-opencl` has no BF16 product: the path starts from `model-f16.gguf`. Estimates, from the earlier decoder speeds on this GPU.

- IN1. The backend runs this GPU at `-ngl 99`, with all layers placed, and generates tokens; greedy tokens may differ from the GTX 1050 Ti's.
- IN2. 150-600 ms per token at `-ngl 99`, against 400-1,500 ms on 4 CPU threads with the GPU hidden; the GPU is at least 1.5x faster.
- IN3. MUL_MAT is above half of GPU time, as on the GTX 1050 Ti (71%).

Results of IN1-IN3, added 2026-11-07 (`results/intel/out_in1/run_in1.log`, `in1_first_run/transcribed.txt`, `in3/kernels.txt`). Measured, one HD Graphics 500, shared machine.

- IN1 missed at first: `kernels/mul_mm_q4_k_f32_l4_lm.cl` does not compile on NEO under OpenCL 3.0, an address space error in a line that the Q5_K kernel next to it has right, and the backend stops at load. So this llama.cpp commit does not start on this GPU. Fixed in our patch; of 183 kernels this is the one real failure (`cl_compile_all.py`; 34 others need defines that the backend passes, and I did not check each). After that it runs, all layers placed.
- IN2 held: 250-256 ms per token against 811-824 ms on 4 CPU threads, 3.2x. Same tokens on both.
- IN3 held, narrowly, and the rest is the finding: MUL_MAT 52.6%, flash attention 45.2%, of 241.9 ms in kernels at one token.

### Kernels for Gen9 (written 2026-11-07, after that table, before these runs; committed on its own)

Same measure, 3 processes in turn, `model-f16.gguf`, ms per token at the last round, with kernel times from a profiling build. Two findings from reading the kernels: the product does one scattered load per lane per value; attention ends each head with 6 barriers on local memory per vector, and reads Q from local memory per use.

- IN4. `GQZ_CL_1ROW=1`, block reads of 128 values per hardware thread: MUL_MAT from 127 ms to at most 90.
- IN5. `GQZ_CL_FA=1`, sub-group reductions: attention from 109 ms to at most 70.
- IN6. `GQZ_CL_FA=3`, also Q in registers: at most 90% of `GQZ_CL_FA=1`, if the compiler keeps it uniform; else it spills and is slower.
- IN7. Together, at most 170 ms per token. Tokens as before or differing only by rounding: KLD against the plain build at batch 1 below 0.0001.

Results of IN4-IN7, added 2026-11-07 (`results/intel/out_in2/run_in2.log`, `out_in2/p_*`; `out_in2_failed_compile/` holds the first attempt: Gen9 has no block reads in SIMD32, and I left out an `#else`). Measured, one HD Graphics 500, 3 processes in turn.

- IN4 missed: block reads, in SIMD16, take MUL_MAT from 134 to 129 ms in the same run, not to at most 90. 1.19 GB of weights in 127 ms is 9.4 GB/s, so I read this as memory bandwidth, a hypothesis not tested directly.
- IN5 held, past the mark: attention 110 to 40.5 ms; 250.5 to 180.4 ms per token. Same tokens.
- IN6 missed: Q in registers takes attention back to 88 ms, so the compiler does not keep it uniform, or it spills. Left off.
- IN7 half: 180 ms per token with `GQZ_CL_FA=1` alone, under 170 not reached, and the "together" I wrote included the slower setting. KLD did not run: my script passed `--no-mmap`, which that tool rejects.

### idx8 kept coded on the HD 500 (written 2026-11-07, before building it; committed on its own)

Attention reductions and block reads are now the default on Intel. `idx8_fused.cl`, F16, SIMD16, one block of 64 weights per lane, tables in global memory, and a table of each block's first bit, which costs 4 bytes per 64 weights. On `model-f16-idx8.gguf`, `LLAMA_IDX8_CL=1`. Estimates: the earlier OpenCL decoder reached 867 M weights per second here (`idx8-kernels/intel`), against about 4.7 G for this product.

- IN8. `LLAMA_IDX8_CHECK=1`: each weight through products by basis vectors, 0 wrong over all coded tensors, zero signs and flushed values counted apart. A mutant kernel gives wrong weights.
- IN9. 350-900 ms per token, 2-5x plain F16 at about 176 ms. Peak RSS at least 300 MiB lower. Decoding is what costs: this path is for memory, not speed, on this GPU.
- IN10. Tokens equal or differing only by rounding: KLD against plain F16 at batch 1 below 0.0001.

Results of IN8-IN10, added 2026-11-07 (`results/intel/out_in3/run_in3.log`, `check_lines.txt.gz`). Measured, one HD Graphics 500, 5 processes in turn.

- IN8 held: 197 tensors, 595,984,384 weights, 0 wrong, 206 zero signs, 0 flushed. The mutant at 3 tensors: 160,465,351 of 161,873,920 wrong.
- IN9 held: 618-620 ms per token against 179-181 ms, 3.44x; peak RSS 1,749,6xx KiB against 2,065,044-2,089,336, about 335 MiB less. The kernel is 92.6% of GPU time.
- IN10 held: same tokens; KLD -0.00000 at this printing, and -0.00000 for F16 against itself.

### A faster fused kernel on Gen9 LP (written 2026-11-07, before these builds; committed on its own)

Compile options by `GQZ_CL_IDX8_OPTS`. Hypothesis from the device's class, not checked in its documents: 64-bit integers are emulated on this GPU, and the bit buffer and the symbol buffer are 64-bit. Against the kernel of IN9, 3 processes in turn, ms per token at the last round.

- IO1. `GQZ_U32`, bit buffer and symbol buffers in 32-bit words: at most 0.85x. 0 wrong on 3 tensors.
- IO2. `GQZ_SM32`, sign and mantissa by 2 aligned 32-bit reads and not `vload8` of bytes: at most 0.97x.
- IO3. `GQZ_X4`, weights' vector by 2 aligned `float4` and not `vload8`: at most 0.99x.

Results of IO1-IO3, added 2026-11-07 (`results/intel/out_io/run_io.log`). Measured, one HD Graphics 500, 3 processes in turn, last rounds, against 619.3-621.8 ms.

- IO1 missed: 32-bit buffers 605-607 ms, 0.977x, not at most 0.85x. So 64-bit integers are not what costs here. 0 wrong on 3 tensors.
- IO2 held, past the mark: 2 reads of 32 bits and not `vload8` of bytes: 545-546 ms, 0.88x.
- IO3 about 1.00x: 618-622 ms; at most 0.99x missed.
- All three 530-531 ms, 0.855x, 0 wrong on 3 tensors, same tokens.

### One read per group (written 2026-11-07, after that table, before these builds; committed on its own)

A read message per lane seems to be the cost. Against all three of IO1-IO3, at 530 ms, 3 processes in turn.

- IP1. `GQZ_SM64`, sign and mantissa by one aligned 64-bit read: at most 0.97x.
- IP2. `GQZ_X8`, the vector by one aligned `float8` read: at most 0.98x. Requires the row aligned to 32 bytes, which a graph tensor is expected to be.
- IP3. Groups of 16 weights instead of 8, `GQZ_G16`, halving the reads of sign, mantissa and vector: at most 0.95x. 0 wrong.

Results of IP1-IP3, added 2026-11-07 (`results/intel/out_ip/run_ip.log`). Measured, one HD Graphics 500, 3 processes in turn, last rounds, against 531.6-533.2 ms.

- IP1 missed: one 64-bit read 529.9-550.7 ms, no gain.
- IP2 missed: one `float8` read 529.8-533.7 ms, no gain.
- IP3 held, narrowly: groups of 16, 505-507 ms, 0.95x. 0 wrong on 3 tensors. The kernel is now this variant alone; the other branches are out, and `run_ip.sh` ran on the patch of commit efe2782.

### The final state on the HD 500 (written 2026-11-07, before this run; committed on its own)

Against llama.cpp's kernels of the same commit (`GQZ_CL_FA=0 GQZ_CL_1ROW=0`), `model-f16.gguf`, 5 processes in turn.

- IQ1. New kernels on plain F16: 0.70-0.74x. All weights coded: 1.9-2.2x llama.cpp's, 2.7-2.9x new kernels, peak RSS about 335 MiB below F16 with new kernels.
- IQ2. 0 wrong over all 197 tensors; the mutant gives wrong weights. KLD -0.00000 for both at batch 1, against llama.cpp's kernels.
- IQ3. A Q5_K_M file runs at 0.75-0.90x with the attention change: its product is not touched, and attention is a smaller share... of a smaller product is not known here, so this one is a guess.
- IQ4. Prompt of 128 tokens, one launch per column on the coded path: at most 8x plain F16, since batches of columns have no kernel here.

Results of IQ1-IQ4, added 2026-11-07 (`results/intel/out_iq/table.txt`, `run_iq.log`). Measured, one HD Graphics 500, shared machine.

- IQ1 held: new kernels 0.716x, 179.40 against 250.59 ms; all coded 2.018x llama.cpp's and 2.818x new kernels, 505.63 ms; peak RSS 331 MiB below F16. Same tokens.
- IQ2 held: 197 tensors, 595,984,384 weights, 0 wrong, 206 zero signs, 0 flushed, on the final kernel; the mutant 160,465,351 of 161,873,920 wrong on 3 tensors; KLD -0.00000 for both.
- IQ3 held: Q5_K_M 0.844x, 2 processes only, and I had called this a guess.
- IQ4 missed narrowly: a prompt of 128 tokens 45.39 s against 5.45 s, 8.32x, not at most 8x.

### BF16 kept as BF16 on the HD 500 (written 2026-11-07, before building it; committed on its own)

The author asked for a kernel so that BF16 works on Intel. Correction to `RESULTS.md` section 43: `ggml-opencl` does accept BF16 files, by converting weights to F16 at load, not as written there. F16 has 5 exponent bits and BF16 8, so conversion changes weights. New: 2-D BF16 weights stay as they are, with a BF16 form of the one-row and the tiled kernels, and of `idx8_fused.cl`. `model-bf16.gguf` and `model-idx8.gguf`, 5 processes in turn; the reference for values is the same file on 4 CPU threads, which has no conversion.

- BF1. Plain, kept as BF16: 0.95-1.03x the conversion to F16, which ran at about 180 ms.
- BF2. KLD against the CPU at batch 1: conversion above kept as BF16 by at least 3x, if conversion has a measurable effect at all at this printing. Tokens may differ.
- BF3. All coded: 470-540 ms per token; 0 wrong over 197 tensors with BF16's values; a mutant gives wrong weights.
- BF4. A prompt of 128 tokens, kept as BF16: within 1.10x of the conversion, with the tiled kernel.

Results of BF1-BF4, added 2026-11-07 (`results/intel/out_bf/table.txt`, `run_bf.log`, `loss_and_mutant.txt`). Measured, one HD Graphics 500, 5 processes in turn.

- BF1 held: kept as BF16 181.63 ms against 178.56 converted, 1.017x, slower.
- BF2 missed: KLD against the CPU 0.00006 on both, and on all coded 0.00006, with the CPU against itself 0.00000. So what separates them from the CPU is the GPU, not the conversion. What was wrong: I wrote that conversion changes weights as if that mattered here. It changes 98,340 of 595,984,384, 0.0165%, none above 7.6e-6 in magnitude, 377 of them to zero. BF16's 7 mantissa bits fit F16's 10 wherever the exponent fits.
- BF3 held: 512.55 ms; 197 tensors, 595,984,384 weights, 0 wrong, 0 zero signs, 0 flushed; a mutant 161,873,920 of 161,873,920 wrong on 3 tensors.
- BF4 held: a prompt of 128 tokens 5.60 s against 5.40 s, 1.037x. All coded 46.15 s, 8.54x.

The plain kernels were not covered by that mutant: a further one, values one bit off in place, gives tokens all 0 at both prompt sizes, against the real tokens. As it gains nothing measurable and costs 1.017x, keeping BF16 is off by default after this run (`GQZ_CL_BF16=1`); `run_bf.sh` ran with it on by default, on the patch of commit before this one.

### Ideas from Strata on the GTX 1050 Ti (written 2026-11-07, before building them; committed on its own)

Source, licence and what was taken: `ATTRIBUTION.md`. Their numbers are on other Pascal GPUs. 6 processes in turn, median of the last round per process, Qwen3-0.6B, on the patch as it stands (`mmv_bf16` about 18.5 ms, all coded about 22.2).

- AM1. A row's sum by shuffles, no shared memory and no barrier per tile, when a row fits a warp (`GQZ_SHFL`): `mmv_bf16` and `mmv_f16` at most 0.97x. The sum's order changes, so tokens may differ by rounding on other files; on this one I expect the same.
- AM2. The same in the fused kernels: at most 0.97x on BF16 all coded. 0 wrong.
- AM3. The fused table read from global memory (`GQZ_FUSED_GLOBAL_TABLE`) at 11 bits: 0.95-1.05x. This frees 8 KiB per block, which registers then limit, not shared memory: no more blocks on BF16.
- AM4. Global table at 12 bits, which costs no shared memory: at most the 11-bit global one, 0 wrong. Shuffles on top are the best of the five on BF16 and on `model-f16n`.
- AM5. Prompts by size, F16 against F32, 128 to 4,000 tokens, in llama.cpp's own path: the ratio moves by at least 1.2x between sizes, if this GPU and cuBLAS 12.6 have the choice of kernel Strata measured on a P40 with 12.4. If it stays within 1.1x, this does not apply here.

Results of AM1-AM5, added 2026-11-07 (`results/generation/round36/table.txt`, `run_am.log`). Measured, one GTX 1050 Ti, 6 processes in turn.

- AM1 missed: shuffles slow the floor kernels, `mmv_bf16` 1.040x, `mmv_f16` 1.050x. At threads 32 a block is one warp, so its barrier does little, and the kernels' code grows. Dropped there.
- AM2 held: fused on BF16 0.952x, 21.35 against 22.42 ms; 0 wrong on all 197 tensors.
- AM3 missed: the table from global memory at 11 bits 1.196x, not 0.95-1.05x. Strata's finding on a P100 does not carry over to this GTX 1050 Ti and this kernel.
- AM4 missed: global at 12 bits 1.202x; with shuffles 1.191x on BF16, 1.138x on `model-f16n`. The best of the five is shuffles alone. Shuffles alone were not run on `model-f16n`.
- AM5 missed: F16 / F32 by prompt size 1.153x at 128 tokens, falling to 1.007-1.015x at 3,072-4,000, no two levels over the 14 sizes tried, against the many Strata sampled. Conversion's cost, by the look of it. So at these sizes that choice of kernels does not show here. Not asked but in the same table: all three files are slower per token at 896 than at 1,024, 0.77-0.79 against 0.65-0.68 ms, not located.

### Shuffles in the fused kernels, as the default below Volta (written 2026-11-07, before this run; committed on its own)

Sums by shuffle in the kernels in groups of 16, on rows of up to 32 blocks, power of 2, one pass; the rest of `run_am.sh`'s variants out of the patch. Their shared memory falls by 4 bytes per thread, so some tensors of `model-f16n` may take another block per SM by the rule. 8 processes in turn.

- AN1. Against the build before: BF16 and F16 0.93-0.97x; `model-f16n` 0.92-0.98x. Same tokens.
- AN2. 0 wrong on all 197 tensors of the 3 files. A mutant that stops the reduction one step early gives wrong weights. KLD against llama.cpp at batch 1 -0.00000.

Results of AN1-AN2, added 2026-11-07 (`results/generation/round37/table.txt`, `run_an.log`, `run_ao.log`). Measured, one GTX 1050 Ti, 8 processes in turn.

- AN1 held: BF16 0.957x, F16 0.961x, `model-f16n` 0.923x. Same tokens.
- AN2 held: 0 wrong on all 197 tensors of the 3 files, and on `model-f16n` in the build for 5 architectures; the mutant 253,951,905 wrong; KLD -0.00000 on BF16 and F16.

### What dequantizing takes on the cuBLAS path (written 2026-11-07, before this run; committed on its own)

Section 37 has dequantizing and cuBLAS at 1.5-5.2x `mmq`, not separated. Strata (`ATTRIBUTION.md`) has its dequantization at 10 GB/s on Q6_K on a P40, and 227 GB/s with a wider kernel, not reproduced. `LLAMA_MMQ_OFF=1`, prompts of 512 tokens, one GTX 1050 Ti, 3 files, with a wait around each part. Estimates: Qwen2.5-1.5B has about 1.5 G weights.

- AP1. Dequantizing is at least 25% of the prompt's time on Q6_K, and less on Q4_K_M and Q8_0.
- AP2. Taking dequantizing away entirely, cuBLAS is within 1.05x of `mmq` on Q6_K at prompts of 512, and so the wider kernel is worth porting. If the prompt without dequantizing stays above 1.15x `mmq`, it is not, at this size.

Results of AP1-AP2, added 2026-11-07 (`results/generation/round38/table.txt`, `run_ap.log`). Measured, except what is marked as an estimate; one GTX 1050 Ti, 3 processes in turn.

- AP1 half: Q6_K at 512 tokens 10.4%, not at least 25%; at 128 tokens 25.6%. Less on Q4_K_M and Q8_0: missed, they are higher, 14.5% and 13.4% at 512. IQ4_XS 19.0%.
- AP2, second branch: without dequantizing at all, cuBLAS would still be 1.39x `mmq` on Q6_K at 512 tokens (estimate, its time without that share), 1.46-1.84x on the others. So the wider kernel is not worth porting for this.

### Keeping the GPU busy, and what attention takes in prompts (written 2026-11-07, before this run; committed on its own)

Miner Llama reports higher clocks and less time per token with a low-priority thread on P106 cards, on one lane of PCIe 1.0 (`ATTRIBUTION.md`). Section 39 logged 1,683-1,695 MHz here under load, at 1 Hz. One GTX 1050 Ti, 6 processes in turn.

- AQ1. All layers on the GPU, generation at batch 1: 0.98-1.01x on `model-bf16.gguf`, Llama-3.2-1B Q8_0, Gemma-2 Q4_K_M; the clock is already high. The two levels of section 39 stay.
- AQ2. All coded: 1.00-1.03x, as one thread takes room in an SM where blocks already fill what fits.
- AQ3. Llama-3.1-8B Q4_K_M with 10 layers on the GPU, where the GPU waits on the CPU most of a token: at most 0.97x.
- AQ4. At a prompt of 512 tokens, attention is under 30% of the node time on Q6_K, Q4_K_M and BF16 (a wait after each node, so read shares only). Above 30% a kernel for our shapes is worth writing. Miner Llama's takes heads of 128 or 256 and 8 query heads per KV head, which these models do not have (from `fattn-tile-pascal.cuh`), and stock already limits keys by the mask (`KV_max`).


Results AQ (2026-11-07, RESULTS.md section 47). The run was stopped after round 1.
- AQ1: missed. 364-498x slower with keep-alive, not 0.98-1.01x. The assumption that a low-priority one-thread kernel shares the GPU with the model was wrong here.
- AQ2: not measured (stopped before the all-coded run with keep-alive); by AQ1, not expected to hold.
- AQ3: not measured (same reason).
- AQ4: held. Attention 9.7%, 10.4% and 20.0% of the prompt node time.

## AR. Attention's share of longer prompts (2026-11-08, before the run)

One GTX 1050 Ti, same files and profiler as section 47 (`LLAMA_PROF=1 GGML_CUDA_PROF=1`, a wait after each node, shares only), `-c 4096 -ub 512`, prompts of 512, 1,024, 2,048 and 4,000 tokens. From 512-token shares, scaling attention as the square of the length and the rest linearly, attention efficiency per operation held:
- AR1. At 1,024 tokens attention is 15-21% of node time on Q6_K and Q4_K_M, 28-38% on BF16.
- AR2. At 2,048: 25-35% on Q6_K and Q4_K_M, 40-55% on BF16.
- AR3. At 4,000: 38-55% on Q6_K and Q4_K_M, 58-72% on BF16.
- AR4. Attention time of the whole prompt grows 12-19x from 512 to 2,048 tokens (16x if purely quadratic; the mask limit `KV_max` keeps it near that).
If AR2 holds, an attention kernel twice as fast would cut a 2,048-token prompt by 12-17% on the quantized files and 20-27% on BF16 (estimate).

Results AR (2026-11-08, RESULTS.md section 48).
- AR1: missed. 13.5% and 13.6% (predicted 15-21%), BF16 27.0% (28-38%).
- AR2: missed. 19.5% and 20.3% (25-35%), BF16 35.3% (40-55%).
- AR3: missed. 28.3% and 29.3% (38-55%), BF16 47.7% (58-72%).
- AR4: missed. 8.6-9.2x (12-19x). The wrong assumption, shared by all four: attention's time per unit of work stays constant with length. It falls, about 1.7x from 512 to 2,048 tokens.

## AS. Scanning the causal mask on prompts of 512-token batches (2026-11-08, before the run)

Change (`fattn-common.cuh`): on GPUs before Volta, `KV_max` is computed from 64 queries (upstream 1,024, never reached with `-ub 512`) in steps of 64 keys (upstream 256); env `GQZ_FA_SCAN_MIN`, `GQZ_FA_STRIDE`, `GQZ_FA_PB_MAX` override. One GTX 1050 Ti, Qwen2.5-1.5B Q6_K and Q4_K_M, Qwen3-0.6B BF16, `-ub 512`, prompt time without the profiler. "up" = `GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256` (upstream's behaviour).
- AS1. Exactness: KLD of the new default against "up" over a 2,048-token chunk is 0 (the skipped keys are all masked) on the three files; a mutant that drops the last 64-key step gives KLD above 0.01.
- AS2. Prompt time new / up: 0.92-0.97x on the quantized files at 512, 2,048 and 4,000 tokens; 0.87-0.94x on BF16. From section 48's fit: about 384 masked keys per query skipped, at that fit's cost per key.
- AS3. Steps of 64 against 256 (both scanning from 64 queries): 0.97-0.995x.
- AS4. `GQZ_FA_PB_MAX=1` with the new default: 0.98-1.02x (the split is not the linear cost).

Results AS (2026-11-08, RESULTS.md section 49).
- AS1: held at the precision of the stored base: mean KLD 0.000000, |KLD| ≤ 0.000053, same top 100%; mutant NaN on the three files. "KLD 0" was the wrong form for a check against a rounded base; not bit-identical.
- AS2: held. 0.953-0.966x quantized, 0.914-0.939x BF16.
- AS3: held in 7 of 9 (0.973-0.987x). Missed: Q4_K_M at 512, 0.998x, and BF16 at 512, 0.938x (steps of 64 gain more than predicted there).
- AS4: held in range (0.981-0.994x), but all nine below 1: the split costs 0.6-1.9%.

## AT. One block per output tile on large grids (2026-11-08, before the run)

Change: before Volta, when the attention grid has at least 4 waves of output tiles (`ntiles_dst >= 4·nsm·max_blocks_per_sm`), no split of the key range (`parallel_blocks` 1); `GQZ_FA_PB_MAX=-1` restores section 49's choice. Same GPU and files; "s49" = `GQZ_FA_PB_MAX=-1`.
- AT1. Prompts of 512, 2,048, 4,000 tokens, new / s49: 0.980-0.996x, as `GQZ_FA_PB_MAX=1` in section 49.
- AT2. Generation of 128 tokens after a 32-token prompt: grids of 6-16 tiles, under 4 waves of 12, so unchanged: same tokens, 0.99-1.01x.
- AT3. Exactness against upstream's behaviour over a 2,048-token chunk: as AS1 (mean KLD 0.000000, |KLD| under 0.0001, same top 100%).

Results AT (2026-11-08, RESULTS.md section 50).
- AT1: held in 3 of 9 (0.978-0.996 counted at 0.980, 0.993, 0.996); 5 faster than predicted (0.949-0.978) and Q4_K_M at 2,048 slower, 1.007x.
- AT2: tokens held; time 1.004-1.015x, Q6_K above 1.01. Same code path, so read as drift.
- AT3: missed on the Qwen2.5 files (mean KLD 0.0016 and 0.0064 against upstream). The assumption that one block per tile changes nothing past rounding held against a CPU reference (0.010860 against 0.010956); the wrong part was expecting rounding to stay invisible on quantized files.

## AU. Long prompt, long context, prompt on a long context (2026-11-08, before the run)

One GTX 1050 Ti, Qwen2.5-1.5B Q6_K and Q4_K_M, Qwen3-0.6B BF16, `-ub 512`, with sections 49-50 in. `llama-gqz-prof` gains `-depth N` (N tokens put in the memory before the timed prompt). Cases: A, a 4,096-token prompt; B, 128 tokens generated after 4,064 + 32 tokens; C, a 512-token prompt on 4,096 tokens already there. Shares from the profiler (a wait after each node), times without it. Estimates from section 48's fit and the size of the KV cache (F16: 28 KiB per position on Qwen2.5, 112 KiB on Qwen3).
- AU1. A: attention 22-28% of node time on the quantized files, 38-46% on BF16.
- AU2. B: time per token / the same with a 32-token context: 1.05-1.20x on the quantized files (attention 6-15% of node time), 1.20-1.50x on BF16 (20-35%).
- AU3. C: prompt time / a 512-token prompt from empty: 1.6-1.9x on the quantized files (attention 38-50%), 2.4-3.0x on BF16 (60-70%).
- AU4. C with upstream's behaviour (`GQZ_FA_SCAN_MIN=1024 GQZ_FA_STRIDE=256 GQZ_FA_PB_MAX=-1`) / ours: 1.01-1.04x (only the last 512 keys have a mask to skip).
- AU5. `llama-bench -d 4096` agrees with B and C within 5%.

Results AU (2026-11-08, RESULTS.md section 51).
- AU1: held. 25.5% and 26.4%, BF16 44.4%.
- AU2: held on time (1.141x, 1.168x, BF16 1.244x). Shares not used (profiler overhead in generation, section 51).
- AU3: held. 1.603x and 1.673x, BF16 2.442x; attention 41.0%, 42.5%, 61.7% (BF16 61.7% inside 60-70%).
- AU4: missed. 1.045-1.049x, above 1.04: upstream's split of keys also costs here (section 50), not only the mask.
- AU5: held on the quantized files and on C; missed on BF16 generation (14%, with a spread of ±11.25 tokens/s in llama-bench).

## AV. Parameters of the tile attention kernel for prompts (2026-11-08, before the run)

FP32 table of `fattn-tile.cuh` (used on cc 6.1), head 128, 32 columns per block (prompts); entries (threads, blocks per SM in `__launch_bounds__`, keys per step `nbatch_fa`, keys per load `nbatch_K`). Base (256, 2, 64, 64); variants: v1 (256, 2, 128, 64), v2 (256, 2, 32, 128), v3 (256, 2, 64, 128), v4 (128, 4, 64, 64), v5 (256, 3, 64, 32), v6 (512, 1, 64, 64), v7 (128, 3, 64, 128). Measured on case C of section 51 (512 tokens on 4,096) and C0 (512 from empty), 3 files, 2 processes of 3 rounds.
- AV1. Every variant builds, except possibly v6 (shared memory with 16 warps).
- AV2. The best variant's C time / base: 0.90-0.97x on BF16, 0.93-0.98x on the quantized files (attention is 62% and 41-43% of C).
- AV3. On C0 the best variant for C is within 0.98-1.02x of base.
- AV4. At least half the variants are slower than base on C (upstream chose base on some GPU).

## AW. Groups of 6 query heads for one-query attention (2026-11-08, before the run)

Change (`fattn-tile.cuh`): one query and 6 query heads per KV head take one block per KV head (6 warps, one column each; config (192 threads, 4 blocks, 64, 64)), instead of groups of 2 that read each KV head 3 times. Before Volta by default; `GQZ_FA_G6=0` is the previous path. Qwen2.5-1.5B Q6_K and Q4_K_M; Qwen3-0.6B BF16 (2 per KV head) as control.
- AW1. Exactness, perplexity in batches of 1 token over 1,024 tokens: KLD against `GQZ_FA_G6=0` at the rounding level of section 50 (mean under 0.01), and against a CPU reference no further than `GQZ_FA_G6=0` (within ±0.001); a mutant reading the other KV head gives mean KLD above 0.1.
- AW2. Generation after 4,096 tokens (case B of section 51): 0.94-0.97x on the quantized files (attention read once, about 1.2-1.4 ms less per token).
- AW3. Generation after 32 tokens (B0): 0.98-1.01x.
- AW4. BF16 (not taken by the path): same tokens, 0.99-1.01x.

Results AV (2026-11-08, RESULTS.md section 52).
- AV1: missed. All build, but v1, v3 and v7 do not launch (shared memory over 48 KiB per block); v6 launches.
- AV2: missed. The best variant on C is the base; v5 is 0.981x on Q6_K C only and 1.032-1.038x on the other two.
- AV3: not applicable (no variant chosen).
- AV4: held. All four that launch are slower than the base on C in at least two of three files.

Results AW (2026-11-08, RESULTS.md section 53).
- AW1: held. Against g0 mean KLD 0.0018 and 0.0017; against the CPU the same as g0 within ±0.0004; mutant 6.73 and 6.85.
- AW2: held. 0.963x and 0.949x (llama-bench medians 0.946x and 0.940x).
- AW3: held. 0.984x and 1.001x.
- AW4: held on time (0.998x, 1.001x) and tokens.

## AX. A new FP32 attention kernel for prompts on Pascal, microbenchmark (2026-11-08, before the run)

`results/generation/fa_pascal/fa_bench.cu`: 64 queries per block, 16 keys per step, 128 threads, Q transposed in shared memory in FP32, K and V converted to FP32 once per step, register tiles 4×2 (scores) and 4×16 (output) per thread, 44 KiB of shared memory. Causal by position, F16 K and V, head 128. Against a plain FP32 reference kernel; random data. Reference point: the tile kernel in llama.cpp does 1.04-1.15 TFLOP/s of useful work in case C (section 51).
- AX1. Max absolute error against the reference under 1e-5 × the largest output, on 512 queries at depths 0 and 4,096, heads 12/2 and 16/8; the mutant (one 16-key step fewer) gives an error above 1e-2.
- AX2. 1.3-1.8 TFLOP/s of useful work at 512 queries on 4,096 (both head layouts); 2 blocks per SM.
- Go on to llama.cpp only if at least 1.4 TFLOP/s (1.25x the tile kernel's best in case C); otherwise stop and record.

Results AX (2026-11-08, RESULTS.md section 54).
- AX1: held. Max error 3.0e-7 to 4.8e-7 of outputs up to 1.0; mutant 8.9e-3 at depth 4,096 (under the predicted 1e-2: the missing step touches only the last queries) and 1.6e-1 from empty.
- AX2: missed. 0.61 TFLOP/s for v1; the best of four versions 0.97 (v3). The bar of 1.4 was not met; stopped.

## AY. Qwen2.5-1.5B-Instruct in BF16, plain and idx8 (2026-11-08, before the run)

New model, chosen by the author: Qwen/Qwen2.5-1.5B-Instruct (Apache 2.0), `convert_hf_to_gguf.py --outtype bf16` of our llama.cpp tree, then `scripts/idx8_gguf.py` of mixed-precision-quantization (df11pack, block 256). One GTX 1050 Ti (4 GiB). "plain" = the BF16 file (`mmv_bf16`); "coded" = all weights idx8, `LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1`. Reference points: Qwen3-0.6B, section 29 (66.72% of the file) and the fused kernels' 1.145x (sections 39-41).
- AY1. The idx8 file is 65.5-68.0% of the BF16 file; every weight decodes exactly (`LLAMA_IDX8_CHECK`, 0 wrong).
- AY2. The BF16 file runs fully on the GPU at a 4,352-token context; coded uses 0.9-1.1 GiB less GPU memory.
- AY3. Generation after 32 tokens: plain 36-48 ms per token; coded / plain 1.05-1.20x; same tokens.
- AY4. Generation after 4,064 + 32 tokens: plain B / B0 1.03-1.08 (attention is 1.6 ms of the token, section 53).
- AY5. Prompt of 512 tokens from empty: plain 0.7-1.1 s; coded / plain 1.00-1.10x (prompts decode each layer once per batch).
- AY6. KLD of coded against plain in batches of 1 token over 512 tokens: mean under 0.0001, same top 99.5% or more (BF16 activations are not quantized, section 50).

Results AY (2026-11-08, RESULTS.md section 55; `round46/gen52/`).
- AY1: held. 67.41%; 0 wrong on the CPU and GPU checks.
- AY2: half held. The BF16 file runs on the GPU at 4,352 positions; coded uses 0.847 GiB less for weights, under the predicted 0.9-1.1 (the embedding stays in host memory, and the decode slot takes 89.25 MiB).
- AY3: plain held (42.515 ms), ratio missed: 1.282, above 1.05-1.20. Same tokens.
- AY4: missed. Plain B / B0 = 0.969: plain B0 has two levels across processes (39.5 and 42.1-43.3 ms), wider than the effect; coded B / B0 = 1.030.
- AY5: plain held (0.777 s); ratio missed: 1.158, above 1.00-1.10.
- AY6: held. Mean KLD 0.000002, same top 100%.


## AZ. MoE and models larger than the GPU, current patch, no MoE kernel yet (2026-11-08, before the run)

Chosen by the author on 2026-11-08: ibm-granite/granite-3.1-1b-a400m-instruct (MoE, 32 experts, 8 per token, fits the GPU), Qwen/Qwen3-1.7B (dense, BF16 larger than what the GPU holds with a 4,352 context), allenai/OLMoE-1B-7B-0125-Instruct (MoE, 64 experts, 8 per token, 13.8 GB). All Apache 2.0. Same GTX 1050 Ti (4 GiB), host 24 GiB in WSL. Our fused product covers `MUL_MAT` only; `MUL_MAT_ID` (experts) of a coded tensor goes through `LLAMA_GQZ_LIVE=2`'s per-layer decode of the whole tensor, every expert. `run_az.sh`, `llama-bench` (-p 512, -n 128, -d 0 and 4,096) and `llama-gqz-prof` for tokens.
- AZ1. All three convert to BF16 GGUF and idx8; idx8 / BF16 65.5-69.0% each; CPU check 0 differ; GPU check (`LLAMA_IDX8_CHECK`) 0 wrong on granite and Qwen3-1.7B, the 3-D expert tensors included.
- AZ2. granite: plain fully on the GPU, generation 10-30 ms per token at depth 0. Coded (all experts decoded each token) / plain 2.0-5.0x in generation, 1.0-1.5x on prompts of 512; same tokens; KLD mean under 0.0001.
- AZ3. Qwen3-1.7B: plain does not run with every layer on the GPU at a 4,352 context (`-ngl 99` fails or llama.cpp fits fewer layers); coded runs with every layer on the GPU; coded generation faster than plain at plain's largest `-ngl` that runs: coded / plain 0.5-0.9x.
- AZ4. OLMoE: plain with experts in host memory (`-ot exps=CPU`) runs, generation 60-400 ms per token. Coded with experts in host memory runs (host tensors decoded at load) at 0.95-1.10x plain. `LLAMA_GQZ_LIVE=2` with some layers in host memory (`-ngl` below the layer count): hypothesis only, either it runs or it stops with an error; recorded either way.

Results AZ (2026-11-08, RESULTS.md section 56; `round47/gen53/`).
- AZ1: mostly held. 67.40, 67.48, 67.21%; CPU 0 differ; GPU 0 wrong, but granite's expert tensors were not in the GPU check (it covers fused tensors only), so the "3-D tensors included" part missed.
- AZ2: plain 21.4 ms held; coded / plain 6.1x, above 2.0-5.0 (missed); prompts 1.19-1.24x held; same tokens held; KLD mean 0.000082 under 0.0001 held (max 0.004236, same top 99.216%).
- AZ3: half. Plain `-ngl 99` did not fail: it ran, at 0.83 tokens/s at depth 4,096 (missed). Coded ran with every layer on the GPU (held); coded / plain at plain's best tried count (26) 0.81x at depth 4,096 (held); at depth 0 plain fits and coded is slower (1.22x).
- AZ4: plain 85 ms per token at d0 held; coded without live / plain 1.14x at d0 (outside 0.95-1.10, within the ±1.1-1.7 tokens/s spread) and 0.98x at d4096; live with `-ngl 6` ran (2.58 tokens/s).

## BA. Fused product for the experts (MUL_MAT_ID) of a coded MoE, one token (2026-11-08, before the run)

`fused_moe_idx8_v3g16`: the body of `fused_mmvf_idx8_v3g16` (now one template shared by both), with `blockIdx.y` taking one expert from `ids` on the GPU: first block = ids[y] × blocks per expert, x and out moved by y. Idea from idx8-kernels' `FusedMoE` (our repo). Generation then decodes no layer; prompts still decode the whole layer once. Measured against AZ (granite: plain 21.4 ms per token, coded today 130-135 ms, `llama-gqz-prof` -np 32 -n 64).
- BA1. `LLAMA_IDX8_CHECK` covers the expert tensors through the MoE kernel (every expert in one launch, a column at a time): granite 168 tensors (AZ: 97, the 72 expert tensors were not checked), 0 wrong.
- BA2. granite generation: coded / plain 1.15-1.60x (AZ: about 6x); same tokens as plain; coded prompt rates within 5% of AZ's coded.
- BA3. The dense kernel is unchanged by the refactor: Qwen2.5-1.5B coded B0 within ±3% of section 55 (54.520 ms per token), same tokens.

Results BA (2026-11-08, RESULTS.md section 57; `round47/gen54/`).
- BA1: held. 169 tensors (all coded, not 168: the count in the prediction was wrong), 72 of them experts, 0 wrong; the mutant gives 1,169,191,097 wrong.
- BA2: missed, on the fast side. Coded / plain 0.776x in generation (predicted 1.15-1.60x): plain BF16 experts take llama.cpp's sorted path on this GPU (section 57). Same tokens held; coded prompts 816.3 / 811.9 tokens/s against AZ's 794.2 / 809.0, within 5%: held.
- BA3: held. 53.469 ms, 0.981x section 55; same tokens.


## BB. A floor for the experts, and OLMoE with the MoE kernel and some layers on the GPU (2026-11-08, before the run)

`mmv_bf16_moe` (`LLAMA_BF16_MMV_MOE=1`, default off): `mmv_bf16`'s arithmetic over plain BF16 experts picked from `ids` on the GPU, the like-for-like floor for `fused_moe_idx8_v3g16` (section 57 compared against llama.cpp's sorted path). `run_bb.sh`.
- BB1. granite generation (`llama-gqz-prof -np 32 -n 64`): floor 11-15 ms per token (llama.cpp's path 21.1); coded / floor 1.15-1.45x (dense models: 1.28-1.41x, sections 38 and 55). KLD of coded against the floor, batches of 1 over 512 tokens: mean under 0.000005.
- BB2. OLMoE, `llama-bench -p 512 -n 128 -d 0,4096`: plain `-ngl 3,4,5` and coded `-ngl 5,6,7` (coded layers are 0.67x the size, so about 1.5x as many fit). Coded's best generation rate at depth 0 is 1.1-1.4x plain's best. Plain with the floor on: its best within ±10% of plain without it (most of the time is the layers in host memory).

Results BB (2026-11-08, RESULTS.md section 58; `round47/gen55/`).
- BB1: floor 15.324 ms (median; 14.7 and 15.9 in two processes), just above 11-15 (missed). Coded / floor 1.071, under 1.15-1.45 (missed: decoding the experts costs less than the dense rows did). KLD coded against floor 0.000066, not under 0.000005 (missed: the two kernels sum a row in different orders).
- BB2: missed. Coded's best (-ngl 5, 12.23 tokens/s) is 0.82x plain's best (-ngl 5, 14.88): coded did not fit more layers, the decoded slot that live mode keeps for prompts costs a whole layer (838 MB, estimated). The floor within the spread of plain: held.


## BC. Coded experts with no slot: prompts decode one used expert at a time (2026-11-08, before the run)

Change: under `LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1` with the MoE kernel on, the loader keeps 3-D BF16 expert tensors out of the live slot (group `GQZ_EXPERTS_GROUP`); one token goes through `fused_moe_idx8_v3g16`; several tokens take llama.cpp's sorted `MUL_MAT_ID` path, where each expert with tokens is decoded (`decode_idx8_v4s3_range`, blocks of that expert only) into a buffer of one expert just before its product. llama.cpp's GLU fusion and fast paths are skipped for these tensors. `run_bc.sh`.
- BC1. The slot holds attention only: granite 72 and OLMoE 48 expert tensors kept coded with no slot; OLMoE's slot about 32 MiB (section 58's estimate: a whole layer, 838 MB).
- BC2. Exact: `LLAMA_IDX8_CHECK` 0 wrong on granite (169 tensors) and on OLMoE's GPU layers; KLD of coded against plain over 512 tokens in one batch of 512 (prompt path, same arithmetic as plain's sorted path): mean at most 0.000001; generated tokens equal to section 57's.
- BC3. granite prompts: coded within ±10% of section 57's (816.3 / 811.9 tokens/s at 512): the experts decoded per prompt are about the same bytes as the whole layer was.
- BC4. OLMoE: coded runs 7 layers on the GPU without the fall to 3-4 tokens/s of section 58; coded's best generation at depth 0 (of -ngl 6, 7, 8) is 1.05-1.30x plain's best (14.88 tokens/s at -ngl 5).

Results BC (2026-11-08, RESULTS.md section 59; `round47/gen56/`).
- BC1: held. Slot 6.00 MiB (granite) and 32.00 MiB (OLMoE); 72 granite expert tensors kept coded with no slot (OLMoE's 48 not counted in one load: only its GPU layers were loaded live).
- BC2: held. 0 wrong (granite 169 tensors; OLMoE's one GPU layer and output); KLD in one batch of 512 mean -0.000000; same tokens.
- BC3: held. 810.2 tokens/s, within 1% of section 57.
- BC4: half. 7 layers run without the fall at depth 0 (14.24 tokens/s; held), but coded's best (14.27 at 6 layers) is 0.96x plain's best (14.88), under 1.05-1.30 (missed); at depth 4,096 7 layers fall to 3.02.


## BD. Our kernels on models that mix quantizations inside one file (2026-11-08, before the run)

Asked by the author on 2026-11-08. Reference: llama.cpp at the same base commit (8f97d82da), built for CUDA without our patch (mixed-precision-quantization's `work/llama.cpp/build-cuda`), on the same GPU. Files: Qwen2.5-1.5B Q4_K_M and IQ4_XS, Llama-3.2-1B Q4_K_M, gemma-2-2b Q4_K_M and IQ4_XS (each mixes 2-4 types), Qwen3-0.6B-Base files of mixed-precision-quantization's session K (`k_Q6_K_k-bf16`: Q8_0 + Q6_K + Q5_K; `k_Q4_K_M_k-exact`: Q4_K + Q5_K + Q6_K + Q8_0); MoE files quantized here with `llama-quantize` from section 56's BF16 (granite Q4_K_M and Q8_0, OLMoE Q4_K_M); and session L's `l_T1_k-bf16_emb` (Q8_0 + 17 BF16 tensors) and session K's `k_Q8_0_k-bf16` (Q8_0 + Q6_K + 3 BF16) with their BF16 tensors coded to idx8. `run_bd.sh`.
- BD1. Dense mixed files: our generation time per token / reference 0.70-0.95x on each of the 7 files (section 36: 0.69-0.89x on uniform-named files); prompts of 512 0.88-1.02x.
- BD2. In our generation profile, the time per byte of each quantized type that holds at least 5% of a file's product bytes is within 1.6x of that file's fastest type: no type is left on a slow path inside a mixed file.
- BD3. Quantized MoE: our generation / reference 0.75-0.98x on granite Q4_K_M and Q8_0 (experts through mmvq with ids, where our Pascal settings apply); OLMoE Q4_K_M with 10 layers on the GPU 0.90-1.02x (host layers dominate).
- BD4. Mixed files with idx8-coded BF16 tensors: CPU check 0 differ, GPU check 0 wrong; KLD of coded against the uncoded file (batches of 1, 512 tokens) mean at most 0.00001; generation coded / uncoded 1.00-1.15x.

2026-11-08, after run_bd.sh's first pass (the reference build lacked `llama-bench` and `llama-quantize`, exit 127; BD1 and BD3 not measured yet, rerun in `run_bd2.sh`). New, before `run_bd2.sh`:
- BD5. The KLD of 0.0011-0.0013 between the coded and uncoded mixed files (weights exact on both checks) is rounding amplified by the quantized activations of the Q8_0 products (sections 36, 50): against a CPU reference of the uncoded file (`CUDA_VISIBLE_DEVICES=`, `-ngl 0`), the uncoded file on the GPU and the coded file on the GPU have mean KLDs within 1.5x of each other, both 0.0005-0.003.

Results BD (2026-11-08, RESULTS.md section 60; `round48/gen57/`, `gen58/`).
- BD1: mostly held. Generation 0.698-0.833x on the 7 dense files (k_Q4_K_M_k-exact 0.698 just under 0.70); prompts 0.854-0.950x, two files under 0.88 (faster than predicted).
- BD2: missed as written: time per byte by type differs up to 4.5x inside a file, but by size, not by type (small matrices are latency-bound under the profile's waits); at the same shape the types are within 1.13x per byte. The measure, not the kernels, was wrong.
- BD3: granite Q8_0 0.797 held; granite Q4_K_M 0.700 under 0.75 (faster, missed); OLMoE Q4_K_M 0.986 held.
- BD4: exactness held (0 differ, 0 wrong); generation 1.025x and 1.001x held; KLD 0.0011-0.0013 against the uncoded file, not at most 0.00001 (missed; BD5 locates it).
- BD5: held. Against the CPU, uncoded 0.001272 / 0.001684 and coded 0.001193 / 0.001655: within 1.5x of each other, both in 0.0005-0.003.


## BE. Why OLMoE coded does not pass plain with layers in host memory (2026-11-08, before the run)

Lead: the idx8 file is decoded at load with mmap off (`llama-model-loader.cpp`: "decoded at load: mmap turned off"); with mmap off and CUDA, llama.cpp puts host tensors in pinned host memory (`CUDA_Host`), while plain reads them from the mapped file (`CPU_Mapped`). Section 56 saw coded with every expert in host memory at 1.14x plain's time, with none of our kernels involved. Hypothesis: the CPU's products over pinned memory are slower under WSL. `run_be.sh`, OLMoE, `llama-bench -p 512 -n 128 -r 3`, depth 0.
- BE1. Plain with mmap off (`-mmp 0`), experts in host memory: generation time 1.08-1.20x plain with mmap on.
- BE2. With `GGML_CUDA_NO_PINNED=1` (host tensors in ordinary memory), plain `-mmp 0` and the coded file (no live) are within ±4% of plain with mmap.
- BE3. Coded live with 6 or 7 GPU layers and `GGML_CUDA_NO_PINNED=1`: generation 1.05-1.25x faster than plain's best (mmap, 5 layers).

Results BE (2026-11-08, RESULTS.md section 61; `round48/gen59/`).
- BE1: not measured: `-mmp` is not a parameter of this `llama-bench` (exit 1). The premise was also wrong: no pinned buffer holds host tensors (loader log).
- BE2: held, but for another reason: coded (no live) 11.42 and 11.01 (no pinned) against plain mapped 11.27 tokens/s median, inside a spread of 8.7-12.7.
- BE3: held on the medians (coded 7 layers 15.15 against plain 5 layers 14.34, 1.057x), but inside the spread (one slow sample in three on every configuration).

## BF. First runs of autotune (2026-11-08, before the run)

`autotune/autotune.py` (switches the patch already reads; placement ladder; checks; report). Asked by the author on 2026-11-08: tune with no person in the loop when the model or GPU changes. `run_bf.sh` runs it on Qwen2.5-1.5B BF16 with its idx8 file, Qwen3-1.7B BF16 with its idx8 file, and Qwen2.5-1.5B Q4_K_M (with the reference build).
- BF1. Each run finishes with no failed command. On Qwen2.5-1.5B (BF16 and Q4_K_M) the chosen settings equal the defaults, or gain under 5% when confirmed: the defaults were set on this GPU with this model.
- BF2. Qwen3-1.7B plain: the placement ladder picks 23-27 GPU layers and raises a spill alert at a higher count; the coded file is placed fully on the GPU.
- BF3. No KLD alert; GPU checks 0 wrong.
- BF4. Wall time 20-60 minutes per model on this machine.

Results BF (2026-11-08, RESULTS.md section 62; `round49/gen60/`).
- BF1: half. No run failed except the two 512-thread values (expected aborts on Pascal). Qwen2.5 BF16 and Q4_K_M kept the defaults (held), but Qwen3-1.7B plain did not: `LLAMA_BF16_MMV=0` confirmed at 0.751x time (that model was not in the "defaults set here" claim, which held where it was made).
- BF2: half. 26 layers (held); no spill alert (the ladder stopped at 26, under the count where it would spill).
- BF3: held. No KLD alert; 0 wrong.
- BF4: held for the BF16 pairs (24 and 25 min); 3.4 min for Q4_K_M, under 20.

## BG. Other NVIDIA GPUs on RunPod (2026-11-08, before the runs)

Authorised by the author on 2026-11-08 with a budget of 10 EUR (balance $10.38). `results/pods/pod_session.sh` (the controlling machine: create, upload, watch, fetch, delete; deletes at the end, at the time limit, on a still log or when the balance falls under $1) and `pod_run.sh` (on the pod: llama.cpp 8f97d82da with and without the patch built for the GPU, Qwen2.5-1.5B-Instruct and granite-3.1-1b-a400m-instruct to BF16 GGUF and idx8, Qwen2.5 to Q4_K_M, then `autotune.py` on each with the reference build). Cheapest first: RTX A5000 (sm_86), RTX 4090 (sm_89), RTX 5090 (sm_120); a datacenter GPU only if money is left.
- BG1. Both builds succeed on each GPU; `LLAMA_IDX8_CHECK` 0 wrong for Qwen2.5 and for granite (experts through `fused_moe_idx8_v3g16`) on each.
- BG2. Qwen2.5 BF16 generation, coded / plain with our defaults: 1.2-2.5x (decoding costs relatively more where memory is fast; 1.28x on the GTX 1050 Ti).
- BG3. Our build against the reference with the reference's settings untouched: Qwen2.5 Q4_K_M generation 0.97-1.03x (our quantized-path changes apply below Volta only); Qwen2.5 BF16 plain generation 0.85-1.20x (our `mmv_bf16` is on by default on every GPU).
- BG4. On each GPU, autotune keeps at least one switch away from its default with a confirmed gain of 5% or more in one of the three runs (the defaults were set on Pascal).
- BG5. Cost under $1 (A5000), $1.5 (4090), $2.5 (5090).

## BH. Why `mmv_bf16` loses on long rows: memory layout, microbenchmark (2026-11-08, before the run)

Found by autotune and a node profile (section 62, `round49/gen61/`): on Qwen3-1.7B, llama.cpp's BF16 product beats our `mmv_bf16` on every shape (output matrix 151,936×2,048: 5.7 against 8.3 ms). Ours gives each thread one block of 64 consecutive weights, so a warp's 8-byte loads are 128 bytes apart (not coalesced); llama.cpp gives a row to a warp. Standalone CUDA microbenchmark `results/generation/mmv_layout/mmv_layout.cu` on the GTX 1050 Ti, BF16 weights × F32 vector, shapes 2,048×6,144, 6,144×2,048, 2,048×151,936, 1,024×3,072 and 1,536×8,960: (a) `mmv_bf16`'s scheme as is; (b) the same scheme over weights interleaved in 4-byte groups across the 32 blocks of a warp (a warp's load reads 128 contiguous bytes); (c) one warp per row, lanes striding the row 8 bytes at a time, shuffle reduction. Each checked against a double-precision host product.
- BH1. (b) and (c) reach 1.2-1.6x (a)'s rate on the shapes with rows of 2,048 or more; within ±10% of (a) on 1,024-wide rows.
- BH2. (b) within ±10% of (c) on every shape: the loss is the access pattern, not the work split.
- BH3. Max relative error under 1e-5 for all three; a mutant (one block skipped) is caught.

Results BH (2026-11-08, RESULTS.md section 63; `results/generation/mmv_layout/`).
- BH1: half. (b) and (c) are 1.32-1.80x (a) on the long rows (held), but also 1.34-1.37x on the 1,024-wide rows, where ±10% was predicted (missed).
- BH2: held. (b)/(c) 0.908-0.981.
- BH3: held. Errors 0.9e-7 to 3.9e-7; the mutant 1.95e-3 to 7.41e-2.


## BI. Interleaved sign/mantissa bytes in the coded kernels (2026-11-08, before the run)

`LLAMA_IDX8_SM_IL=1` (default off): at load, each tensor's sign/mantissa bytes are interleaved in 8-byte units across each group of 32 blocks (`sm_il` in `idx8-kernels.inc`), so a warp's load in `fused_mmvf_idx8_v3g16` and `fused_moe_idx8_v3g16` is contiguous (section 63). The decode kernels for prompts (`decode_idx8_v4s3_il`, `decode_idx8_v4s3_range_il`) read the same layout. Only variant 16, BF16. `run_bi.sh` on the GTX 1050 Ti.
- BI1. Exact: `LLAMA_IDX8_CHECK` 0 wrong with IL on Qwen2.5-1.5B (dense) and granite (experts); a mutant (wrong block in the address) is caught; KLD of IL against no IL over 512 tokens (batches of 1 and of 512) mean at most 0.000001; same tokens.
- BI2. Generation time with IL / without: 0.80-0.95x on Qwen2.5-1.5B, Qwen3-1.7B and granite (the exponent decode is unchanged, so less than section 63's 1.3-1.7x).
- BI3. Prompts of 512 (decode into the slot, or one expert at a time): within ±5% of without IL.

## BJ. Does autotune reach the conclusions of the manual work? (2026-11-08, before the run)

Asked by the author on 2026-11-08: run autotune on models analysed by hand and compare. The expected answers come from those sections, written here before the run. `run_bj.sh`, GTX 1050 Ti.
- BJ1. granite (MoE) plain: autotune turns `LLAMA_BF16_MMV_MOE` on with a confirmed generation time of 0.65-0.80x the defaults (section 58: floor 15.324 against llama.cpp's path 21.534 ms per token, 0.712x). Coded: the defaults (sections 57-59); GPU check 0 wrong.
- BJ2. Qwen3-0.6B (the model of sections 31-45) plain and coded: the defaults are kept (`mmv_bf16` faster than llama.cpp's product on its 1,024-wide rows, section 38; variant 16, 256 threads and the Pascal blocks-per-SM rule, sections 33-45).
- BJ3. OLMoE BF16 (layers in host memory): the plain ladder picks 4-6 GPU layers and the coded one 5-7; spread alerts on generation; no switch confirmed with a gain of 5% or more (sections 58-61 found differences inside the spread).
- BJ4. KLD against the CPU: no alert on any of the three.

Results BI (2026-11-08, RESULTS.md section 65; `round49/gen62/`).
- BI1: held, but for granite in batches of 1 the KLD is 0.000002, not at most 0.000001 (weights and arithmetic unchanged; that is the estimator's floor here). Mutant caught.
- BI2: held for Qwen2.5 (0.948x) and Qwen3-1.7B (0.933x); granite 0.965x, just outside 0.80-0.95.
- BI3: held. Prompts within 0.5%.


Results BJ (2026-11-08, autotune v1; `round49/gen63/`; RESULTS.md section 66).
- BJ1: held. granite plain: `LLAMA_BF16_MMV_MOE=1` chosen, confirmed 0.683x (section 58 by hand: 0.712x). Coded: defaults, 0 wrong.
- BJ2: held. Qwen3-0.6B plain and coded: defaults (ours 54.17 against llama.cpp's product 47.68 tokens/s; variant 16 45.56 against 37.97 next).
- BJ3: held as written, with a flaw. Plain 5 layers, coded 7, spill flagged at 6 and 8; spread alerts. But v1 kept four coded switches on a confirmed 4.8% (under the 5% of BJ3) while samples spread 33-41%; one of them (`LLAMA_IDX8_T=128`) is slower on every other model: noise taken as gain, the weakness v2 targets.
- BJ4: held. No KLD alert.

## BK. autotune v2 on the same models, with the new defaults (2026-11-08, before the run)

v2 (repo b61a388): a switch needs the larger of 2% and twice the measured noise of its default; confirmation keeps the settings only if no test loses more than 2%. Defaults now: `mmv_bf16` below Volta on rows of at most 1,536; sign/mantissa interleave below Volta. `run_bk.sh`, GTX 1050 Ti.
- BK1. OLMoE coded: v2 chooses no switch, or its confirmation rejects them; `LLAMA_IDX8_T=128` is not kept.
- BK2. granite plain: `LLAMA_BF16_MMV_MOE=1` still chosen (a 30% gain is far above the noise), confirmed 0.65-0.80x.
- BK3. Qwen3-1.7B plain: with the new default (`mmv_bf16` off on rows of 2,048) autotune keeps the defaults, and `LLAMA_BF16_MMV=1` measures slower. Coded: `LLAMA_IDX8_SM_IL` unset (now on below Volta) measures within noise of `=1` and faster than `=0`.

Results BK (2026-11-09, RESULTS.md section 69; `round49/gen64/`).
- BK1: held. OLMoE coded: nothing kept (`LLAMA_IDX8_T` needed 76.6% after a 38.3% noise; a prompt switch that passed the floor was dropped at confirmation).
- BK2: held. 0.681x.
- BK3: held. Qwen3-1.7B plain kept the defaults (`LLAMA_BF16_MMV=1` 18.20 against 24.59); coded interleave default 19.82, `=1` 19.83, `=0` 18.54.

Results BG (2026-11-09, RESULTS.md sections 64, 66, 67, 68, 70; GPUs run: RTX A6000, RTX 2000 Ada, RTX 5090, RTX A5000, H100 NVL; the RTX 4090 and A100 had no stock with the requested settings).
- BG1: held. Both builds on sm_86, sm_89, sm_120, sm_90; GPU checks 0 wrong on every GPU for Qwen2.5 and granite.
- BG2: half. Coded / plain 1.29x (2000 Ada), 1.85-1.86x (A5000, A6000), 2.17x (5090) in 1.2-2.5; H100 NVL 2.92x, above.
- BG3: half. Q4_K_M 0.97-1.02x the reference's rate (held); BF16 plain with the defaults of the time 0.76x the reference's rate on the A6000 (missed: our `mmv_bf16` was on everywhere; the default changed after it, and later GPUs matched the reference).
- BG4: held on the A6000 (`LLAMA_BF16_MMV=0`, 0.763x), the 2000 Ada, 5090 and A5000 (`LLAMA_IDX8_SM_IL=1`, 0.918-0.955x); missed on the H100 NVL, where the defaults were already the chosen ones.
- BG5: held. A6000 about $0.28, 2000 Ada $0.32, 5090 $0.28, A5000 $0.19 (no 4090 ran); H100 NVL $1.67 was not in the prediction.


## BL. How much of the coded time is the exponent decode? (2026-11-09, before the run)

A measurement build (`mm_libs/nodecode`, not a product): in `v3g16_body` the exponent decode loop writes a constant exponent and reads no exponent words; everything else (sign/mantissa loads, interleaved, products, sums) unchanged. Its output is wrong by design; only its time is used, as the floor any faster decode could reach. `run_bl.sh`, GTX 1050 Ti, Qwen2.5-1.5B and granite coded generation (`llama-gqz-prof`, 2 processes).
- BL1. No-decode / normal coded generation time: 0.55-0.80x on Qwen2.5-1.5B (the decode is 20-45% of the coded time on this GPU) and on granite.
- BL2. No-decode Qwen2.5 coded generation within 0.85-1.15x of plain BF16 generation with our `mmv_bf16` (the remaining kernel reads 1 byte per weight against 2 but has the same structure).

Results BL (2026-11-09, RESULTS.md section 71; `round49/gen65/`).
- BL1: missed. No decode / coded 0.487x (Qwen2.5) and 0.590x (granite): the decode is 41-51% of the coded time, more than the predicted 20-45% on Qwen2.5.
- BL2: missed. No-decode coded 0.635x plain, not 0.85-1.15x: reading half the bytes pays when there is nothing to decode.



## BM. Fixed 3-bit exponent code in VRAM, transcoded at load (2026-11-09, before the run)

`LLAMA_IDX8_X3=1` (new, default off): at load the host decodes each BF16 idx8 tensor (`llama_idx8_decode`) and builds, per tensor, a 3-bit code per weight indexing its 7 most frequent exponents; code 7 escapes to an exponent byte stored apart, located by an offset per 32 blocks of 64 weights. The GPU holds only this form and the sign/mantissa bytes (interleaved); the idx8 stream is not uploaded. The file on disk is unchanged. New kernels: product by one vector (plain and experts) and a decode to BF16 (slot and one expert). `run_bm.sh`, GTX 1050 Ti, Qwen2.5-1.5B and granite (BF16 idx8 files of section 55-56), Qwen3-1.7B.
- BM1. Exact: GPU check 0 wrong weights against the host decode on all three models; same tokens as plain and as idx8 coded.
- BM2. Size in VRAM of the coded weights 0.70-0.715 of BF16 (estimated 0.701-0.703 plus 1 offset per 32 blocks), against 0.667-0.675 for idx8.
- BM3. Qwen2.5-1.5B generation, x3 / plain BF16 time 0.75-1.00x (idx8 coded 1.22x; no-decode floor 0.635x, section 71): the decode becomes cheap but the kernel reads 1.375 bytes per weight plus escapes against the floor's 1.
- BM4. granite generation, x3 / idx8 coded time 0.65-0.85x.
- BM5. Prompts of 512: x3 time 0.90-1.00x of idx8 coded (the slot decode is a smaller part of a prompt).
- BM6. Load time longer than idx8 coded (host decode and transcode), under 2x.

Note 2026-11-09, after BM1-BM6 ran and before this test: Qwen3-1.7B x3 generated at 433 ms per token (idx8 54 ms). With 14 layers on the GPU x3 is faster than idx8 (Kcur 105 against 120 us per call), so the hypothesis is device memory spilling to host memory under WSL: memory used rose 334 MiB over idx8 for a store 48 MiB larger at 14 layers. Suspected cause: the store allocator abandons the free tail of its 16 MiB block whenever a request does not fit.
- BM7. With requests of 4 MiB or more allocated on their own (`LLAMA_GQZ_STORE_BLOCKS=1` keeps the old rule): the reserved bytes of the store fall by at least 200 MiB on Qwen3-1.7B x3; x3 with every layer on the GPU then generates under 50 ms per token, faster than idx8, with the same tokens.

Results BM (2026-11-09, RESULTS.md section 72; `round50/gen66/`, `gen67/`).
- BM1: held. 0 wrong in the product and decode kernels on all three models (mutant: 47,934,402 wrong); same tokens.
- BM2: held. 0.702032-0.704004 of BF16.
- BM3: held. x3 / plain 0.963 on Qwen2.5.
- BM4: held. x3 / idx8 0.773 on granite.
- BM5: half. granite 0.943x; Qwen2.5 within the spread between runs (one run faster, one slower).
- BM6: missed. Load 3.3-4.9x idx8's (single-threaded builder).
- BM7: held. Qwen3-1.7B x3 reserved 3,656.03 -> 2,345.59 MiB; 39.2-41.1 ms per token against idx8 51.2-54.7; same tokens. The allocator also wasted 1,224 MiB on Qwen2.5 idx8, so section 55's memory figure is corrected.


## BN. x3 on an H100 NVL, and the granite prompt warm-up (2026-11-09, before the run)

`results/pods/pod_run_x3.sh` (uploaded as the bundle's `pod_run.sh`), patch at repo commit e5932a0 (x3 and the store allocator of section 72), RunPod secure cloud H100 NVL, Qwen2.5-1.5B and granite as in section 70.
- BN1. x3 exact: GPU check 0 wrong (product and decode) on both models; same tokens as plain and idx8.
- BN2. Qwen2.5 generation x3 / idx8 time 0.35-0.60x (section 70: idx8 2.92x plain; the decode is a larger share on faster memory); x3 / plain 1.1-1.8x.
- BN3. granite generation x3 / idx8 0.40-0.75x.
- BN4. granite coded prompts of 512 at depth 0, 10 repetitions: without `CUDA_MODULE_LOADING=EAGER` the rate rises over several samples (first under half of the last); with it, the first sample is within 25% of the last. If eager loading changes nothing, the lazy-loading hypothesis of section 70 is refuted.
- BN5. x3 shows the same warm-up as idx8 in the prompt (the per-expert path decodes into a buffer and calls cuBLAS the same way).
- BN6. Session cost under $1.6 (one build, no autotune).

## BM8. The x3 builder on the host's threads (2026-11-09, before the run)

`x3_build` in two passes over superblocks (escapes counted, then codes and escapes written from each superblock's offset), on all host threads (4 on the desktop). `run_bm8.sh`, GTX 1050 Ti.
- BM8. Still exact (GPU check 0 wrong on Qwen2.5 and granite; same tokens); x3 load time on Qwen2.5 down from 15.7-16.2 s to 7-11 s (idx8 4.7-4.8 s).

Results BM8 (2026-11-09, RESULTS.md section 72; `round50/gen68/`).
- BM8: half. Exact (0 wrong, same tokens) held; load 12.4-13.2 s on Qwen2.5, not 7-11 s: missed.

Results BN (2026-11-09, RESULTS.md section 73; H100 80GB HBM3 SXM, the NVL had no stock; `results/pods/h100sxm_x3/`).
- BN1: held. 0 wrong on both models, product and decode; same tokens.
- BN2: missed. x3 / idx8 0.718, x3 / plain 2.02.
- BN3: held. 0.727.
- BN4: refuted hypothesis. The warm-up is unchanged with `CUDA_MODULE_LOADING=EAGER` (first sample 1,792 against 1,778 tokens/s, plateau about 7,200 in both).
- BN5: held. x3 warms up the same way (1,952 to about 10,100).
- BN6: held. $0.84.


## BO. x3 as the default, and OLMoE with the store allocator of section 72 (2026-11-09, before the run)

The author chose x3 as the default (2026-11-09): `LLAMA_IDX8_X3` is on with `LLAMA_IDX8_FUSED`, `=0` gives idx8; autotune tries `0`. `run_bo.sh`, GTX 1050 Ti. OLMoE-1B-7B BF16 and idx8 as in sections 56-59, `llama-bench -p 512 -n 128 -d 0,4096 -r 3 -fa 1`.
- BO1. With no `LLAMA_IDX8_X3` set, coded runs build the x3 form (X3_SIZE lines with `LLAMA_IDX8_X3_SIZE=1`) and match section 72's x3 speed on Qwen2.5; `LLAMA_IDX8_X3=0` gives idx8's speed; same tokens.
- BO2. OLMoE x3 GPU check with `-ngl 2`: 0 wrong.
- BO3. With the new allocator coded OLMoE holds its rate at 2 or more layers beyond section 59's 7 at depth 0 (falls no earlier than 9 layers), for idx8 and x3.
- BO4. The best coded generation at depth 0 passes plain's best (14.88 tokens/s at `-ngl 5`, section 58): 15.5-20 tokens/s, x3 above idx8.


## BP. mixed-precision-quantization's files on a rented Ampere GPU (2026-11-09, before the run)

The author asked (2026-11-09) to run the mixed files we proposed on a rented GPU. `results/pods/pod_run_mix.sh` on an RTX A5000 (secure cloud), patch at the commit of this entry's run (x3 default). Qwen3-0.6B files from mixed-precision-quantization's `work/` (sessions K, L, N, QAT runs 3-4; SHA-256 in the pod's `sha256.txt`) and llama.cpp's files from `work/llamacpp_m3/`. KLD of each file against the BF16 file on the same GPU (`llama-perplexity -c 512 -b 512`, all chunks of C1p.txt, our build); speed `llama-bench -p 512 -n 128 -r 3 -fa 1`, our build and the reference build; the files with BF16 tensors also as idx8 files kept coded (x3, and idx8 with `LLAMA_IDX8_X3=0`).
- BP1. Coded checks: 0 wrong on all six coded files (five mixed, model-bf16).
- BP2. Each of our files has a lower mean KLD than llama.cpp's file of the same or larger size: the Q8_0-size files (k_Q8_0_k-bf16, m_l_Q8_0_k-bf16_emb and its QAT twin) below Q8_0; the Q6_K-size pair below Q6_K-imat-defemb; the Q4_K_M-size files (pair and k_Q4_K_M_k-exact) below Q4_K_M-imat-defemb; n_4.00 below Q3_K_S-imat-defemb. Each QAT file below its untuned twin.
- BP3. Our build and the reference build give the same KLD on each file within 10% (no kernel of ours runs on quantized types off Pascal).
- BP4. Quantized files: our build's rates within 0.95-1.05 of the reference's. Mixed files coded (x3) against uncoded, generation time 1.00-1.30x; model-bf16 coded / plain 1.2-2.0x (section 68: idx8 1.85x; x3 removes about a quarter of the coded time).
- BP5. Session cost under $0.60.

Results BP (2026-11-09, RESULTS.md section 74; `results/pods/a5000_mix/`).
- BP1: held on the five files with BF16 tensors (0 wrong); k_Q4_K_M_k-exact has none (chosen from its name; conversion exited 1).
- BP2: held. KLD / llama.cpp's: 0.818-0.866 at the Q8_0 size (l_T1 0.721, larger file), 0.654-0.905 at Q6_K, 0.475-0.813 at Q4_K_M, 0.474 near 4 bpw; each QAT file below its twin.
- BP3: held. Identical KLD with the reference build.
- BP4: half. Quantized files 1.004-1.020 held; mixed coded / uncoded 1.20-1.38x (one file above 1.30); model-bf16 x3 1.16-1.17x, under the range.
- BP5: held. $0.22.

Results BO (2026-11-09, RESULTS.md section 75; `round50/gen69/`).
- BO1: held. Default builds 197 x3 tensors, 39.2-41.8 ms; `=0` gives idx8, 55.9-59.3 ms; same tokens.
- BO2: held. 0 wrong.
- BO3: missed. Coded OLMoE still falls at 8 layers: a layer is about 540-560 MiB of store; the waste was not the limit.
- BO4: half. Best coded 15.23±1.30 (x3, 7 layers) above plain's best, below 15.5; x3 above idx8 at 7 layers only.


## BQ. llama.cpp's own MoE expert cache on OLMoE, GTX 1050 Ti (2026-11-09, before the run)

Prompted by the review of tandem.cpp (the author asked, 2026-11-09): its headline (3.3x over llama.cpp's default placement) rests mostly on an expert cache that llama.cpp itself has (`--moe-cache-mib` with `-cmoe`, present at our base 8f97d82da; no CPU share of misses there). Never tried here. `run_bq.sh`, OLMoE-1B-7B BF16 and Q4_K_M, `llama-gqz-prof -np 32 -n 64 -c 512 -r 3`, 2 processes, upstream code paths only (no coded tensors with the cache).
- BQ1. BF16, experts in host memory (`-ngl 99 -cmoe`) with a cache of 2,048 MiB generates at 8-16 tokens/s: about 1.6 GB of experts per token if all miss, so the rate depends on the hit rate; not clearly above plain at 5 layers (13.48 in section 75) or x3 at 7 (15.23).
- BQ2. A larger cache is faster: 2,560 MiB above 1,024 MiB by at least 20%.
- BQ3. Q4_K_M with the cache passes Q4_K_M at its best layer count without it (-ngl 10, section 60) in generation.
- BQ4. Same tokens as plain BF16 at -ngl 5 (the cache changes where experts are read, not the arithmetic of the CUDA products) on BF16.

Note BQ (2026-11-09, after the run; `round50/gen70/`): the cache runs did not run. `llama-gqz-prof` has its own argument parser and stopped with "unknown argument -cmoe" (exit 2) on every cache and Q4_K_M-cache run; the script assumed it took llama.cpp's common flags. BQ1-BQ4 are untested. The controls ran: OLMoE plain -ngl 5 64.9-66.7 ms per token, x3 -ngl 7 56.6-60.1 ms, same tokens; Q4_K_M -ngl 10 18.9-20.4 ms (one sample 40.9). To be repeated with a tool that takes the common flags.

Note BQ, rerun (2026-11-09, before it runs): same predictions BQ1-BQ4, measured with `llama-batched-bench` (takes llama.cpp's common flags; `-npp 512 -ntg 128 -npl 1 -c 1024`, prompt and generation tokens/s), `run_bq2.sh`. Controls in the same tool: plain -ngl 5, x3 -ngl 7, Q4_K_M -ngl 10. BQ4 (same tokens) is not testable with this tool and is dropped.

Results BQ (rerun, 2026-11-09, RESULTS.md section 76; `round50/gen71/`).
- BQ1: missed. BF16 with a 2,048 MiB cache 5.72-5.83 tokens/s (predicted 8-16); below plain at 5 layers (13.70-13.98) as predicted.
- BQ2: held. 2,560 MiB 7.13-7.15 against 1,024 MiB 3.52-3.55 (2.0x).
- BQ3: held. Q4_K_M with the cache 44.92-47.14 against -ngl 10 41.72-42.22.
- BQ4: not tested (dropped with the change of tool).


## BR. Reusing the q8_1 activations across products (2026-11-09, before the run)

From the tandem.cpp review (section 76, idea 1; tandem.cpp's `GGML_CUDA_Q8_CACHE`, written again here): `LLAMA_Q8_REUSE=1` (default off) keeps up to 4 q8_1 copies of product inputs per graph evaluation, keyed on the input's base tensor, address, shape and strides, so Q, K and V quantize their shared input once (gate and up are already one fused product at batch 1). `run_br.sh`, GTX 1050 Ti, quantized files: Qwen2.5-1.5B Q4_K_M and Q8_0, granite Q4_K_M and Q8_0, Qwen3-0.6B Q5_K_M; `llama-gqz-prof -np 32 -n 64 -r 3`, 2 processes.
- BR1. Same tokens on every file (the reused copy is bit for bit the one a new quantization would write).
- BR2. Generation time 0.97-1.00x of off: two quantization launches saved per layer, a few microseconds each against 10-30 ms per token.
- BR3. A mutant that reuses the last copy whatever the key changes the tokens on every file.


## BS. x3 product by 2-8 vectors with one decode (2026-11-09, before the run)

From the tandem.cpp review (section 76, idea 2). `LLAMA_IDX8_X3_COLS=1` (default off): a MUL_MAT over an x3 tensor with 2-8 columns runs `fused_mmvf_x3_c<N>` (each block's exponents decoded once, multiplied by every column) instead of decoding the layer into the slot and calling llama.cpp's BF16 product. `run_bs.sh`, GTX 1050 Ti, Qwen2.5-1.5B idx8 (x3 default).
- BS1. Exact: `X3_COLS_CHECK` with 8 and 3 columns, 0 wrong on all 197 tensors; a mutant that reads column 0 for every column is caught.
- BS2. KLD of columns on against off, batches of 4 tokens: mean below 0.0001 (only the summation order changes); same top above 99.5%.
- BS3. `llama-batched-bench -npp 128 -ntg 64`, generation tokens/s at 4 parallel sequences: columns on at least 2x columns off (off decodes every layer into the slot at each step), and within 0.7-1.3x plain BF16.
- BS4. At 1 sequence, unchanged (the one-column kernel runs either way).

Results BR (2026-11-09, RESULTS.md section 77; `round50/gen72/`).
- BR1: held. Same tokens on all five files.
- BR2: not resolved. On and off ranges overlap on every file (spread about 1-3%).
- BR3: held. The mutant changes the tokens on all five files.

Results BS (2026-11-09, RESULTS.md section 78; `round50/gen73/`).
- BS1: held. 0 wrong with 8 and 3 columns; mutant 1,349,437,074 and 1,028,131,376 wrong.
- BS2: held. Mean KLD 0.000000, max 0.000055, same top 100%.
- BS3: half. Columns on / off 1.83x at 4 sequences (predicted at least 2x; 2.48x at 2, 1.42x at 8); on / plain 0.92x, within 0.7-1.3.
- BS4: held. 1.00x at 1 sequence.


## BT. The columns kernel as the default (2026-11-09, before the run)

`LLAMA_IDX8_X3_COLS` on by default (`=0` off), from section 78; autotune tries `0`. `run_bt.sh`, GTX 1050 Ti, Qwen2.5-1.5B coded, `llama-batched-bench -npl 1,2,4`.
- BT1. With nothing set, the rates match section 78's columns-on rates within 3% (2 sequences about 31.8 tokens/s); with `=0`, its columns-off rates (about 12.8).

Results BT (2026-11-09, RESULTS.md section 78; `round50/gen74/`).
- BT1: held. Default 32.23 tokens/s at 2 sequences (section 78 on: 31.71-31.81, 1.3% above), `=0` 12.91 (12.79-12.81).


## BU. x3 and the columns kernel on an RTX A5000 (2026-11-09, before the run)

`results/pods/pod_run_cols.sh` (as the bundle's `pod_run.sh`), patch at repo commit dd49f49 (x3 and columns on by default), RunPod RTX A5000, Qwen2.5-1.5B BF16 and idx8 as in section 68. `llama-batched-bench -npp 128 -ntg 64 -npl 1,2,4,8`, two runs: plain, x3 with columns (default), x3 with `LLAMA_IDX8_X3_COLS=0`, idx8 (`LLAMA_IDX8_X3=0`).
- BU1. Exact: GPU check 0 wrong (one column, and 8 and 3 columns).
- BU2. One sequence: x3 / plain generation time 1.15-1.45x (section 68: idx8 1.85x; x3 removes about a quarter of the coded time, sections 72-73).
- BU3. Four sequences: columns on at least 1.5x the rate of columns off, and on / plain time 0.9-1.3x.
- BU4. Eight sequences: on / plain time 0.9-1.2x (the decode is shared by more tokens).
- BU5. Cost under $0.40.

Note BU (2026-11-09, before the run): no RTX A5000, A6000 or A4500 could be created (secure and community); the run goes to the first of RTX 3090, RTX 4090, A40, L40S, RTX 5090, RTX 2000 Ada that can be created. BU2-BU4 are kept as written; for a GPU other than the A5000 the one-sequence baseline of BU2 comes from the same run (no earlier idx8 figure on the 3090, 4090, A40 or L40S).

Results BU (2026-11-09, RESULTS.md section 79; RTX 4090; `results/pods/r4090_cols/`).
- BU1: held. 0 wrong (1, 8 and 3 columns).
- BU2: missed, better: x3 / plain 1.05x at one sequence.
- BU3: missed. Columns on 0.96x columns off at 4 sequences; on / plain 2.29x.
- BU4: missed. On / plain 4.1x at 8 sequences.
- BU5: missed. $0.50 (4090 in place of an A5000).


## BV. One warp per row for the x3 product by 2-8 vectors (2026-11-09, before the run)

Hypothesis (from section 79): `fused_mmvf_x3_c*` reads each x column as 16 bytes per lane at a 256-byte stride (one block of 64 weights per lane), so each load touches 32 cache lines; on the RTX 4090 that cost, paid once per column, sets the time (a constant 5.6e11 weight-columns/s at 2, 4 and 8 columns). New kernel `fused_mmvf_x3_r*` (`LLAMA_IDX8_X3_ROWS`, default 1 on Volta and newer, 0 below; 2 also for one column): one warp per output row, lane l takes weights 2l and 2l+1 of each block, so a warp reads 256 contiguous bytes of each column; escapes located by two ballots per block from a per-row offset (`esc_row`, 4 bytes per row); no shared memory.

GTX 1050 Ti (`run_bv.sh`, Qwen2.5-1.5B coded, `llama-batched-bench -npl 1,2,4,8`, two runs):
- BV1. Exact: GPU check 0 wrong with `LLAMA_IDX8_X3_ROWS=2` (one column, 8 and 3 columns); two mutants (every column reads column 0; the escape count drops the odd weights) each give wrong weights.
- BV2. 2-8 sequences: rows / old columns kernel time 0.9-1.3x (this GPU is limited by memory, and the new kernel spends more instructions per weight on the decode).
- BV3. One sequence, `=2`: rows / `fused_mmvf_x3` time 0.95-1.4x.

RTX 4090 or the cheapest Volta-or-newer GPU available (pod, `LLAMA_IDX8_X3_COLS=8`):
- BV4. Exact as BV1.
- BV5. 8 sequences: rows kernel at least 1.5x the slot path's rate (section 79: 705 tokens/s on the 4090), and generation time no longer in proportion to the columns (time at 8 / time at 2 under 2.5; section 79: 4.0).
- BV6. 4 sequences: rows kernel at least 1.3x the slot path.
- BV7. One sequence, `=2`: rows / `fused_mmvf_x3` time 0.9-1.2x.
- BV8. Cost under $0.60.

Results BV (2026-11-09, RESULTS.md section 80; `round50/gen75/`, `results/pods/r4090_rowss/`).
- BV1: held. 0 wrong; both mutants wrong (1.35e9 and 3.05e7 weights).
- BV2: held at 2 (1.20x) and 4 sequences (0.94x); missed on the good side at 8 (0.62x).
- BV3: missed. 1.86x.
- BV4: held. 0 wrong (RTX 4090).
- BV5: held. 1.59x the slot path at 8 sequences; time at 8 / at 2 1.26.
- BV6: held. 1.82x at 4.
- BV7: missed. 1.23x.
- BV8: held. About $0.44.


## BW. The row kernel's defaults on the GTX 1050 Ti (2026-11-09, before the run)

Patch at section 80's commit (row kernel from 4 columns below Volta, `LLAMA_IDX8_X3_COLS` default 8). `run_bw.sh`, nothing set.
- BW1. Rates within 3% of section 80's: 2 sequences the old kernel's (`S_TG` about 32.9), 4 and 8 the row kernel's (about 41.8 and 60.7).

Results BW (2026-11-09, `round50/gen76/`).
- BW1: held. 32.00 / 32.24 at 2 sequences (-2.7%, -2.0%), 42.44 / 41.86 at 4, 59.31 / 59.13 at 8 (-2.3%, -2.6%).

## BX. Why one warp per row is faster in `mmvq` on Pascal: row length, row count, loop use (2026-11-11, before the run)

Section 36 set 1 warp per block at one column below Volta (0.69-0.89 of the 4-warp table's time per token on 8
files) and left the cause unlocated; its first hypothesis, idle threads, was rejected on one count (a Q8_0 row of 64
blocks fills 128 threads). Known before writing: section 36's per-token ratios; mixed-precision-quantization's
stock-build control of 2026-11-11 (pure Qwen3-1.7B files on the GPU, stock / patched 1.305 Q4_K, 1.186 Q5_K, 1.090
Q6_K, 1.142 Q8_0, the whole token). None of this run's data.

The hypothesis written now, from reading `mul_mat_vec_q` (`mmvq.cu`): a block of `nw` warps covers `nw * s` weight
blocks per iteration of its K loop (`s` = vdr * 32 / qi: 2 for Q4_K and Q6_K, 8 for Q8_0; vdr is 2 for all three in
this tree), so a row of `b` = K / qk weight blocks leaves part of the last iteration idle unless `nw * s` divides
`b`. At 4 warps a Qwen2.5-1.5B row of K 1536 uses 6 of 8 slots on Q4_K and Q6_K and 48 of 64 on Q8_0; a Qwen3-1.7B
row of K 2048 or 6144 uses all of them. That would explain why Q6_K gained 0.689 per token on Qwen2.5-1.5B and only
1/1.090 = 0.917 on Qwen3-1.7B. It does not explain Q4_K's 1/1.305 = 0.766 on Qwen3-1.7B with every slot used, so a
second cost is assumed: per block (the shared-memory sum and barrier of 4 warps, which 1 warp skips) against work per
warp, smaller as the loop grows. Upstream's own GB10 path reasons the same way about odd trip counts
(`should_halve_iters`).

Run: `run_bx.sh` (`mmvq_shapes/mmvq_shapes.cpp`: one MUL_MAT of one column, M copies of the matrix in one graph for
at least 64 MB read per compute, 21 timed computes per process, median; the time includes each node's q8_1
quantization of the vector). Libraries built at 1, 2 and 4 warps from the patched tree (`GQZ_MMVQ_NWARPS`), 3 rounds
in rotating order. Types Q4_K, Q6_K, Q8_0; K 512-16384 at N 4096 (14 lengths), N 256-65536 at K 2048. Table
`mmvq_shapes_table.py` (tests `test_mmvq_shapes_table.py`, 3 mutants). Ratio = time at 1 warp / time at 4 warps,
median over rounds of each round's ratio; "use4" = share of the 4-warp loop's slots with a block to read.

- BX1. Loop use: for each type, over K 1536-12288 at N 4096, the mean ratio of shapes with use4 below 1 is lower than
  that of shapes with use4 = 1 by at least 0.08.
- BX2. Loop length: for each type the ratio at K 16384 is at least 0.03 above the ratio at K 2048 (less gain as each
  warp's loop grows).
- BX3. K 2048, N 4096 (Qwen3-1.7B's hidden size): Q4_K 0.65-0.85, Q6_K 0.80-0.97, Q8_0 0.75-0.95.
- BX4. K 1536, N 4096 (Qwen2.5-1.5B's): Q6_K at most 0.78, Q8_0 at most 0.85.
- BX5. Row count: at K 2048 the ratio moves by at most 0.06 over N 1024-65536, for each type.
- BX6. Registers (`cuobjdump --dump-resource-usage`): for each type the 1-warp kernel uses at least as many registers
  as the 4-warp one (launch bounds of 32 against 128 threads).
- BX7. 2 warps lie between: on shapes whose 2-warp loop uses every slot, ratio(1 warp) <= ratio(2 warps) <= 1.00 on
  at least 80 %.
- BX8. Check: every library within 0.02 relative L2 of the host sum in double on every shape (the vector is rounded
  to 8 bits on the GPU); the mutant that drops one K block above 0.02 on all 6 shapes it runs.

If BX1 and BX2 hold, the gain is located in the loop's shape (use of the last iteration, and a cost per block
amortized by loop length), and a card's best warp count follows from K, qk, vdr and the cost per block, which can be
measured per card. If neither holds, the cause is elsewhere (occupancy, latency), and phase 2 tests those.
Estimate: 30-45 min of the desktop.

Results BX (2026-11-11, `round51/gen77/`, RESULTS.md section 81).
- BX1: held on 1 of 3 (Q8_0 difference 0.247; Q4_K 0.078, Q6_K 0.025), and the reasoning rejected: the gain follows
  iterations per thread at 4 warps, and at equal iterations the ratio rises with K, not with idle slots.
- BX2: held, 3 of 3 (K 2048 to 16384: 0.631 to 1.037, 0.825 to 1.014, 0.707 to 1.054).
- BX3: held on 1 of 3. Q6_K 0.825; Q4_K 0.631 and Q8_0 0.707, more gain than the ranges.
- BX4: held on 1 of 2. Q8_0 0.570; Q6_K 1.049 (4 warps take `small_k` there).
- BX5: missed, 3 of 3 (spread 0.11, 0.09, 0.08): the per-node time weighs more at small N.
- BX6: held (registers equal, 46, 56, 64).
- BX7: missed (6 of 13, 1 of 13, 4 of 16).
- BX8: held (5.11e-3 to 5.62e-3; mutant 0.146-0.416 on 6 of 6).

## BY. The per-block cost of 4-warp `mmvq` blocks, and the 1-warp gain in whole models (2026-11-11, before the run)

Known before writing: section 81 (BX): the gain follows iterations per thread at 4 warps; 4 warps with 4 rows per
block (`small_k`, K 512-1536 on Q4_K and Q6_K) are as fast as 1 warp; registers equal unfused, but the 4-warp
`small_k` kernels with gate and up fused take 92-128 registers. Section 36's per-token ratios (Qwen2.5-1.5B Q6_K
0.689, Q4_K_M 0.732, Q8_0 0.829) and the stock-build control (Qwen3-1.7B pure, 1/1.305, 1/1.090, 1/1.142).

Run `run_by.sh`: two libraries built from the same source as section 81's: `nw4nored` (warps 1-3 return after their
loop, warp 0 sums only its part; wrong by design, timing only) and `nw4r4` (4 rows per block at every K). Single
products at K 1024-8192, N 4096, three types, 3 rounds with nw1 and nw4. Then six models (Qwen2.5-1.5B Q4_K_M, Q6_K,
Q8_0; Qwen3-1.7B pure Q4_K, Q6_K, Q8_0), `llama-gqz-prof -np 32 -n 128`, median ms per token of round 1, 3 rounds in
turn of nw1, nw4 and nw4 with `LLAMA_MMVQ_SMALL_K=0`; one per-node profile of each.

- BY1. The cross-warp sum is a large part of the cost: nw4nored / nw4 at most 0.85 at K 2048 on Q4_K and Q8_0; at
  K 8192 within 0.95-1.05 on all three types.
- BY2. More rows per block remove the cost: nw4r4 / nw1 within 0.85-1.15 at K 2048 on each type.
- BY3. Check: nw4r4 within 0.02 relative L2 of the host sum on every shape; nw4nored above 0.02 on every shape.
- BY4. Per token, nw1 / nw4: Qwen2.5-1.5B Q6_K 0.62-0.78, Q4_K_M 0.65-0.82, Q8_0 0.75-0.90; Qwen3-1.7B Q4_K
  0.70-0.85, Q6_K 0.85-0.97, Q8_0 0.80-0.93.
- BY5. `small_k` off at 4 warps, per token / nw4: Qwen2.5-1.5B Q6_K at most 0.92 (its fused 4-row kernel at 128
  registers is the slow one); Qwen3-1.7B files 0.98-1.02 (no row of K 2048 or 6144 takes `small_k`).
- BY6. In Qwen2.5-1.5B Q6_K's profile the fused ffn gate/up node carries at least half of the summed MUL_MAT time
  difference nw4 - nw1.

Estimate: 35-50 min of the desktop.

Results BY (2026-11-11, `round51/gen78/`, RESULTS.md section 82).
- BY1: missed at K 2048 (nw4nored / nw4 0.926 Q4_K, 0.974 Q8_0, against at most 0.85): the cross-warp sum is a small
  part; held at K 8192 (0.997, 1.003, 1.018).
- BY2: held on 2 of 3 (nw4r4 / nw1 0.876 Q4_K, 0.886 Q8_0); Q6_K 0.843, below the range (faster).
- BY3: held (nw4r4 5.11e-3 to 5.39e-3; nw4nored 0.73-0.89 on every shape).
- BY4: held, 6 of 6 (0.689, 0.732, 0.835; 0.779, 0.937, 0.881).
- BY5: held (Qwen2.5-1.5B Q6_K 0.791; Qwen3-1.7B 0.999-1.002).
- BY6: held (0.837).

## BZ. Rows per block at one column below Volta, as a default (2026-11-11, before the run)

Known before writing: section 82 (4 warps with 4 rows per block 0.767-0.904 of 1 warp on single products from K
2048, slower at K 1024; the 4-row fused gate/up kernel at 4 warps is the slow one on Qwen2.5-1.5B Q6_K). Run
`run_bz.sh`: libraries at 1, 2, 4 warps with 2 or 4 rows per block at every K (`small_k`'s choice overridden),
from section 81's source; single products at K 1536, 2048, 6144, 8960 (the models' row lengths), N 4096, with nw1,
nw2, nw4 too, 3 rounds; six models per token with nw1 and nw1r4, nw2r2, nw4r4b, 3 rounds in turn.

- BZ1. A row's sum does not change with the rows per block: each row variant's output bytes (`out_fnv`) equal those
  of the library with the same warps and one row, on all 12 shapes.
- BZ2. Single products: for each type the fastest row variant is at most 0.92 of nw1 at K 2048, and at most 0.95 at
  K 6144 and 8960.
- BZ3. At K 1536 no row variant is more than 5 % faster than nw1 on Q6_K.
- BZ4. Per token, the fastest of nw1r4, nw2r2, nw4r4b at most 0.95 of nw1 on each Qwen3-1.7B file; on Qwen2.5-1.5B
  Q6_K nw4r4b at least 1.05 of nw1.
- BZ5. nw1r4's generated tokens equal nw1's on all six models.

Estimate: 45-60 min of the desktop.

Results BZ (2026-11-11, `round51/gen79/`, RESULTS.md section 83).
- BZ1: held, 12 of 12 shapes (output bytes equal to the same-warp, one-row library).
- BZ2: held (fastest row variant / nw1 at K 2048: 0.789, 0.827, 0.867; at K 6144 and 8960: 0.743-0.869).
- BZ3: missed (Q6_K at K 1536: nw1r4 0.832, 17 % faster).
- BZ4: held (Qwen3-1.7B: nw2r2 0.918, 0.945, 0.894; Qwen2.5-1.5B Q6_K nw4r4b 1.459).
- BZ5: held, 6 of 6.

## CA. Warps and rows per block by type, plain and fused products apart, on the GTX 1050 Ti (2026-11-12, before the run)

Known before writing: section 83 (single plain products: a row variant at 0.743-0.878 of the 1-warp default on 12
shapes, 1 warp with 4 rows within 0.012 of the best on 9; per token 2 warps with 2 rows 0.894-1.009 on six files;
with 4 rows the fused gate/up kernels take more registers, a hypothesis for why 4 rows lose per token). Run
`run_ca.sh` with `mmvq_ca/mmvq_ca.patch` (four macros: warps and rows at one column for plain products and for
products with fusion, by type, on the GENERIC and PASCAL tables). Phase A: Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS; six plain
shapes and three gate/up pairs (`mmvq_shapes ... glu`, which the backend fuses), with orig, ca0 (the patch, every
macro 0), w1r1, w1r2, w1r4, w1r8, w2r1, w2r2, w2r4, w4r1, w4r2, w4r4, 3 rounds; a mutant (mutf). `ca_table.py choose`
sets the rule. Phase B: the rule's single products against orig, 3 rounds; per token on 14 files (Qwen2.5-1.5B and
gemma-2-2b-it Q4_K_M, Q6_K, Q8_0, IQ4_XS; Qwen3-1.7B pure Q4_K, Q5_K, Q6_K, Q8_0 and the C3 Q4_K_M, Q5_K_M) with
orig, rule, ca0, w2r2, w1r4, 3 rounds.

- CA1. The patch with every macro 0 changes nothing: ca0's output bytes equal orig's on all 45 shapes and its time
  is 0.97-1.03 of orig's on at least 43.
- CA2. Rows do not change a row's sum: every w<W>r<R> with R > 1 has the output bytes of w<W>r1 on all 45 shapes,
  plain and fused. The mutant fails the relative-L2 check on the three gate/up pairs and passes on the plain shapes.
- CA3. Plain products: for Q4_K, Q6_K and Q8_0 the chosen variant has 1 warp and 4 or 8 rows, with a geometric
  mean of time / orig of 0.75-0.90.
- CA4. Fused gate/up: on Q6_K the chosen variant has at most 2 rows, and w1r4's geometric mean is above w2r2's.
  For each of the five types the chosen fused variant is at most 0.95 of orig.
- CA5. Per token the rule is at most 0.97 of orig on at least 10 of 14 files and above 1.01 on none; it is within
  0.01 of the best of w2r2 and w1r4, or faster, on at least 11 of 14.
- CA6. ca0 per token 0.98-1.02 of orig on all 14 files, with the same generated tokens.
- CA7. Where every type of a file runs with 1 warp under the rule, its generated tokens equal orig's.

Estimate: 1.5-2 h of the desktop (13 builds of about 70 s; about 1,700 single products of about 0.5 s; 210 model
runs of 7-10 s).

Results CA (2026-11-12, `round51/gen80/`, RESULTS.md section 84). The run took about 1 h 10 min.
- CA1: missed. Output bytes equal on 45 of 45; time 0.97-1.03 on 41 of 45 (0.762-1.076 by median, 0.94-1.03 by the
  minimum of each process): some short products run in two modes within one process.
- CA2: held, 45 of 45; the mutant fails on the three gate/up pairs (relative L2 0.85-0.89) only.
- CA3: held (1 warp with 4 rows on all five types; Q4_K 0.821, Q6_K 0.859, Q8_0 0.885).
- CA4: partly missed. Q6_K's fused choice has 2 rows, and w1r4's geometric mean (1.074) is above w2r2's (0.996); but
  the fused choice is above 0.95 on Q6_K (0.960), Q8_0 (0.957) and IQ4_XS (1.000).
- CA5: held (at most 0.97 on 13 of 14, none above 1.01; within 0.01 of the better uniform variant or faster on 14).
- CA6: held (0.996-1.013, same tokens on 14 of 14).
- CA7: held (1 warp for every type; same tokens on 14 of 14).

## CB. Section 84 on the GENERIC table: one Ampere and one Ada GPU (2026-11-12, before the run)

Known before writing: predictions CA (the desktop run had not finished). Run `results/pods/pod_run_cb.sh` on a rented
RTX 3090 (sm_86) and RTX 4090 (sm_89): the same libraries, shapes, rule procedure and configurations as CA, built for
the pod's GPU from `gqz_stream.patch` and `mmvq_ca.patch`; orig here is llama.cpp's GENERIC table (4 warps at one
column, small_k's rows when K is short). Working set per compute at least 256 MB (the 4090's L2 is 72 MB). Per token
on the eight bartowski files (Qwen2.5-1.5B and gemma-2-2b-it, Q4_K_M, Q6_K, Q8_0, IQ4_XS).

- CB1. ca0's output bytes equal orig's on all 45 shapes, and its time is 0.97-1.03 of orig's on at least 40, on each GPU.
- CB2. As CA2 on each GPU (bytes of w<W>r<R> equal w<W>r1's; the mutant fails on the gate/up pairs only).
- CB3. On each GPU, for at least 3 of the 5 types, a variant's geometric mean over the plain shapes is at most 0.95
  of orig's.
- CB4. On each GPU the chosen plain variant differs from the GTX 1050 Ti's (CA) for at least 2 of the 5 types.
- CB5. Per token the rule is 0.93-1.01 of orig on all 8 files on each GPU, and its median over the 8 files is
  closer to 1 than the rule's median on the desktop's 14 files.
- CB6. ca0 per token 0.98-1.02 of orig, with the same tokens, on 8 of 8 files on each GPU.

Results CB (2026-11-12, `results/pods/{r4090_cbs,a40_cbs}/`, RESULTS.md section 84b). No RTX 3090 could be created;
an A40 (same GA102 chip) ran in its place.
- CB1: held on both (bytes 45 of 45; time 0.998-1.002).
- CB2: held on both.
- CB3: missed on both (best plain geometric mean per type 0.967-0.995 on the 4090, 0.958-0.997 on the A40).
- CB4: held (all five types differ from the 1050 Ti's choice on both).
- CB5: held on the 4090 (0.954-1.008, median 0.987); missed on the A40 (0.907 on Qwen2.5-1.5B IQ4_XS, under 0.93;
  median 0.969, closer to 1 than the desktop's 0.922 as predicted).
- CB6: held on both (0.986-1.012, same tokens 8 of 8).

## KA. KV cache types in llama.cpp on the GTX 1050 Ti (2026-11-12, before the run)

Known before writing: llama.cpp 8f97d82da keeps K and V in f16 by default, with flash attention `auto`; for a
quantized K or V it applies a Hadamard rotation (K: the largest power of two dividing the head size; V: 64) unless
`LLAMA_ATTN_ROT_DISABLE=1`; the default build compiles the flash-attention vector kernel for the K-V pairs q4_0-q4_0,
q8_0-q8_0, f16-f16, bf16-bf16 only (`GGML_CUDA_FA_QUANTS`), and other pairs convert K and V to f16 on every call. No
measurement seen. Run `results/kv/run_ka.sh` with the stock build on Qwen3-1.7B pure Q6_K (`aq_pure_Q6_K.gguf`; Q8_0
plus an 8k f16 cache does not fit the 4 GB), texts L1 (English) and L3 (code) of the mixed-precision repo's long-context
set, contexts 4096 and 8192 (16,384 scored tokens each), KLD against the f16 cache's logits; llama-bench pp512 and
tg64 at depths 0, 4096, 8192.

- KA1. Control: f16 against its own base, mean KLD under 1e-5 and same top token on at least 99.9 % of positions.
- KA2. q8_0 (rotated): mean KLD at most 0.003 on all four text-context pairs.
- KA3. q4_0 (rotated): mean KLD 0.01-0.06, at least 5 times q8_0's, on all four.
- KA4. Without the rotation q4_0's KLD is at least 1.3 times the rotated one's on all four; for q8_0 the two differ
  by under 0.002.
- KA5. The cache size in the log follows the formats' bits per value: q8_0 8.5/16 and q4_0 4.5/16 of f16's.
- KA6. tg64 at depth 8192, rate / f16's: q8_0 and q4_0 at least 0.95; q8_0-q4_0 and q5_1 (no compiled kernel) at most
  0.8.
- KA7. f16 with flash attention off: tg64 at depth 8192 at most 0.9 of f16 with it on.
- KA8. bf16 mean KLD at most 0.002 on all four.

Estimate: about 1 h of the desktop after CA.

Results KA (2026-11-12, `results/kv/desktop/ka1/`, RESULTS.md section 85). The run took about 1 h.
- KA1: held (KLD 0.000000; same top token 99.994-100 %).
- KA2: held (0.002218-0.002850).
- KA3: missed (q4_0 0.283-0.348).
- KA4: partly missed (q4_0 without rotation 4.4-6.6 times the rotated; q8_0's two differ by 0.0048-0.0077).
- KA5: not checked (the cache size is not printed at the default log level).
- KA6: held (q8_0 1.001, q4_0 0.959, q8_0-q4_0 0.593, q5_1 0.479).
- KA7: held (0.418).
- KA8: held (0.001382-0.001726).

## KB. KV cache types on the rented GPUs (2026-11-12, before the run)

As KA, in `pod_run_cb.sh` on the RTX 3090 and RTX 4090: Qwen3-1.7B Q8_0 (Qwen/Qwen3-1.7B-GGUF), WikiText-2 test,
contexts 4096, 16384, 32768 (16,384 scored tokens each), depths 0, 4096, 16384, 32768.

- KB1. KA1, KA2 (q8_0 at most 0.003), KA4 and KA5 hold at all three contexts on both GPUs.
- KB2. q4_0's KLD at context 32768 is at least its KLD at 4096.
- KB3. tg64 at depth 32768 (the f16 cache read per token, 3.8 GB, is twice the weights): q8_0 at least 1.1 times
  f16's rate and q4_0 at least q8_0's; the pairs without a compiled kernel at most 0.7 of f16's.

Estimate: each pod about 75 min, about $0.30 (3090) and $0.45 (4090).

Results KB (2026-11-12, `results/pods/{r4090_cbs,a40_cbs}/out/kv/`, section 85; the A40 ran in place of the 3090).
- KB1: partly missed (KA1, KA2 and the q4_0 half of KA4 held on both; q8_0 with and without rotation differ by
  0.0026-0.0051; KA5 not checked).
- KB2: missed on both (q4_0 at 32k 0.250, at 4k 0.275 and 0.278).
- KB3: held (q8_0 1.283, 1.240; q4_0 1.482, 1.329; pairs without a kernel 0.513-0.531).

## KC. Compiling the K-V pairs the default build lacks, and K/V sensitivity on two more families (2026-11-12, before the run)

Known before writing: the pods' KB runs and the first half of the desktop's KA run (Qwen3-1.7B: q8_0 KLD 0.002-0.003,
q4_0 0.24-0.35, q8_0 K with q4_0 V 0.005-0.008, all with the rotation; the pairs without a compiled kernel at 0.51-0.53
of f16's generation rate at depth 32768 on the pods). Run `results/kv/run_kc.sh`: the stock tree built again in
`build-faq` with `GGML_CUDA_FA_QUANTS` plus q8_0-q4_0 and q8_0-q5_1; llama-bench on the KA model (Qwen3-1.7B pure Q6_K)
at depths 0, 4096, 8192 with both builds; KLD on L1 at context 4096 (8 chunks) for q8_0, q4_0, q8_0 K with q4_0 V
and q4_0 K with q8_0 V on Qwen3-1.7B, Qwen2.5-1.5B Q8_0 and gemma-2-2b-it Q6_K, stock build, and the two new pairs
with the new build on Qwen3-1.7B.

- KC1. With q8_0-q4_0 compiled, no fallback warning, and q8_0 K with q4_0 V generates at depth 8192 at least 0.95 of
  q8_0's rate (both with the new build).
- KC2. The new build's KLD for q8_0 K with q4_0 V on Qwen3-1.7B is within 10 % of the stock build's.
- KC3. q8_0 K with q5_1 V has a KLD at most that of q8_0 K with q4_0 V.
- KC4. K is the sensitive half on all three families: q4_0 K with q8_0 V has at least 5 times the KLD of q8_0 K with
  q4_0 V.

Estimate: 45-75 min of the desktop (most of it the build).

Results KC (2026-11-12, `results/kv/desktop/kc1/`, section 85). The run took about 40 min.
- KC1: missed by 0.001 (no fallback warning; q8_0-q4_0 at depth 8192 0.949 of q8_0's rate; 1.83x the default build's).
- KC2: held (0.008264 in both builds).
- KC3: held (0.003990).
- KC4: held on Qwen3-1.7B (41x) and Qwen2.5-1.5B (974x); missed on gemma-2-2b-it (1.57x).

## KD. q8_0-q4_0 compiled into our build; autotune suggests KV cache types (2026-11-12, before the run)

At the author's request (2026-11-12): no rows-per-block rule made default (autotune should find such settings), the pair
q8_0-q4_0 compiled into our patch's build, and autotune made to test KV cache types and suggest them. Changes:
`gqz_stream.patch` adds q8_0-q4_0 to the default `GGML_CUDA_FA_QUANTS`; `autotune.py` gains a KV step (`KV_TYPES`,
`kv_choose`, `kv_cache`, `--kv-only`, `--no-kv`). Run `results/kv/run_kd.sh` on the desktop: llama-bench f16 on
Qwen3-1.7B pure Q6_K before and after rebuilding `build-cuda` with the new list; then autotune on Qwen3-1.7B (whole run,
`--no-kld`), and `--kv-only` on Qwen2.5-1.5B Q8_0 and gemma-2-2b-it Q6_K, text C1p.txt.

- KD1. After the rebuild no pair of `KV_TYPES` raises the "converted to f16" alert, on all three models.
- KD2. f16 generation rate after the rebuild within 3 % of before, at depth 0 and 4096 (only kernel instances added).
- KD3. q4_0-q4_0 is not suggested on the two Qwen models (KLD over 0.01) and is suggested on gemma-2-2b-it (section 85:
  0.005 at context 4096).
- KD4. On Qwen3-1.7B the smallest suggestion is q8_0-q4_0, and no type is suggested as at least 98 % of f16's speed at
  depth 8192 (section 85, new build: q8_0-q8_0 0.963, q8_0-q4_0 0.914 of f16).
- KD5. The KLD of q8_0-q8_0 and q8_0-q4_0 on Qwen3-1.7B at context 2048 on C1p is within a factor 2 of section 85's
  (0.0024 and 0.0083 at context 4096 on L1).
- KD6. The whole run on Qwen3-1.7B finishes with exit 0, the KV table in report.md and the suggestion in best_plain.env.

Estimate: 50-80 min of the desktop (about 25 of them the build).

Results KD (2026-11-12, `results/kv/desktop/kd1/`, section 86). The runs took about 75 min, the extra checks included.
- KD1: held (no "converted to f16" alert on any of the three models).
- KD2: missed as stated, then not confirmed as a loss: the single before/after pair gave 47.5 -> 49.7 tokens/s at depth 0
  and 41.4 -> 35.8 at 4096; three alternated rounds with a rebuilt old-list build gave equal rates at 4096 and 0.82-0.89 at
  8192; eight more alternated rounds at depth 8192 alone gave per-round medians of 33.8-34.0 in both builds.
- KD3: held (q4_0-q4_0 KLD 0.43 and 5.89 on the Qwen models, not suggested; 0.0063 on gemma-2-2b-it, suggested).
- KD4: held (smallest suggestion q8_0-q4_0; at depth 8192 q8_0-q8_0 at 0.976 and 0.913 of f16 in two runs, under 0.98).
- KD5: held (0.002461 against 0.0024; 0.007569 against 0.0083).
- KD6: missed in the first run: exit 0 and the table, but no suggestion, because the cache size was read from a log line
  llama.cpp does not print at its default verbosity (section 85 had said so). Fixed by estimating the size from the
  header; the rerun suggests on all three models.

## RT. Warps and rows per block at one column chosen at run time; autotune tries them (2026-11-12, before the run)

At the author's request (2026-11-12): section 84's rule stays off by default and autotune should find it. The rule was
compile-time (`GQZ_CA_*` macros); `results/generation/mmvq_rt/apply_mmvq_rt.py` makes it two run-time switches in our
tree's `mmvq.cu`, `LLAMA_MMVQ_PLAIN=WxR` and `LLAMA_MMVQ_FUSED=WxR` (W, R in 1, 2, 4; nine kernels per type and fusion
compiled ahead; Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS at one column on the GENERIC and PASCAL tables; unset = as before).
autotune gains the two switches (values `-`, 1x4, 1x2, 2x2, 4x1 and `-`, 1x2, 1x1, 2x1, 4x1). Run `run_rt.sh` on the
desktop: a mutant build (plain products launched with R rows of grid but one row in the kernel), then the real build,
both checked by `rt_check.py` on 5 types x 3 shapes (2 plain, 1 gate/up pair) against the old library (build-kdold,
section 86); then autotune (`--no-kld --no-kv`) on Qwen2.5-1.5B Q4_K_M, gemma-2-2b-it Q4_K_M, Qwen3-1.7B pure Q6_K.

- RT1. Unset, the output bytes equal the old library's on all 15 cases.
- RT2. Each of the nine pairs: the log shows 32W threads and R rows with the right fusion flag, set by the variable of
  its mode; relative L2 under 1e-2; equal bytes across R at one W; the other mode's variable and an invalid value
  (3x1, with a warning) change nothing. All checks pass on the real build.
- RT3. The mutant fails rt_check (plain products with R 2 or 4).
- RT4. autotune picks `LLAMA_MMVQ_PLAIN=1x4` on all three files (section 84's plain rule).
- RT5. autotune picks `LLAMA_MMVQ_FUSED` 1x2 or keeps the default on all three, never 2x1 or 4x1.
- RT6. Confirmed generation at depth 0, time tuned / defaults within 0.03 of section 84's rule column (0.902, 0.886,
  0.932) on each file.

Estimate: 60-100 min of the desktop (two builds of about 10-15 min each, 330 product runs, three autotune runs).

Results RT (2026-11-12, `results/generation/mmvq_rt/desktop_rt1/`, section 87). The run took about 20 min.
- RT1: held (table bytes equal to the old library's on 15 of 15).
- RT2: held (0 failed checks in 180 runs).
- RT3: held (90 failed checks, the plain products with R 2 or 4).
- RT4: missed on two of three: Qwen2.5-1.5B Q4_K_M picked 1x4; gemma-2-2b-it Q4_K_M kept the default although 1x4
  measured 44.1 against 40.1 tokens/s, because the default's second process ran at 37.3 (noise 7.1 %, gain needed
  14.3 %); Qwen3-1.7B Q6_K picked 2x2 (1x4 measured 47.5-51.1 in one process).
- RT5: held (1x2 on Qwen2.5-1.5B; the default on the other two).
- RT6: missed on all three (0.986, 0.989, 0.971): the confirmation of Qwen2.5-1.5B lost 13 % on the prompt in one
  process (the switches do not act on it) and kept the defaults. Single samples at about half rate, and processes
  whose every sample is a few percent slower, appear with every setting.

## RU. autotune with the best of three processes (2026-11-12, before the run)

After RT: tune() measures each value in 3 processes, alternated, and takes the best process's median; the noise is the
gap between the default's two best processes; confirm() runs 3 processes each and compares the best. Same three files
and build as RT (`run_ru.sh`, autotune only, `--no-kld --no-kv`).

- RU1. `LLAMA_MMVQ_PLAIN=1x4` on Qwen2.5-1.5B Q4_K_M and gemma-2-2b-it Q4_K_M; on Qwen3-1.7B pure Q6_K one of 1x4,
  1x2, 2x2.
- RU2. `LLAMA_MMVQ_FUSED` 1x2 or the default on all three, never 2x1 or 4x1.
- RU3. The tuned settings are kept (no loss alert) on all three, with confirmed generation at depth 0, time tuned /
  defaults, at most 0.95 on the two Q4_K_M files and at most 0.98 on Qwen3-1.7B Q6_K.

Results RU (2026-11-12, `results/generation/mmvq_rt/desktop_ru1/`, section 87). The run took about 27 min.
- RU1: held on gemma-2-2b-it Q4_K_M (1x4); missed on Qwen2.5-1.5B Q4_K_M (default kept: 1x4 at 69.53 against 67.89,
  2.4 %, under the 6.8 % needed after the default's processes gave 61.70, 67.89, 65.58) and on Qwen3-1.7B Q6_K (default
  kept: 1x4 at 52.95 against 51.23, 3.4 %, under 3.8 %).
- RU2: held (1x2 on all three).
- RU3: settings kept on all three; time tuned / defaults at depth 0 0.863 on gemma-2-2b-it (held), 0.957 on
  Qwen2.5-1.5B (missed by 0.007), 0.982 on Qwen3-1.7B (missed by 0.002).

## AT. autotune of section 87 on one rented Ampere GPU (2026-11-12, before the run)

The author asked whether autotune can be expected to work on any machine. The version of section 87 (best of three
processes, `LLAMA_MMVQ_PLAIN` / `LLAMA_MMVQ_FUSED`, KV step) has run only on the GTX 1050 Ti. One RTX A6000 (GA102,
the A40's chip; community cloud, secure if none), `results/pods/pod_run_at.sh`: our patch built for the GPU, autotune
(with the CPU KLD, KV step) on Qwen2.5-1.5B-Instruct Q4_K_M, gemma-2-2b-it Q4_K_M, Qwen3-1.7B Q8_0, and gemma-2-2b-it
Q4_K_M a second time.

- AT1. All four runs exit 0 with no failed-run alert.
- AT2. The noise of the two MMVQ switches (gap between the default's two best processes) is at most 2 % on every run.
- AT3. `LLAMA_MMVQ_PLAIN`: default kept on all three files, or a value with under 5 % gain; never 1x4 (section 84b:
  llama.cpp's table near the best for plain products on Ampere, 1x4 slower per token).
- AT4. Confirmed generation at depth 0, time tuned / defaults, between 0.93 and 1.00 on every file (section 84b's A40
  rules: 0.951-1.003 per token on the Q4_K_M files).
- AT5. The KV step suggests a type at least 98 % as fast as f16 at depth 8192 on all three files (section 85: quantized
  caches faster than f16 at depth on the A40 and RTX 4090); never q4_0 K on the two Qwen files.
- AT6. The second gemma-2-2b-it run chooses the same switches and the same KV suggestions as the first.
- AT7. Tuned KLD against the CPU within the alert threshold (1.5 x defaults' + 0.0005) on all files.

Estimate: 60-90 min of the pod (about 15 of them the build), under $0.9.

*Note 2026-11-12, before any result:* no RTX A6000 could be created (community or secure), nor an A5000, RTX 4090, RTX
5090 or RTX PRO 4500 at 16:27-16:28 UTC (`results/pods/{a6000_at_c,a6000_at_s,a5000_at_s,a5000_at_c,r4090_at_c,
r4090_at_s,r5090_at_c,pro4500_at_s}/session.log`); `pod_retry.sh` then created an RTX A5000 (Ampere, GA102, secure)
at 16:29. The predictions are unchanged; their references to the A40 compare across two GA102 cards.

Results AT (2026-11-12, `results/pods/at_retry/at_RTXA5000_secure/`, section 88). Pod 32 min, about $0.14.
- AT1: held (four exits 0; the only alerts are sample spreads of the prompt, 11-21 %).
- AT2: held (0.1-0.6 %).
- AT3: partly missed: default on the two Qwen files; on gemma-2-2b-it 2x2 (+3.2 %) in the first run and 1x4 (+3.0 %,
  tied with 2x2 at 239.3) in the second, so "never 1x4" missed; all gains under 5 %.
- AT4: held (0.964, 0.971, 1.000, 0.939).
- AT5: missed on two of three: Qwen2.5-1.5B no type at 98 % (all quantized caches 0.80-0.82 of f16 at depth 8192);
  gemma-2-2b-it q4_0-q4_0 at 0.990 in the first run and 0.975 in the second; Qwen3-1.7B q8_0-q8_0 at 0.992 (held).
  q4_0 K never suggested on the Qwen files (held).
- AT6: missed: the second gemma-2-2b-it run chose PLAIN 1x4 and FUSED 2x1 (first: 2x2 and the default); its KV
  suggestion was the same type, q4_0-q4_0, as the smallest rather than as fast.
- AT7: held (tuned KLD 0.012131, 0.007093, 0.002204, 0.006669 against defaults' 0.012715, 0.006875, 0.002204, 0.006875).

## RV. autotune with a tie rule and a second look, run twice per file (2026-11-12, before the run)

After section 88 (choices flipped between two runs on one file): `choose()` treats values within the needed gain of
the best qualifying one as tied and takes the first in KNOBS' order; a value other than the default is measured again
against the default in new processes and kept only if `choose()` keeps it again. Known before the run: replaying
`choose()` on the stored first-stage measures gives PLAIN 1x4 in both RTX A5000 gemma-2-2b-it runs (they had chosen
2x2 and 1x4) and still FUSED default then 2x1 there. Run `run_rv.sh` on the desktop (GTX 1050 Ti, section 87's build):
gemma-2-2b-it Q4_K_M and Qwen2.5-1.5B Q4_K_M, two runs each, alternated, `--no-kld --no-kv`.

- RV1. Each file gets the same switches in both runs.
- RV2. gemma-2-2b-it: PLAIN 1x4 and FUSED 1x2; Qwen2.5-1.5B: FUSED 1x2, PLAIN default (as in RU).
- RV3. Confirmed generation at depth 0, time tuned / defaults, at most 0.90 on gemma-2-2b-it and at most 0.97 on
  Qwen2.5-1.5B, in both runs.
- RV4. The second look keeps gemma-2-2b-it's PLAIN 1x4 in both runs (a gain of about 13 % in RU).

Estimate: 40-60 min of the desktop.

Results RV (2026-11-12, `results/generation/mmvq_rt/desktop_rv1/`, section 89). The run took about 40 min.
- RV1: held on gemma-2-2b-it (PLAIN 1x4, FUSED 1x2 in both runs); missed on Qwen2.5-1.5B (PLAIN default in run 1,
  1x4 in run 2; FUSED 1x2 in both).
- RV2: held on gemma-2-2b-it; on Qwen2.5-1.5B held in run 1, missed in run 2 (PLAIN 1x4).
- RV3: held (gemma-2-2b-it 0.882 and 0.883; Qwen2.5-1.5B 0.930 and 0.909).
- RV4: held (second look 44.35 against 40.32 and 44.12 against 40.09).

## MZ. autotune on two files split between GPU and CPU (2026-11-12, before the run)

At the author's request: autotune on models that do not fit the GTX 1050 Ti's 4 GB, one MoE and one dense, Q4_K_M.
DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (16B, 2.4B active, 27 layers, 10.36 GB) and Qwen2.5-Coder-14B-Instruct Q4_K_M
(48 layers, 8.99 GB), bartowski's files (ATTRIBUTION.md). `results/autotune_split/run_mz.sh` on the desktop (4 cores,
23 GiB in WSL): autotune as of repo d9c7824 (CPU KLD on, KV step at depth 4096), then the MoE with all layers on the GPU
and the experts of the first N layers on the CPU (`-ncmoe`, which autotune does not try) against autotune's placement.

- MZ1. Both runs exit 0; placement takes the layer ladder (the files are over 80 % of the GPU's memory).
- MZ2. Qwen2.5-Coder-14B: chosen layers on the GPU 16-21 of 48 (autotune's guess 18), generation 3-6 tokens/s.
- MZ3. DeepSeek-Coder-V2-Lite: chosen layers 6-11 of 27 (guess 8), generation 8-20 tokens/s.
- MZ4. For the MoE, the best `-ngl 99 -ncmoe N` generates at least 1.2x autotune's placement (hypothesis: attention
  and shared weights on the GPU cost less memory than whole layers; the usual practice for MoE models).
- MZ5. The MMVQ switches gain under 5 % on both files when confirmed (most of the time is the CPU's).
- MZ6. Tuned KLD within the alert threshold of the defaults' on both.
- MZ7. KV step: q4_0 K not suggested on Qwen2.5-Coder-14B (sections 85-86: 4-bit K breaks Qwen2.5 models). For
  DeepSeek-V2's compressed attention (MLA) no prediction on the types; the step finishes without a failed run.

Estimate: 3-5 h of the desktop.

Results MZ (2026-11-13, `results/autotune_split/desktop_mz1/`, section 90). autotune 61 min (MoE) and 142 min (dense).
- MZ1: held (both exit 0; layer ladder on both).
- MZ2: held (19 of 48; confirmed generation 4.07 tokens/s).
  *Note 2026-11-13:* `-ngl 19` is 18 of 48 layers plus the output matrix (correction under section 90's table).
- MZ3: held (8 of 27; 15.17 tokens/s).
- MZ4: missed: the best `-ncmoe` (21) generated 13.0-13.3 tokens/s against 15.7-16.8 with autotune's `-ngl 8` (0.81x)
  at depth 0, and 2.1-3.0 against 2.8-4.1 at depth 4096 (`depth_ref/`, measured after the run).
- MZ5: held (time tuned / defaults 0.969 on the MoE, where the tuned settings were the defaults; 1.000 on the dense).
- MZ6: held (tuned = defaults on both, KLD 0.015228 and 0.002462).
- MZ7: missed on Qwen2.5-Coder-14B: q4_0-q4_0 suggested (KLD 0.008252, 1.678x f16 at depth 4096). The MoE step
  finished without a failed run (held).

## CE. Code tests of the two split models, baseline before re-encoding (2026-11-13, before the run)

`results/code_eval/run_ce.sh` with autotune's settings (MoE `-ngl 8`, dense `-ngl 19`, no switch; f16 cache, since
the KV types are suggestions): perplexity on Flask 3.1.0's `src/flask` (16 chunks of 2048 tokens, logits kept on the
desktop for a later KLD), six fixed coding prompts, HumanEval (164 problems, greedy, EvalPlus-style instruction,
`code_eval.py`) through llama-server.

- CE1. Both complete: 164 HumanEval answers with no failed request, six prompt answers.
- CE2. HumanEval pass@1: DeepSeek-Coder-V2-Lite-Instruct Q4_K_M 0.70-0.85; Qwen2.5-Coder-14B-Instruct Q4_K_M
  0.80-0.92 (estimates; the models' published scores were not checked for this prediction).
- CE3. Flask perplexity under 4 on both, and lower for the 14B dense model.

Estimate: 4-6 h of the desktop.

Results CE (2026-11-13, `results/code_eval/desktop_ce1/`, section 91). About 6.5 h of the desktop.
- CE1: held (164 answers each, no failed request; six prompt answers each).
- CE2: held after a harness fix: DeepSeek-Coder-V2-Lite 134/164 (0.817); Qwen2.5-Coder-14B first scored 0/164,
  because it opens code blocks as ``` with "python" on the next line and the extraction kept that line as code
  (NameError on all 164); with the line dropped (`code_eval.py rescore` on the stored answers) 149/164 (0.909).
  The fix leaves the MoE's score unchanged (134).
- CE3: held (Flask perplexity 2.2475 MoE, 2.0074 dense).

## GZ. The two split models in our lossless container, and their speed (2026-11-13, before the run)

The author chose option 1 of three (2026-11-13): code the two Q4_K_M files of sections 90-91 losslessly (GQZ2,
`gguf_pack.py`; Q5_0 is not a GQZ2 type and stays raw) and look at speeds. `results/autotune_split/run_gz.sh` on
the desktop: pack, unpack in Python and with `llama-gqz-unpack`, compare sha256; then three rounds, alternated, of
`llama-bench -p 512 -n 32 -r 3` for the `.gguf`, the `.gqz` decoded at load, and the `.gqz` with
`LLAMA_GQZ_LIVE=1` at autotune's `-ngl` (MoE 8, dense 19) and one and two layers more; peak GPU memory from
nvidia-smi.

- GZ1. Both unpacks give the original file byte for byte, for both models.
- GZ2. Container / file: dense 95-97 %, MoE 95-98 % (Q4_K 96.04 % and Q8_0 93.29 % at B=256 in section 5's files;
  Q5_0 raw).
- GZ3. The `.gqz` decoded at load runs within 3 % of the `.gguf` (same tensors once loaded).
- GZ4. With `LLAMA_GQZ_LIVE=1` at the same `-ngl`, generation is at least 2x slower than the `.gguf` (every GPU layer
  decoded for every token; section 31: GQZ2 per layer 6.96x at batch 1 on a BF16 model fully on the GPU).
- GZ5. LIVE saves at most 5 % of the GPU layers' bytes in GPU memory, and no LIVE configuration (`-ngl` +0 to +2)
  generates faster than the `.gguf` at autotune's `-ngl`.

Estimate: 2-4 h of the desktop (packing in Python about 1 h per file).

Results GZ (2026-11-13, `results/autotune_split/desktop_gz1/`, section 92). The first run packed only the dense
file: `gguf_read.py` did not know Q5_0 and the MoE's pack stopped (fixed in d783b97, test and mutant); the MoE was
packed and timed in a second run (`moe_run2/`). Its `.gguf` was timed in both runs (six rounds).
*Note 2026-11-13:* GZ2 cites "section 5's files" for 96.04 % and 93.29 %; those values are section 10's (Llama-3.2-1B
containers at B=256). The prediction is unchanged.
- GZ1: held (Python and llama-gqz-unpack restore both files byte for byte).
- GZ2: missed on the dense file (98.11 %, over 97 %); held on the MoE (97.92 %).
- GZ3: held on the dense file (generation, best process 4.38 against 4.39 tokens/s; prompt 65.8 against 62.3);
  missed on the MoE (generation 15.91 against 17.04, 0.93; prompt 204.3 against 202.1).
- GZ4: held (dense 0.49 against 4.39 tokens/s, 9x slower; MoE 0.93 against 17.04, 18x slower).
- GZ5: held (no LIVE run faster; one and two layers more were slower still; peak GPU memory not lower).

## QT. The re-quantized 14B dense model through autotune and the code tests (2026-11-13, before the run)

The author's plan (2026-11-13): after re-quantizing, run autotune and the same code tests as CE, and compare. Two files
of Qwen2.5-Coder-14B-Instruct from mixed-precision-quantization (sessions QC and QD, its RESULTS.md): the tuned
Q4_K_M-C3 (same size and layout as bartowski's file; KLD against BF16 0.78-0.88 of our untuned file's, 0.77-0.85 of
bartowski's) and the QD eqtime arm (layers 24-47 partly at Q5_K, output Q6_K; 9,019,609,408 bytes; planned for
`-ngl 17`; KLD against Q8_0 0.72-0.81 of our untuned Q4_K_M-C3's at 0.993 its speed). `results/requant/run_qt.sh`:
autotune as MZ (`--kv-depth 4096`), then `run_ce.sh` with its settings and `KLD=1` against bartowski's Flask logits
(section 91), same build (libggml-cuda f6a352784bb8d893). Baseline: section 91 (dense: Flask PPL 2.0074, HumanEval
149/164) and section 90 (`-ngl 19`, tg 4.07 t/s).

- QT1. autotune places the tuned file at `-ngl 18-19` (bartowski's: 19; same tensor sizes) and the eqtime arm at
  `-ngl 16-18`.
- QT2. Flask perplexity 0.98-1.00 of bartowski's file's (2.0074) for both.
- QT3. HumanEval 145-153 of 164 for both (149 +/- 4: one greedy run per file, a few problems move with any change of
  weights).
- QT4. autotune's generation speed for each file within 0.95-1.05 of bartowski's at its own choice (4.07 t/s).

Estimate: 12-14 h of the desktop (two autotune runs of about 2.4 h, two code-test runs of about 4 h).

*Result 2026-11-14 (RESULTS.md section 93):*
- QT1 held: tuned `-ngl 18`, eqtime `-ngl 18`. But eqtime's 18 did not fit llama-server at `-c 4096` (CUDA out of
  memory at the first HumanEval request); its code tests were rerun at `-ngl 17`. Not foreseen.
- QT2 held: 0.998887 (tuned), 0.995325 (eqtime).
- QT3 held: 149 (tuned), 148 (eqtime, at `-ngl 17`).
- QT4: tuned held (4.03 t/s, 0.990); eqtime missed, above the range (4.38 t/s, 1.076), in a run where processes moved
  between speed levels (section 90).
- Estimate: 13 h of runs as planned (2026-11-13 19:50 to 2026-11-14 11:56 UTC, 7.4 h of it with the desktop down), and
  4.2 h more for the repeated eqtime code tests.

## NX. The 2026-11-14 changes on the desktop: patch build, exactness, llama.cpp's own options, placement at depth (before the run)

After QT ends. The patch of commit f95e5fdc (PASCAL table for cc 6.x only, host-pass guard, `LLAMA_MMVQ_PLAIN/FUSED` on
the TURING and GB10 tables, `LLAMA_CUDA_GRAPHS_PASCAL`, check-mode frees) built on the desktop; then, on the tuned
Qwen2.5-Coder-14B Q4_K_M (QT, `-ngl 18`) and DeepSeek-Coder-V2-Lite Q4_K_M (`-ngl 8`), llama-bench `-p 0 -n 64 -r 3`,
3 processes per setting, alternated. The hypotheses are the 2026-11-13 reading of llama.cpp's source (P1, P4, P10,
B1 of the review), not measurements.

- NX1. The patch builds; `rt_check.py` (section 87) finds 0 wrong outputs; libggml-cuda's sha changes.
- NX2. On the GTX 1050 Ti (cc 6.1) the default launches are those of the previous build: generation at depth 0 within
  2 % of it on both files, every switch unset.
- NX3. `LLAMA_CUDA_GRAPHS_PASCAL=1`: generation within 0.97-1.03 of without, on both split files (P10: 0-1 % split).
- NX4. `-t 3` against llama.cpp's default (4) and `--poll 0` against 50: each within 0.95-1.05 (P4: 0-5 %).
- NX5. Dense file, generation at depth 4096: autotune's `--place-depth 4096` chooses fewer GPU layers than 18, and its
  rate at depth 4096 is at least 1.5x that of `-ngl 18` at depth 4096 (P1's arithmetic: 1.30 to about 3.5 tokens/s).
- NX6. MoE at depth 4096: `-fa 0` generates at least 1.3x as fast as `-fa 1` (B1: flash attention's TILE kernel for
  head sizes 576/512 on Pascal). If not, the depth collapse is not the FA kernel.

Estimate: 2-3 h of the desktop.

*Result 2026-11-14 (RESULTS.md section 94):*
- NX1 held: built (906 s), 0 failed checks in 180 runs, libggml-cuda 30d19b6d3f3435ee.
- NX2 missed as stated: not within 2 %. Dense 0.902-1.021 of the current build by statistic (noise, the two speed
  levels of section 90); MoE 1.050-1.170, every new process faster than every current one (not located).
- NX3 not resolved: dense 0.987-1.129, MoE 0.950-1.036; the noise is larger than the range.
- NX4: `-t 3` missed on the dense file (0.849-0.882, slower), inside or near the range on the MoE (0.891-0.993);
  `--poll 0` not resolved (dense 0.974-1.109, MoE 0.875-0.991).
- NX5 half held: autotune chose fewer layers (`-ngl 17`), but the rate at depth 4096 was 1.069-1.086x, not 1.5x.
- NX6 held: `-fa 0` 2.20-2.45x `-fa 1` on the MoE at depth 4096.
- Estimate held: 2 h 6 min.

## NXS. Where the MoE's speed difference between the two builds sits (2026-11-14, before the run)

At the author's request: find why the NX build generated faster on DeepSeek-Coder-V2-Lite (section 94: every process
1.05-1.17x the current build's). The two trees differ only in the patch's CUDA changes (mmvq.cu host-pass guard and
Pascal table for cc 6.x, ggml-cuda.cu graphs opt-in, idx8-live.cu frees; `diff -r` on the desktop), but the current
build's libraries were built at different times (libggml-base and libggml-cpu 2026-11-06, libggml-cuda and libllama
2026-11-12) and its libllama differs in size (5,357,600 against 5,353,504 bytes) from the same `src/`.
`results/nx/swap_nx.sh`: the libraries swapped through LD_LIBRARY_PATH, 4 rounds alternated.

- NXS1. The NX build is again faster on the MoE: median of 12 samples at least 1.04x the current build's.
- NXS2. The difference follows libggml-cuda: the old binaries with the new libggml-cuda run within 2 % of the new
  build, and the new binaries with the old libggml-cuda within 2 % of the current build. Hypothesis (weak): the host
  pass of the current mmvq.cu returned the PASCAL table where stock returns GENERIC, and some host-side choice for the
  MoE's expert products (mul_mat_id) read it. If the difference follows the other libraries instead, the current build
  is stale against its own source.

Estimate: 20 min of the desktop.

*Result 2026-11-14, first run (`results/nx/desktop_nxs1/`; an earlier attempt failed, every llama-bench exit 127,
no CUDA runtime on the library path, `run_swap_fail127.log`):* NXS1 held, 17.131 / 16.302 = 1.051 (median of 12).
NXS2 refuted: the new binaries with the old libggml-cuda ran at 17.024, the old binaries with the new one at 16.758;
the difference goes with the other libraries or the binaries. The current build's processes ran at about 15.0 or
about 16.9 (per-process medians 15.07, 14.96, 16.91, 16.80); the new build's at 17.04-17.19.

- NXS3 (2026-11-14, before the second run, `ONE=1`): swapped one at a time into the new build, the current build's
  libggml-cpu (built 2026-11-06) brings back the slower processes (median of 12 at most 0.97 of the new build's);
  libggml-base and libllama do not (within 2 %). Hypothesis: the MoE's experts on the CPU dominate generation at
  `-ngl 8`, so the CPU library is where a build difference would show.

*Result 2026-11-14, second run (`results/nx/desktop_nxs2/`):* NXS3 refuted. Median of 12, tokens/s: current build 16.051, NX build 16.804
(1.047), the NX build with the current build's libggml-cpu 16.623 (0.989), libggml-base 16.950 (1.009), libllama and
libllama-common 16.149 (0.961). No single library carries the difference; in three runs only the NX build as built
had no slow process (per-process medians 16.69-17.19).

- NXS4 (2026-11-14, before the run, `results/nx/clean_nx.sh`): the current tree built again from scratch in a new
  build dir runs within 2 % of the NX build (median of 12), and the current build stays at least 3 % below both: the
  difference is the old build's artefact (stale objects or code layout), not a source change of the patch.

*Result 2026-11-14 (`results/nx/desktop_nxs4/`):* NXS4 held. Median of 12: current tree rebuilt 16.925, NX build
16.707 (rebuilt / NX 1.013), current build 16.173 (0.956 of the rebuilt, 0.968 of NX). In this run the NX build also
had slow processes (per-process medians 14.60-17.10), so "only the NX build had no slow process" (second run) does
not hold in general. The rebuilt libggml-base is the same file as the current build's (sha256 cb6870a3dad96ff3).

## FV and NZ. autotune's flash attention step and server check on the desktop; the two speed levels (2026-11-14, before the run)

At the author's request (2026-11-14, after section 95: "autonomous work" on the suggested next steps). NX build (the
reference since section 95); `results/fv/run_fv.sh`; autotune at c6d31af9 (`fa_check`, `server_check`).

FV: `autotune --kv-only --kv-depth 4096` on DeepSeek-Coder-V2-Lite Q4_K_M and on the QD eqtime file.

- FV1. MoE: `-fa 0` suggested; generation at depth 4096 off / on at least 1.8 (section 94: 2.41); KLD of off against
  on under 0.01.
- FV2. MoE: the server check holds at the ladder's placement on the first try.
- FV3 (hypothesis, about even odds). eqtime: if the ladder picks `-ngl 18` or more, the server check takes off at
  least one layer. The section 93 abort may also have depended on what Windows held on the card at that moment.
- FV4. eqtime (GQA, heads of 128): `-fa 0` not suggested (generation at depth off / on under 1.02 or the KLD over the
  limit).

NZ: llama-bench `-p 0 -n 64 -fa 1 -r 3`, 6 rounds alternated, both split files (MoE `-ngl 8`, tuned dense `-ngl 18`):
llama.cpp's defaults, `--cpu-strict 1` (threads pinned to cores), `--prio 2` (high priority; under WSL raising
priority may need privileges, in which case llama-bench only warns).

- NZ1. Defaults: the per-process medians spread (max - min) / max at least 5 % on at least one file (sections 90, 94).
- NZ2 (hypothesis). `--cpu-strict 1`: spread under 3 % on both files, best process within 2 % of the defaults' best.
- NZ3 (hypothesis, weaker). `--prio 2`: spread under 3 % on both files.

Estimate: 2.5-3.5 h of the desktop (NZ about 50 min, autotune about 30 min on the MoE and 1.5-2 h on eqtime).

*Result note 2026-11-15* (RESULTS.md section 96; data `results/fv/desktop_fv1/`):
- FV1 held: `-fa 0` suggested on the MoE; generation at depth 4096 off / on 1.817; KLD 0.006111.
- FV2 held: the ladder chose `-ngl 10` and llama-server held it on the first try.
- FV3 not resolved: the ladder chose `-ngl 17` (no pinned memory), so the condition (18 or more) did not occur; the
  server check held 17.
- FV4 missed: `-fa 0` suggested on eqtime too; generation at depth 4096 off / on 1.206, KLD 0.001588. Prompt at depth
  4096 off / on 0.786.
- NZ1 held: spread 27.9 % (MoE) and 15.5 % (dense).
- NZ2 missed: `--cpu-strict 1` spread 8.1 % and 7.2 %, about half the defaults'; best process 0.999x (MoE) and 1.032x
  (dense) the defaults' best.
- NZ3 not resolved: `--prio 2` failed in every process (exit 1, "failed to set process priority 2: Permission denied");
  the assumption that llama-bench only warns was wrong.
- Estimate missed: 2.0 h (NZ 16 min, the `--prio 2` processes failing at once; autotune 37 min and 64 min).

## LV. Our patch ported to llama.cpp v1.0.0 (2026-11-15, before the run)

At the author's request. Upstream tag `v1.0.0` (commit b1b770d90, 2026-11-13), 632 commits after our base 8f97d82da.
`gqz_stream.patch` applied with `git apply --3way`: 23 conflict blocks in 10 files, resolved by hand (CUDA and core:
12; `ggml-opencl.cpp`, restructured upstream, reapplied hunk by hunk). Upstream changes that bear on the checks:
`quantize_q8_1` now stores d x (sum of the quantized values) as the block sum, not the sum of the floats; CUDA graphs
moved to `graph.cuh` (several instances per graph); a scheduler step that prefetches the next split's inputs
(`ggml_backend_sched_prefetch_inputs`). Desktop GTX 1050 Ti: stock v1.0.0 and patched v1.0.0, both built for sm_61
with the same `GGML_CUDA_FA_QUANTS`; the NX build (patched 8f97d82da) as the old reference.

- LV1. Both trees build at the first try on the desktop (hypothesis, about 60 %: only a CPU build was compiled before).
- LV2. mmvq exactness (`rt_check.py`, section 87's 15 cases x 13 settings): patched v1.0.0 against the NX build,
  0 FAIL, table bytes equal in all 15. Reason: the quantized values are computed as before, and the products of Q4_K,
  Q5_K, Q6_K, Q8_0 and IQ4_XS at one column do not read the block sum (read in `vecdotq.cuh`, not measured).
- LV3. Coded files with patched v1.0.0 (autotune on Qwen3-0.6B BF16 with its idx8 file): `LLAMA_IDX8_CHECK` finds no
  wrong weight, plain and coded generate the same tokens, KLD to the CPU reference within the alert limit.
- LV4. GQZ2 container: `bf16.gqz` against `model-bf16.gguf` (same weights), patched v1.0.0, mean KLD exactly 0 and same
  top 100 %, decoded at load and with `LLAMA_GQZ_LIVE=1`.
- LV5. Speed, generation (llama-bench `-p 512 -n 64 -fa 1 --cpu-strict 1`, 4 rounds alternated, best process's
  median), patched v1.0.0 / NX build: 0.97-1.03 on Qwen2.5-1.5B Q4_K_M (all on the GPU) and the 14B dense split at
  `-ngl 18`. MoE at `-ngl 8`: 0.97-1.08 (the prefetch step may help a split model; hypothesis, weak).
- LV6. Patched v1.0.0 / stock v1.0.0, generation on Qwen2.5-1.5B Q4_K_M: 1.25-1.50 (section 87: 1 warp / 4 warps
  0.732 in time). On the split files 1.00-1.10 (the GPU share of the time is smaller).
- LV7. Prompt 512, patched v1.0.0 / stock v1.0.0: 0.97-1.03 on all three (the patch's prompt changes are switches off
  by default, or Pascal mmq configuration already measured equal; hypothesis).

Estimate: 3-4 h of the desktop (two builds about 15 min each, section 94's 906 s; autotune on 0.6B 30-60 min;
speed 3 builds x 3 files x 4 rounds about 50 min).

*Result note 2026-11-15* (RESULTS.md section 97; data `results/v1/desktop_v1/`, first attempt
`results/v1/desktop_v1_fail_build/`):
- LV1 missed: stock built (787 s); the patched tree failed in 144 s, `mmq.cuh` 1505, `nty` and `ntx` undefined
  (our `LLAMA_MMQ_LOG` line; v1.0.0 names them `nti` and `args.ntj`). Fixed in commit 61d1d4e2; built in 915 s.
- LV2 held: 180 runs, 15 cases, 0 failed checks; table bytes equal to the NX build's in all 15.
- LV3 held: 788 checks, 0 wrong; tokens equal; KLD to the CPU reference 5.5e-05 (plain) and 5.6e-05 (coded). The
  `LLAMA_IDX8_T=512` value aborted (CUDA "invalid argument") in its 3 processes; the same value exited -6 in 8
  autotune runs on 8f97d82da builds (`results/generation/round49/gen6*/*/runs.jsonl`), so it is not from the port.
- LV4 held: the unpacked `.gqz` equals `model-bf16.gguf` byte for byte; mean KLD -0.000000, same top 100.000 %,
  decoded at load and with `LLAMA_GQZ_LIVE=1`.
- LV5 held: generation patched v1.0.0 / NX 1.009 (Qwen2.5-1.5B), 1.003 (dense), 1.048 (MoE).
- LV6 half: 1.392 on Qwen2.5-1.5B held; split files 0.998 (dense) and 1.106 (MoE), both just outside 1.00-1.10.
- LV7 missed: prompt patched / stock 1.057 (Qwen2.5-1.5B) and 1.035 (dense), outside 0.97-1.03; 1.012 (MoE).
- Estimate missed: 1.8 h, the failed build included (00:57-02:45 UTC).

## LW. The v1.0.0 patch on the Intel GPU (2026-11-15, before the run)

At the author's request. `gqz_stream_v1.patch` (sha256 4e5ebf154618720b) on a `git archive v1.0.0`, OpenCL backend,
SSE 4.2 only, static, built on an x86-64 Linux machine with the Khronos headers (as section 43's build, which used the
CUDA toolkit's headers); run on the Intel box (HD Graphics 500, section 43). Section 43's last run (IQ,
`results/intel/out_iq/`) repeated with the new binaries, Qwen3-0.6B F16 and its idx8 file (sha256 00b84fbcf5f675b1,
1719e38f03f4b555); the old binary (8f97d82da + patch at 1d182f4) in the same run as reference. The Q5_K_M file is left out
(not on hand; the box's disk is short). Generation 32 tokens after a prompt of 32, 2 rounds per process, median ms per
token; 3 processes per build, alternated.

- LW1. The SSE 4.2 static build succeeds at the first try (hypothesis, about 85 %: the shared build already passed).
- LW2. The kernels compile at load on the HD 500 and every run exits 0 (hypothesis, about 70 %: upstream added kernels
  since 8f97d82da, such as the narrow-N F16 product, not compiled on Gen9 before; section 43 found one that failed).
- LW3. Greedy tokens of the v1.0.0 binary equal the old binary's (section 43: 6f9c19a43f7c), for llama.cpp's kernels
  (`GQZ_CL_FA=0 GQZ_CL_1ROW=0`), ours on F16 and ours on idx8 (hypothesis, about 60 %: batch-1 kernels are the same code).
- LW4. `LLAMA_IDX8_CHECK` on every weight: 0 wrong of 595,984,384; the mutant (section 43's, 3 tensors) reports wrong
  weights.
- LW5. KLD at batch 1 of ours (F16 and idx8) against llama.cpp's kernels: mean under 0.0001 (section 43: -0.00000).
- LW6. ms per token, v1.0.0 / old binary: 0.95-1.05 for each of the three paths (section 43: 250, 179, 505 ms).
- LW7. Peak RSS within 10 % of section 43's (about 2.09 GB F16, 1.75 GB idx8); no out-of-memory stop.

Estimate: about 1 h (build 10-15 min, copy 2.0 GB, run 35-40 min, of which the full check is 15).

*Result note 2026-11-15* (RESULTS.md section 97, "On the Intel GPU"; data `results/intel/out_lw/`): LW1 held (built at the
first try, 405 s). LW2 held (every run exit 0). LW3 held (tokens 6f9c19a43f7c in all 18 processes, both binaries, three
paths). LW4 held (0 wrong of 595,984,384 weights; mutant 160,465,351 wrong of 161,873,920 in 3 tensors, as section 43).
LW5 held (mean KLD -0.00000 for both, the same lines as section 43). LW6: F16 0.979 and idx8 1.007 held; llama.cpp's
kernels 1.067 missed, but the old binary's own processes spread 260.6-281.5 ms, so this is not located. LW7 half:
no out-of-memory stop; peak RSS 1.65 GB idx8 (within 10 %), 1.81 GB F16 (14 % under section 43; the old binary 1.71 GB in
the same run, 18 % under: the box was swapping, 1.9 GB of swap in use at the start). Estimate held: 1.2 h from the
predictions commit to the end.

## AM. First AMD GPU: one MI300X (2026-11-26, before the run)

Script `results/amd/run_amd.sh`, on the droplet of idx8-kernels' second MI300X session (gfx942, wave64, ROCm 10.2,
64 KiB of LDS per compute unit). Before the run: nothing of this repo has run on an AMD GPU. Reading the patch for
HIP on 2026-11-26 found two problems in the x3 kernels of `idx8-kernels.inc`, both fixed in `gqz_stream_v1.patch`
before this run: a `__shfl_xor_sync` with three arguments (ggml's HIP header defines it with four: a compile error),
and `__ballot_sync` stored in 32 bits (on a wave64 the second row of a 64-lane wave would read the first row's
ballot: wrong escape positions; read from the code, not run). The CUDA output of both lines is unchanged.

- AM1. Stock v1.0.0 builds for gfx942. The patched tree builds too. Low confidence (about 60%): the patch's CUDA code
  has not been compiled by hipcc before.
- AM2. `gpu_decode.py --backend cupy` restores all five section-10 files (B = 256) byte for byte, with and without
  `--check-cpu`.
- AM3. `llama-gqz-unpack` gives `model-bf16.gguf` byte for byte; the `.gqz` decoded at load and with
  `LLAMA_GQZ_LIVE=1` gives a mean KLD to the `.gguf` of 0 to 6 decimals and 100% same top token.
- AM4. idx8 coded in VRAM, per layer (`LLAMA_GQZ_LIVE=1`) and fused (`LLAMA_GQZ_LIVE=2 LLAMA_IDX8_FUSED=1`):
  `LLAMA_IDX8_CHECK` 0 wrong; mean KLD to the BF16 run on the GPU under 1e-4; tokens plain and fused coded equal.
- AM4m. The ballot mutant (the shift undone) gives wrong weights in the check, if the x3 path runs here (it is the
  default store since section 75). If its check reports 0 wrong, the x3 kernels did not run, or ran without
  escapes in an upper half-wave: the fix is then not tested by this run.
- AM5. llama-bench, Qwen3-0.6B and Llama-3.2-1B: patched within 3% of stock on the plain files at prompt 512 and
  generation 128 (no switch of the patch acts on AMD). idx8 fused generation takes 1.0-2.0x the BF16 time per token.
- AM6. Qwen3-8B BF16 converted and written as idx8; `LLAMA_IDX8_CHECK` 0 wrong; KLD under 1e-4; idx8 fused generation
  1.3-2.2x the BF16 time per token (BF16 reads at up to 5.3 TB/s here; in idx8-kernels' first MI300X session the
  fused kernel alone took 1.95x torch's matvec).
- Cost: this part under 1.5 h of droplet.

## AMA. autotune on the MI300X (2026-11-26, before the run)

`results/amd/run_at_amd.sh`, after AM, same droplet and builds. autotune adapted for AMD the same day (amd-smi for the
GPU, `HIP_VISIBLE_DEVICES` for the CPU reference, the NVIDIA-only switches skipped); not run on AMD before.
Files: Qwen2.5-1.5B-Instruct Q4_K_M (dense), DeepSeek-Coder-V2-Lite-Instruct Q4_K_M (MoE, 16B with about 2.4B active;
both fit on the GPU), Qwen3-0.6B BF16 with its idx8 file.

- AMA1. autotune ends on all three, with no wrong weights in the coded file's check.
- AMA2. On the two quantized files, our build at its defaults is within 3% of stock (`--ref-bin`) at prompt 512 and
  generation; most switches tie, and the tuned settings, if any are kept, gain under 5%.
- AMA3. On the idx8 file at least one `LLAMA_IDX8_*` switch moves generation by 5% or more (their defaults were set on
  NVIDIA, where a block of 256 threads fits several times per SM; here the LDS per CU is 64 KiB).

Check AM, 2026-11-26 (RESULTS.md section 98). AM1 missed as written: the patched tree did not build until the HIP fixes of
section 98 (attempt 1); stock built. AM2 held after the hiprtc `ulong` fix (attempt 1 failed on it). AM3 half: unpack byte
for byte held; the mean KLD was -0.000019, not 0 to 6 decimals, for every coded run and for the plain one alike, with 100 %
same top; why llama-perplexity gives -0.000019 here is not located. AM4 held (788 checks, 0 wrong, KLD -0.000019, tokens
equal). AM4m held: the mutant gave 11,521,626 wrong weights (attempt 3's first mutant copied the tree, whose build dir
compiled the original sources: 0 wrong, not a test; redone in place). AM5 half: patched within 3 % of stock on all three
plain files held (largest +2.2 %); idx8 fused 2.17x BF16's time missed the 1.0-2.0x. AM6 held: 1,012 checks, 0 wrong,
KLD -0.000011, fused 2.14x within 1.3-2.2x. Cost: AM attempts and AMA well under 1.5 h of droplet each.

Check AMA. AMA1 held (three reports, 0 wrong). AMA2 half: defaults kept on both quantized files held; our build at its
defaults against stock within 3 % held on the dense file (pp +0.9 %, tg +2.2 %) and missed on the MoE's prompt (+4.1 %;
spreads 17-35 % there). AMA3 held: `LLAMA_IDX8_T` 128 +5 %, 512 -17 %; `LLAMA_IDX8_VARIANT` 3 -27 %.

## AM7. Why coded fused generation is 2.14x BF16 on the MI300X (2026-11-26, before the run)

`results/amd/run_am7.sh`. Section 98: Qwen3-8B BF16 137.0 tokens/s, idx8 coded fused 64.0 (2.14x the time). The fused path
there is the x3 kernel (no shared memory), launched with defaults set on NVIDIA: `LLAMA_IDX8_T` 256, `LLAMA_IDX8_BLOCKS`
4 per SM (1,216 here), one tile per row group. Not run on AMD before: the switches and a rocprofv3 kernel trace.

- AM7a. In the kernel trace of coded fused generation, the x3 product kernels take at least 60% of the kernel time, and the
  x3 time per token is at least 1.5x the BF16 product's (the rest of the model is the same in both).
- AM7b. One switch value gains at least 5% generation rate over the defaults (session 3's autotune found +5% for T 128 on
  Qwen3-0.6B); none reaches BF16's rate.
- AM7c. The best setting is exact: `LLAMA_IDX8_CHECK` 0 wrong on Qwen3-0.6B and Qwen3-8B.
- Cost: this part under 30 min of droplet.

Check of AM7, 2026-11-26 (RESULTS.md section 99): AM7a right (x3 86.9 % of kernel time, 2.36x BF16's products); AM7b right
(`LLAMA_IDX8_BLOCKS=0` +7.0 %, none at BF16's rate); AM7c right (0 wrong on Qwen3-0.6B and Qwen3-8B); cost right (21 min).

## AM8. `LLAMA_IDX8_BLOCKS=0` as the default on HIP builds (2026-11-26, before the run)

`gqz_stream_v1.patch` now sets one tile per block by default when built with `GGML_USE_HIP` (CUDA builds unchanged, the
same expression under `#else`). `results/amd/run_am8.sh` rebuilds the patched tree on the MI300X after session QA and runs
Qwen3-8B coded fused generation (section 99's settings) with the new default, with `LLAMA_IDX8_BLOCKS=1216` (the old
default), and with `LLAMA_IDX8_BLOCKS=0`; two rounds.

- AM8a. New default within 1 % of `LLAMA_IDX8_BLOCKS=0`, and at least 5 % above `LLAMA_IDX8_BLOCKS=1216` (section 99:
  68.78 against 64.28).
- AM8b. `IDX8_SHAPE` with the new default prints grid = tiles for every unit.
- AM8c. `LLAMA_IDX8_CHECK` with the new default: 0 wrong on Qwen3-0.6B and Qwen3-8B.

Check of AM8, 2026-11-26 (RESULTS.md section 99, transcribed data): AM8a right in round 2 (68.75 against 68.73 and 64.29),
missed in round 1 (68.10 is 0.990 of 68.79, outside 1 %; 1.059 of 64.28); AM8b right (253 lines, 0 with grid != tiles);
AM8c right (0 wrong on both models).
*Correction 2026-11-26 (review):* with unrounded values, new default / `BLOCKS=0` is 0.99005 in round 1 and 1.0003 in
round 2, so AM8a held in both rounds (the line above used rounded values and inverted round 2). AM7's premise "x3
kernel (no shared memory)" was wrong: it uses about 1 KiB per block for partial sums, no lookup table.

# Ideas not yet tested

> **Status 2026-12-12:** both ideas below have since been tested (sections 5 and 7); the open question of the
> 2026-10-22 entry was answered in section 24 (share of zeros 0.297-0.422) and the in-product decode measured in section
> 28. Kept as written. `models/` is not in the repository: see `README.md` § Reproduce.

Each entry: date, the idea, why it might or might not work (hypothesis, not measured),
and the cheapest test that would decide it.

## 2026-09-30: weights as a few layers of Gaussian splats (lossy)

> Status 2026-09-30: step 1 done on Qwen3-0.6B (`RESULTS.md` section 5). As stored, the
> matrices look like noise to a spatial method (24.9% of energy at low frequency, white
> noise 25%); reordering FFN neurons raises it to at most 30.1%. Step 2 not warranted on
> this evidence; what structure exists is a modest concentration in rank (q_proj, k_proj).

The idea (the author's): represent a weight matrix the way Gaussian splatting represents
an image: a set of 2D elliptical Gaussians (position, shape, amplitude) whose sum fills
in the values between them. Stack two or three layers, each fitting what the previous
ones left (residual), so the sum reconstructs the matrix with low error. Lossy, aiming at
fewer bits than the lossless coding measured in `RESULTS.md`.

Why it might not work (hypothesis): splats work on images because neighbouring pixels are
correlated. In a weight matrix the order of rows and columns is arbitrary (hidden units
can be permuted without changing the network), so neighbouring weights are expected to be
close to uncorrelated, and a smooth blob has nothing to fit. The known structure of
weights is in rank and in outliers, not in position.

Why it might: that same freedom is a knob. The FFN's intermediate units (rows of
gate/up, columns of down) and the attention heads can be reordered, with the matching
permutation on the other side, and the model computes the same function. Sorting units so
that similar ones sit together could make a matrix smooth enough for blobs to help.

Test, in order, each step deciding whether the next is worth it (CPU, the 1B model):
1. Structure: correlation between neighbouring weights along rows and columns, as stored
   and after reordering units (e.g. sorted by a 1D embedding of their weight vectors);
   and the singular value spectrum (how much a rank-k approximation captures). Minutes.
2. Fit: one matrix (e.g. blk.0.attn_k, 512 x 2048), N Gaussians per layer fitted by
   gradient descent, 1-3 residual layers. Error (relative Frobenius) against bits spent
   (each Gaussian about 6 parameters), compared at equal bits with: a truncated SVD, and
   the k-quants' own error (Q4_K at 4.5 bits, Q6_K at 6.56) against the F16 weights.
3. Only if step 2 beats a baseline: error on the layer's outputs with real activations,
   then perplexity of the whole model.

Reference to read first (primary text, NORMS 2.5): published work on image compression
with 2D Gaussian splats (for example GaussianImage, 2024), for the fitting method and the
bits-per-Gaussian accounting.

## 2026-10-22: ternary weights split into a zero mask and a sign stream, each coded like idx8

The idea (the author's): a ternary tensor is two things, the positions of the zeros and the
sign of each non-zero. Store them as two streams, a 1-bit mask per weight and 1 bit per
non-zero, and then apply the idx8 trick (fixed-width codes in blocks, one block index) to
each stream, so that the decoder runs in one pass; and more generally, rethink how ternary
formats are packed so that the idx8 decoder structure applies.

What the measured data already says (bitnet_b1_58-large TQ2_0, `RESULTS.md` section 6,
`results/ternary/kq_measure_bitnet_TQ2_0.json`, field `trit_counts`; the figures below are
estimated from those counts, not a coded file):

- Splitting does not create information to remove: by the chain rule the entropy of a trit
  is H(mask) + P(non-zero) x H(sign), so the two streams coded ideally reach exactly the
  trit entropy, 1.5778 bits per weight, the same ceiling as the 5-trit Huffman code.
- The sign stream is incompressible: -1 and +1 occur 0.3165 / 0.3171, entropy 1.00000
  bits per sign, and neighbouring trits are nearly independent (section 6), so idx8 on the
  sign stream gains nothing.
- The mask stream is the only compressible part and it is barely so: zeros are 0.3664, so
  the mask's entropy is 0.948 bits; the gain over storing it raw is 0.05 bits per weight.
- The useful property is different: the raw mask plus the packed signs is a **fixed-width,
  one-pass code at 2 - p0 bits per weight** with no Huffman table. For this model: 1.6336
  bits per weight, 1.6961 with a 16-bit sign offset per 256 weights (1.6492 per 1024).
  That is 0.82 of TQ2_0 (2.0625), equal to TQ1_0 (1.6875, 1.005 of it at 256-weight
  blocks, 0.977 at 1024) and 1.06 of our 5-trit Huffman code (1.5990). Per tensor the
  scheme is within 0.085 bits of the entropy at p0 = 0.33 and within 0.001 at p0 = 0.48-0.52
  (attn_q, attn_k of some layers): at p0 = 0.5 the mask is incompressible and the split is
  the entropy code itself.
- The one-pass decode is cheap: for weight i in a 32-weight word, bit = (mask >> i) & 1 and
  its sign sits at position popcount(mask & ((1 << i) - 1)) of the sign word; a per-block
  sign offset plays the role of idx8's block index. On x86, `pdep` expands a sign word to
  the mask positions in one instruction. The matvec also skips the zeros, which the 2-bit
  codes cannot.

Where the idea would gain (hypothesis): ternary models with many more zeros than this one.
The scheme costs 2 - p0 bits raw, against an entropy of Hb(p0) + 1 - p0; the gap 1 - Hb(p0)
is 0.08 at p0 = 1/3, 0 at 0.5, 0.12 at 0.7 and 0.53 at 0.9. From p0 of about 0.6 upwards the
mask has enough skew for an idx8-style code on mask bytes (256-symbol field, blocks) to
take a visible fraction, and that is the only place the author's "recompress the zero file"
step pays. The open question is therefore empirical: what p0 do the trained ternary models
have (BitNet b1.58-2B-4T, Falcon-E, the 1bitLLM reproductions)? For this 0.7 B one it is
0.33-0.51 per tensor, 0.366 overall.

Cheapest test (CPU, minutes, the model is in `models/`): code the 168 TQ2_0 tensors as mask
bytes + packed signs + one offset per block of 256 and 1024 weights, idx8 field code and
fixed-width code on the mask bytes, roundtrip three tensors; report bits per weight next to
the 5-trit Huffman figures of section 6. Then the same on a BitNet b1.58-2B-4T GGUF if a
type the `gguf` package decodes exists (the official one is i2_s, BitNet.cpp's own).

Predictions, to check against that test (written before it; estimates above):
- P1: raw mask + signs + offsets per 256 = 1.696 +- 0.002 bits per weight over the TQ2_0
  tensors (the offsets are the only term not derived from the counts).
- P2: idx8 field code on mask bytes, 64-byte blocks, lands between 0.95 and 0.99 bits per
  mask bit (the entropy is 0.948; the per-block field and the Huffman tail eat the rest),
  so the full scheme is 1.60-1.63 bits per weight: no better than the 5-trit code at 64 groups.
- P3: the sign stream coded with the same field code is at or above 1.000 bits per sign.
- P4: the attn_q / attn_k tensors with p0 near 0.5 code within 0.01 bits of their entropy
  with the raw mask (no coding needed there).

> Check 2026-10-22, after the test (`RESULTS.md` section 7, `results/ternary/split.json`): P1,
> P2, P3 and P4 held. Mask + signs + offsets per 256 = 1.6922 bits per weight (1.6961 with the
> 16-bit offsets as P1 wrote them); both streams Huffman-coded with the idx8 index: 1.6134 at
> 64-byte blocks, 1.6009 at 256, against 1.5990 for the 5-trit code of section 6. The split is a
> one-pass, table-free code at 2 - p0 bits, not a way under the trit entropy; the open question
> stays the share of zeros of the larger ternary models.

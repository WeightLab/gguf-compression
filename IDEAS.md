# Ideas not yet tested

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

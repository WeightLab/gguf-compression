# Predictions: lossless compression of Q8_0 (Llama-3.2-1B-Instruct, bartowski Q8_0)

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

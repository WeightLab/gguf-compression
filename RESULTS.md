# Results

## 1. Q8_0: lossless entropy coding with an idx8-style index (2026-09-30)

File: bartowski/Llama-3.2-1B-Instruct-GGUF, `Llama-3.2-1B-Instruct-Q8_0.gguf` (revision and
SHA-256 in `results/model_sha256.txt`), 1,321,083,008 bytes. Layout (measured,
`results/gguf_layout.txt`): 113 Q8_0 tensors, 1,235,746,816 weights, 1,312,980,992 bytes;
the rest (header, 34 F32 norm tensors) 8,102,016 bytes.

Script: `q8_measure.py` (CPU, numpy; 77 s on the dev box). Data:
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
| code tables for q | 0.0002 |
| **total** | **8.064** (94.87% of stored) |

- Per tensor: q entropy 7.526-7.684 bits (lowest `blk.15.attn_v`), Huffman 0.024 bits
  above entropy (at most 0.028); longest code 11 bits.
- Every one of the 38,617,088 blocks holds a q of +127 or -127.
- Index: 0 escapes; 64-symbol block lengths span at most 165 bits within a tensor (range
  446-621 bits), so the 8-bit field fits everywhere.
- A simpler scale code (Huffman on the high byte, low byte raw) costs 10.26-11.68 bits
  per scale (0.333 bits per weight); the whole-value code is used above.
- Losslessness, checked on `blk.0.attn_k` and `blk.15.ffn_down` (17.8 M weights): the q
  stream was encoded and every 64-symbol block decoded from its index entry alone, equal
  to the file's q. The check caught a real encoder bug on the first run (codes computed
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
with an idx8 index captures most of it, 0.65 points of the file more than zstd. zstd
gets 95.55% with no random access; the reason for the idx8 form would be decoding on the
GPU block by block, which is not measured here.

Scope: one model, one quantization type (Q8_0), one quantizer build (bartowski's); CPU
size model and roundtrip, no GPU decoder, no speed.

Tests: `test_q8_measure.py` (5 tests; `python test_q8_measure.py`). Each test was shown to
fail on a mutant: `results/mutants.txt`.

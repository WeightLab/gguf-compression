# gguf-compression

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

Can the quantized weights of a llama.cpp GGUF file be compressed further, losslessly?
First question: a Q8_0 file (8-bit integers in blocks of 32 with one FP16 scale per
block), and whether an entropy code with an idx8-style block index (as in
`../idx8-decode`) makes it smaller, and by how much.

Status (2026-09-30): first measurement, one Q8_0 file (Llama-3.2-1B-Instruct, bartowski):
the quantized data goes from 8.5 to 8.064 bits per weight (measured code sizes, lossless
roundtrip checked on two tensors), 94.90% of the file; zstd -3 gives 95.55%. No GPU
decoder yet. Details and scope: `RESULTS.md`.

To reproduce: download the file (revision and SHA-256 in `results/model_sha256.txt`)
into `models/`, then `python gguf_read.py models/FILE.gguf` (layout) and
`python q8_measure.py models/FILE.gguf --out results/q8_measure.json --verify
blk.0.attn_k.weight blk.15.ffn_down.weight`. Needs numpy. Norms: `NORMS.md`; reporting problems:
`REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.

# gguf-compression

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

Can the quantized weights of a llama.cpp GGUF file be compressed further, losslessly?
First question: a Q8_0 file (8-bit integers in blocks of 32 with one FP16 scale per
block), and whether an entropy code with an idx8-style block index (as in
`../idx8-decode`) makes it smaller, and by how much.

Status (2026-09-30): first measurements. Norms: `NORMS.md`; reporting problems:
`REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.

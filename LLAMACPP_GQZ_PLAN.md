# Plan: the GQZ2 container read by llama.cpp (CPU proof of concept)

> **Status 2026-12-12:** done, `RESULTS.md` section 21; the patch was superseded by `gqz_stream.patch` (section 25).
> The llama.cpp clone named below was a local working copy.

Written 2026-11-03 (item F of the author's list of 2026-11-03). In a git worktree of the private llama.cpp clone of
mixed-precision-quantization (b11727, commit 8f97d82), on the dev box (i5-3470T, 4 cores, 8 GB); nothing goes to
the upstream repository or any fork. The change is kept here as a patch (`llamacpp_gqz/gqz.patch`).

- **Decoder** (`src/llama-gqz.{h,cpp}`): `gguf_pack.py unpack` in C++: the zstd header (the system libzstd), the
  raw chunks, and per quantized tensor its fields (modes 0-2; canonical Huffman under 5-bit code lengths; the idx8 or
  fixed index, wide or not, with the short last block) packed back into ggml blocks as `kquants.py` does (Q8_0,
  Q4_K, Q5_K, Q6_K, IQ4_XS, TQ2_0). Blocks are decoded in parallel from their index starts.
- **Loader**: a model path whose first bytes are `GQZ2` is decoded into an anonymous memory file (`memfd_create`),
  and the loader opens `/proc/self/fd/<n>` instead: the rest of llama.cpp sees the original GGUF bytes, mmap
  included. Linux only.
- **Tool** `llama-gqz-unpack IN.gqz OUT.gguf [threads]`, for the checks.

Checks: the 10 containers of section 10 on the dev box (Llama-3.2-1B-Instruct Q8_0, Q6_K, Q4_K_M, IQ4_XS and
bitnet TQ2_0, B = 64 and 256) restored by the tool and compared by sha256 with `results/model_sha256.txt`;
`llama-perplexity --kl-divergence-base` from the .gqz and from the .gguf (Q4_K_M and Q8_0, B = 256, same binary
and threads), logit files compared with `cmp`. Decoder mutants (each must change a restored sha256): the canonical
code order, the block start inside a superblock, the Q4_K scale/min packing, the TQ2_0 trit order.

Not in scope: GPU decode inside llama.cpp, other operating systems, a streaming decode that avoids holding the whole
GGUF in memory.

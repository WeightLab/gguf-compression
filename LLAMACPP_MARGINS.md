# Margins found inside llama.cpp

Asked by the author, 2026-11-05: places where llama.cpp at b11727 leaves performance or exactness unused, kept so they can be worked on later, solved or not. Each entry says what is measured and where.
Status: open, unless it says otherwise.

- **Q4_K and Q5_K on CUDA, the DP4A min term.** On one GTX 1050 Ti the kernels' min term uses the unquantized activation sum and adds most of the activation error at those types (about 0.007-0.008 KLD; about 0.0016-0.0017 when patched to the quantized sum). Measured: `mixed-precision-quantization/RESULTS.md` § Act floor on GPU.
- **The default embedding type.** llama.cpp's default files keep a tied embedding at Q6_K: 35-40% of the bits of a file near 4 bits per weight. Allocating it with the linears gives most of the gain at that size. Measured, one model: same file, § Session N run 2.
- **Elapsed time of a `.gguf` is bimodal.** About 2.3 s or 5.3 s on the same Qwen3 and Llama files, same command. Cause not located. Measured: `results/llamacpp_gqz_decode/table.txt`, column of rounds.
- **Uploads at load.** Q8_0 spends 393 ms of its 793 ms decoding at load in uploads and 343 ms in kernels. Measured: same table. Not a llama.cpp cost as such, but what a pinned staging path would have to beat.

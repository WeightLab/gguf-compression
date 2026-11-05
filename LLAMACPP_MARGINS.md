# Margins found inside llama.cpp

Asked by the author, 2026-11-05: places where llama.cpp at b11727 leaves performance or exactness unused, kept so they can be worked on later, solved or not. Each entry says what is measured and where.
Status: open, unless it says otherwise.

- **Q4_K and Q5_K on CUDA, the DP4A min term.** On one GTX 1050 Ti the kernels' min term uses the unquantized activation sum and adds most of the activation error at those types (about 0.007-0.008 KLD; about 0.0016-0.0017 when patched to the quantized sum). Measured: `mixed-precision-quantization/RESULTS.md` § Act floor on GPU.
- **The default embedding type.** llama.cpp's default files keep a tied embedding at Q6_K: 35-40% of the bits of a file near 4 bits per weight. Allocating it with the linears gives most of the gain at that size. Measured, one model: same file, § Session N run 2.
- **Elapsed time of a `.gguf` is bimodal.** About 2.3 s or 5.3 s on the same Qwen3 and Llama files, same command. Cause not located. Measured: `results/llamacpp_gqz_decode/table.txt`, column of rounds.
- **Uploads at load.** Q8_0 spends 393 ms of its 793 ms decoding at load in uploads and 343 ms in kernels. Measured: same table. Not a llama.cpp cost as such, but what a pinned staging path would have to beat.
- **Spread of a `.gguf`'s time.** Same command, batch 1: 2.50-3.97 s at `-ngl` 99 and 5.25-8.68 s at `-ngl` 0, while idx8's rounds are mostly tighter at 99 (7.26-7.31 s). Same family as the bimodal elapsed above. Measured: `results/llamacpp_live/run5/table.txt`. Cause not located.
- ~~A layer decoded per pass and no slower at batch 512.~~ Noise, 2026-11-05: 1.07-1.10x over 15 processes in turn (`RESULTS.md` section 32). The hypothesis about memory placement is withdrawn.
- ~~CUDA fused kernels at 256 threads.~~ Done 2026-11-05: variant 3 at 24 blocks took it from 1.62x to 1.26x (`RESULTS.md` section 32).
- **Memory not accounted.** 158-170 MiB saved against 239 expected; about 69 MiB of device memory appear when the path is on, not located. Our code, not llama.cpp's, until shown otherwise. Measured: `results/llamacpp_live/run3/run_idx8.log`.
- **llama.cpp's own `prompt eval` and `eval` figures in `llama-perplexity`**: at batch 512 it prints 0.24 ms for 512 tokens. Do not quote them. Measured: `results/llamacpp_gqz_decode/model-bf16_gpu_r1.log`.

## Open, by size, from `RESULTS.md` section 32 (2026-11-05, GTX 1050 Ti, Qwen3-0.6B)

- **mul_mat_vec itself: 0.89x.** `mmv_bf16` at T 96, 48 blocks is 18.98 ms per token against llama.cpp's 21.28, on tokens equal 128 of 128. Would apply to every BF16 file; F16 needs the same test. Measured here only. Its best setting differs from fused's.
- **Blocks per launch not understood.** Up to 2x on the same kernel. Knowing why would set it for other GPUs instead of tuning, and may be a larger gain than any below.
- **Decoding inside the product: 27 against 19 ms.** Fewer lookups per symbol (table entries of 4 symbols), a smaller table in shared memory so that more blocks fit.
- **Launching: 1.5-3.7 ms per token, estimate.** About 370 kernels. Fusing more nodes, or a per-layer kernel. CUDA graphs would cover it on Volta and newer; not on Pascal.
- **Input copies: 0.68 ms per token.** Which tensors, and why so long for small ones, not looked at.
- **Long prompts: 0.91x at `-ub` 1,024** on 2,048 tokens, at a memory cost.
- **First pass with all logits: 258 ms more**, cause not located; only `llama-perplexity`-like uses.
- **84 MiB of device memory not located** with weights coded.


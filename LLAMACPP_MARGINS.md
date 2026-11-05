# Margins found inside llama.cpp

Asked by the author, 2026-11-05: places where llama.cpp at b11727 leaves performance or exactness unused, kept so they can be worked on later, solved or not. Each entry says what is measured and where.
Status: open, unless it says otherwise.

- **Q4_K and Q5_K on CUDA, the DP4A min term.** On one GTX 1050 Ti the kernels' min term uses the unquantized activation sum and adds most of the activation error at those types (about 0.007-0.008 KLD; about 0.0016-0.0017 when patched to the quantized sum). Measured: `mixed-precision-quantization/RESULTS.md` § Act floor on GPU.
- **The default embedding type.** llama.cpp's default files keep a tied embedding at Q6_K: 35-40% of the bits of a file near 4 bits per weight. Allocating it with the linears gives most of the gain at that size. Measured, one model: same file, § Session N run 2.
- **Elapsed time of a `.gguf` is bimodal.** About 2.3 s or 5.3 s on the same Qwen3 and Llama files, same command. Cause not located. Measured: `results/llamacpp_gqz_decode/table.txt`, column of rounds.
- **Uploads at load.** Q8_0 spends 393 ms of its 793 ms decoding at load in uploads and 343 ms in kernels. Measured: same table. Not a llama.cpp cost as such, but what a pinned staging path would have to beat.
- **Spread of a `.gguf`'s time.** Same command, batch 1: 2.50-3.97 s at `-ngl` 99 and 5.25-8.68 s at `-ngl` 0, while idx8's rounds are mostly tighter at 99 (7.26-7.31 s). Same family as the bimodal elapsed above. Measured: `results/llamacpp_live/run5/table.txt`. Cause not located.
- **A layer decoded per pass and no slower at batch 512.** idx8 per layer is 0.96-0.99x the `.gguf` at batch 512, with about 56 ms of decoding per pass on top of 0.67 s. Something in the resident path costs more than that. Hypothesis, not tested: the weights all sit at one address and in recently written memory, so reading them is cheaper than from 840 MiB of scattered VRAM. If true, placing resident weights differently would speed up every `.gguf`. Measured: `results/llamacpp_live/run3/`.
- **CUDA fused kernels at 256 threads.** The fused kernel is 1.62x all-decoded at batch 1 on the GTX 1050 Ti; variant 5's prefetch and persistent loop have not been tried here. Measured: same logs.
- **Memory not accounted.** 158-170 MiB saved against 239 expected; about 69 MiB of device memory appear when the path is on, not located. Our code, not llama.cpp's, until shown otherwise. Measured: `results/llamacpp_live/run3/run_idx8.log`.
- **llama.cpp's own `prompt eval` and `eval` figures in `llama-perplexity`**: at batch 512 it prints 0.24 ms for 512 tokens. Do not quote them. Measured: `results/llamacpp_gqz_decode/model-bf16_gpu_r1.log`.


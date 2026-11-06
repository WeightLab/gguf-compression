# Margins found inside llama.cpp

Asked by the author, 2026-11-05: places where llama.cpp at b11727 leaves performance or exactness unused, kept so they can be worked on later, solved or not. Each entry says what is measured and where.
Status: open, unless it says otherwise.

- **Q4_K and Q5_K on CUDA, the DP4A min term.** On one GTX 1050 Ti the kernels' min term uses the unquantized activation sum and adds most of the activation error at those types (about 0.007-0.008 KLD; about 0.0016-0.0017 when patched to the quantized sum). Measured: `mixed-precision-quantization/RESULTS.md` § Act floor on GPU. Updated 2026-11-06: only `mmq` has it, `mmvq` does not. Our default uses the quantized sum on Q4_K at J 8 below Volta, where the path changed. At all widths it gives 0.00305 and 0.00137 less KLD against the CPU at `-b 512` on 2 Q4_K_M files, at 1.00-1.17x time; left off (`RESULTS.md` section 37).
- **The default embedding type.** llama.cpp's default files keep a tied embedding at Q6_K: 35-40% of the bits of a file near 4 bits per weight. Allocating it with the linears gives most of the gain at that size. Measured, one model: same file, § Session N run 2.
- **Elapsed time of a `.gguf` is bimodal.** About 2.3 s or 5.3 s on the same Qwen3 and Llama files, same command. Cause not located. Measured: `results/llamacpp_gqz_decode/table.txt`, column of rounds.
- **Uploads at load.** Q8_0 spends 393 ms of its 793 ms decoding at load in uploads and 343 ms in kernels. Measured: same table. Not a llama.cpp cost as such, but what a pinned staging path would have to beat.
- **Spread of a `.gguf`'s time.** Same command, batch 1: 2.50-3.97 s at `-ngl` 99 and 5.25-8.68 s at `-ngl` 0, while idx8's rounds are mostly tighter at 99 (7.26-7.31 s). Same family as the bimodal elapsed above. Measured: `results/llamacpp_live/run5/table.txt`. Cause not located.
- ~~A layer decoded per pass and no slower at batch 512.~~ Noise, 2026-11-05: 1.07-1.10x over 15 processes in turn (`RESULTS.md` section 32). The hypothesis about memory placement is withdrawn.
- ~~CUDA fused kernels at 256 threads.~~ Done 2026-11-05: variant 3 at 24 blocks took it from 1.62x to 1.26x (`RESULTS.md` section 32).
- **Memory not accounted.** 158-170 MiB saved against 239 expected; about 69 MiB of device memory appear when the path is on, not located. Our code, not llama.cpp's, until shown otherwise. Measured: `results/llamacpp_live/run3/run_idx8.log`.
- **llama.cpp's own `prompt eval` and `eval` figures in `llama-perplexity`**: at batch 512 it prints 0.24 ms for 512 tokens. Do not quote them. Measured: `results/llamacpp_gqz_decode/model-bf16_gpu_r1.log`.

## Open, by size, from `RESULTS.md` section 32 (2026-11-05, GTX 1050 Ti, Qwen3-0.6B)

- ~~mul_mat_vec itself: 0.89x.~~ Done 2026-11-05: `mmv_bf16` by default, 0.87-0.91x (`RESULTS.md` section 33); `mmv_f16` 0.881x (section 35). One block per row in llama.cpp is what it replaces.
- ~~Blocks per launch not understood.~~ Understood 2026-11-05: threads in flight, min(1,536 / T, 96 KiB / shared) blocks per SM on Pascal, section 33. Open within it: why generation jumps from 18.73 to 22.21 ms between 4,608 and 6,144 threads with the smallest T, which the benches do not show.
- **Decoding inside the product: 26.18 against 18.85 ms, 1.39x** (section 34, groups of 16). Entries of 5 symbols with no store to shared memory were tried and are slower. Table loads about 1-1.7 ms per token, estimate; a 10-bit table not tried.
- **F16 with low mantissa bits in use: 3.17x, decoding 5.24x that of F16 with them zero** (section 35). A proxy file, and our kernel, not llama.cpp's. The model of lookups explains under half; not located. A larger table or a separate path for these low bits not tried.
- **F16 per layer: 1.31x BF16 per layer** (section 35). Not located.
- **Launching: 1.5-3.7 ms per token, estimate.** About 370 kernels. Fusing more nodes, or a per-layer kernel. CUDA graphs would cover it on Volta and newer; not on Pascal.
- ~~llama.cpp's warps per block for quantized products on Pascal.~~ Done 2026-11-05 at one column: 1 warp, 0.69-0.89x (`RESULTS.md` section 36). Why it gains is not located.
- ~~Quantized at 2-8 columns and in `mmq.cu`, for prompts and batches: not swept.~~ Done 2026-11-06 on Q8_0, Q6_K, Q4_K, IQ4_XS: 0.465-0.981x at 2-8 columns, 0.79-0.96x at 16-32, 0.83-0.84x on Q8_0 prompts (`RESULTS.md` section 37).
- **`mmq` by tile and type, unexplained** (section 37): why threads 128 gain up to J 32 and not above, why I 128 gains on Q8_0 and costs 1.34-1.82x on k-quants on prompts, why threads 512 with I 128 are 8.9-9.4x there. The capacity rule of section 33 does not predict `mmq`.
- **`mmq` against `mmvq` on activations, without a min term:** 2.6-4.3e-4 on Q8_0, 8e-5 on Q6_K and IQ4_XS, on the same weights. Scale storage is a hypothesis. KLD moves by at most 0.00016 (section 37).
- **`-ngl 0` still offloads operations of at least 32 rows to the GPU** (`offload_op`). A CPU reference needs `CUDA_VISIBLE_DEVICES=` or a build without CUDA. With the GPU visible, a `-b 8` CPU base moved KLD on Q4_K_M files by up to 0.00036, not located (section 37).
- **Q5_K, Q2_K, Q3_K, fallback tiles and rows not multiple of 128:** not measured in `mmq`.
- **Quantized types not in those files** (Q2_K, Q3_K, Q4_0, Q5_0 and others): keep the table, not measured here.
- **Other Pascal GPUs and other architectures:** the tables for Volta and newer were not checked in this work; the one measurement is a GTX 1050 Ti.
- **GPU against CPU, KLD 0.012 on Qwen2.5-1.5B Q6_K and Q4_K_M, 0.00065 on Llama-3.2-1B Q8_0** (section 36). Not looked at. Related entry at the top on Q4_K and Q5_K.
- **Rounding at one product grows to 1-3% by the last layer on quantized files** (section 36). Mechanism a hypothesis. Equal tokens do not test a speed change on these files.
- **Input copies: 0.68 ms per token.** Which tensors, and why so long for small ones, not looked at.
- **Long prompts: 0.91x at `-ub` 1,024** on 2,048 tokens, at a memory cost.
- **First pass with all logits: 258 ms more**, cause not located; only `llama-perplexity`-like uses.
- **84 MiB of device memory not located** with weights coded.


# Margins found inside llama.cpp

Asked by the author, 2026-11-05: places where llama.cpp at b11727 leaves performance or exactness unused, kept so they can be worked on later, solved or not. Each entry says what is measured and where.
Status: open, unless it says otherwise.

- **Q4_K and Q5_K on CUDA, the DP4A min term.** On one GTX 1050 Ti the kernels' min term uses the unquantized activation sum and adds most of the activation error at those types (about 0.007-0.008 KLD; about 0.0016-0.0017 when patched to the quantized sum). Measured: `mixed-precision-quantization/RESULTS.md` § Act floor on GPU. Updated 2026-11-06: only `mmq` has it, `mmvq` does not. Our default uses the quantized sum on Q4_K at J 8 below Volta, where the path changed. At all widths it gives 0.00305 and 0.00137 less KLD against the CPU at `-b 512` on 2 Q4_K_M files, at 1.00-1.17x time; left off (`RESULTS.md` section 37).
- **The default embedding type.** llama.cpp's default files keep a tied embedding at Q6_K: 35-40% of the bits of a file near 4 bits per weight. Allocating it with the linears gives most of the gain at that size. Measured, one model: same file, § Session N run 2.
- **Elapsed time of a `.gguf` is bimodal.** About 2.3 s or 5.3 s on the same Qwen3 and Llama files, same command. Section 38: 3 of 40 at 3.6-3.7 s, the extra in device start or after the last log line, same clock; so not decoding. Which driver or WSL step is not located. Measured: `results/llamacpp_gqz_decode/table.txt`, column of rounds.
- **Uploads at load.** Q8_0 spends 393 ms of its 793 ms decoding at load in uploads and 343 ms in kernels. Measured: same table. Not a llama.cpp cost as such, but what a pinned staging path would have to beat.
- **Spread of a `.gguf`'s time.** Same command, batch 1: 2.50-3.97 s at `-ngl` 99 and 5.25-8.68 s at `-ngl` 0, while idx8's rounds are mostly tighter at 99 (7.26-7.31 s). Same family as the bimodal elapsed above. Measured: `results/llamacpp_live/run5/table.txt`. Cause not located.
- ~~A layer decoded per pass and no slower at batch 512.~~ Noise, 2026-11-05: 1.07-1.10x over 15 processes in turn (`RESULTS.md` section 32). The hypothesis about memory placement is withdrawn.
- ~~CUDA fused kernels at 256 threads.~~ Done 2026-11-05: variant 3 at 24 blocks took it from 1.62x to 1.26x (`RESULTS.md` section 32).
- **Memory not accounted.** 158-170 MiB saved against 239 expected; about 69 MiB of device memory appear when the path is on, not located. Our code, not llama.cpp's, until shown otherwise. Measured: `results/llamacpp_live/run3/run_idx8.log`.
- **llama.cpp's own `prompt eval` and `eval` figures in `llama-perplexity`**: at batch 512 it prints 0.24 ms for 512 tokens. Do not quote them. Measured: `results/llamacpp_gqz_decode/model-bf16_gpu_r1.log`.

## Open, by size, from `RESULTS.md` section 32 (2026-11-05, GTX 1050 Ti, Qwen3-0.6B)

- ~~mul_mat_vec itself: 0.89x.~~ Done 2026-11-05: `mmv_bf16` by default, 0.87-0.91x (`RESULTS.md` section 33); `mmv_f16` 0.881x (section 35). One block per row in llama.cpp is what it replaces.
- ~~Blocks per launch not understood.~~ Understood 2026-11-05: threads in flight, min(1,536 / T, 96 KiB / shared) blocks per SM on Pascal, section 33. Corrected 2026-11-06: the limit is registers, min(32, floor(65,536 / (T x registers)), 96 KiB / shared), section 38. Open within it: why generation jumps from 18.73 to 22.21 ms between 4,608 and 6,144 threads with the smallest T; 6,144 is the cap of 32 blocks per SM for T of 32.
- **Decoding inside the product: 21.27 against 18.59 ms, 1.145x** on `model-bf16` (section 45), was 1.39x (section 34). Entries of 5 symbols with no store to shared memory were tried and are slower. 32 registers with no stack would allow 8 blocks per SM; not tried.
- **F16 with low mantissa bits in use: 1.820x** (section 45), was 3.17x, most of it blocks that did not fit. A proxy file, and our kernel, not llama.cpp's. What is left is not separated from longer symbols. A separate path for these low bits not tried.
- **F16 per layer: 1.31x BF16 per layer** (section 35). Not located.
- **Launching: 1.5-3.7 ms per token, estimate.** About 370 kernels. Fusing more nodes, or a per-layer kernel. CUDA graphs would cover it on Volta and newer; not on Pascal.
- ~~llama.cpp's warps per block for quantized products on Pascal.~~ Done 2026-11-05 at one column: 1 warp, 0.69-0.89x (`RESULTS.md` section 36). Why it gains is not located; a cost per warp fits 1 to 4 warps, section 38.
- ~~Quantized at 2-8 columns and in `mmq.cu`, for prompts and batches: not swept.~~ Done 2026-11-06 on Q8_0, Q6_K, Q4_K, IQ4_XS: 0.465-0.981x at 2-8 columns, 0.79-0.96x at 16-32, 0.83-0.84x on Q8_0 prompts (`RESULTS.md` section 37).
- **`mmq` by tile and type** (section 38, 2026-11-06): threads 512 with I 128 is stack, located. I 128 on k-quants is code past 22-27 KiB, supported. Threads 128 up to J 32 is fewer total warp instructions, supported after the fact. Open: threads 128 above J 32, where register limit and code could not be separated.
- **`mmq` against `mmvq` on activations, without a min term:** 2.6-4.3e-4 on Q8_0, 8e-5 on Q6_K and IQ4_XS, on the same weights; KLD moves by at most 0.00016 (section 37). The scale kept as a half is the 8.5e-5; on Q8_0 values rounded differently are the rest, why not located (section 38).
- **`-ngl 0` still offloads operations of at least 32 rows to the GPU** (`offload_op`). A CPU reference needs `CUDA_VISIBLE_DEVICES=` or a build without CUDA. With the GPU visible, a `-b 8` CPU base moved KLD on Q4_K_M files by up to 0.00036, not located (section 37).
- **Q2_K, Q3_K, fallback tiles and rows not multiple of 128:** not measured in `mmq`. Q5_K done 2026-11-06 (section 42).
- **Quantized types not in those files** (Q2_K, Q3_K, Q4_0, Q5_0 and others): keep the table, not measured here.
- **Other Pascal GPUs and other architectures:** the tables for Volta and newer were not checked in this work; the one measurement is a GTX 1050 Ti.
- **GPU against CPU, KLD 0.012 on Qwen2.5-1.5B Q6_K and Q4_K_M, 0.00065 on Llama-3.2-1B Q8_0** (section 36). Section 38: on Llama-3.2-1B Q8_0 it is the size of rounding alone; on those k-quants it starts inside the first layer. The activation scale per 256 values was tested and is not the cause. Not located.
- **Rounding at one product grows to 1-3% by the last layer on quantized files** (section 36). Section 38: activations' 8-bit rounding is a first step of 100-1,000x, but a BF16 file also grows, to 2e-3. Equal tokens do not test a speed change on these files.
- ~~Input copies: 0.68 ms per token.~~ Done 2026-11-06: 7 inputs with two waits each; queued by default on CUDA, 0.987-0.993x (section 41).
- **Long prompts: 0.91x at `-ub` 1,024** on 2,048 tokens, at a memory cost.
- **First pass with all logits: 258 ms more**, cause not located; only `llama-perplexity`-like uses.
- **84 MiB of device memory not located** with weights coded.
- ~~Fused idx8 kernel code, a lead (section 38).~~ Not the cause, 2026-11-06: its loop over groups is 1,656 bytes, under the step (section 39). Code never run costs 1.03-1.09x on `mmv_bf16`; moving the fused kernel's rare paths out of its loops is not tried.
- **Same binary, same clock, two levels:** 18.6-18.7 or 19.6-20.4 ms per token on `mmv_bf16`, seen per process (section 39) and per round (section 41). Not located.
- **Code size of k-quant `mmq` above J 32:** 25-39 KiB at threads 128 or I 128. Less unrolling, or a kernel per row, not tried.

## Open on Intel, from `RESULTS.md` section 43 (2026-11-07, HD Graphics 500)

- **A prompt on the coded path: 8.32x.** One launch per column. A kernel over several columns, or a decode once per batch, not tried.
- **Q5_K_M: 387 ms against 179 for F16 on the same model.** The product of quantized files on this GPU is not looked at.
- **Memory bandwidth as the limit of the plain product:** a hypothesis, not measured.
- **Lookups in the coded kernel:** tables in local memory need a work-group of many rows, not tried; a table of other sizes not tried here.

## Leads from Strata, read 2026-11-07 (not tried here)

Niko1221/Strata at 146df3c, MIT, `bench/results/2026-10-12-p40-sm61-kernels/README.md` and `docs/OLDER_GPUS.md`. Their numbers, on a Tesla P40 or a GP100 die, not reproduced here; nothing here was run from that code.

- ~~Reduction without shared memory or a barrier per row.~~ Done 2026-11-07 on the fused kernels, 0.92-0.96x; slower on `mmv_bf16`, `mmv_f16` (section 45).
- **Activations copied once per block into shared memory** (same file), read with 16-byte shared loads. Their rate on that kernel: 220-270 against about 137-160 GB/s. Costs shared memory, which limits blocks at once (section 40).
- ~~Dequantization, one thread per 8 values.~~ Not worth porting for prompts here: dequantizing is 10-19% of the cuBLAS path at 512 tokens, which stays 1.39-1.84x `mmq` without it (section 46).
- ~~cuBLAS with FP16 operands picks by chunk size.~~ Not seen here over 14 sizes with cuBLAS 12.6 (section 45). Open from that table: 896 tokens slower per token than 1,024 on F16, F32 and BF16.
- **An interleaved small-batch product with a table by shape** (`native_mmvq_il_kernel`): Q6_K 4 columns 189.3 to 127.4 us, IQ4_XS 2 columns 111.8 to 65.0, and one Q6_K column slower, so kept out.
- ~~Tables in global memory.~~ 1.2x slower here (section 45).
- ~~Keeping the GPU busy with a low-priority spinning kernel~~ (Miner Llama's `keepalive.cu`, `ATTRIBUTION.md`). The clock stays at 1,683 MHz, but generation is about 475x slower on this GTX 1050 Ti under WSL2 (section 47). Off by default (`LLAMA_GQZ_KEEPALIVE`).
- **An attention kernel for prompts.** Attention is 9.7-10.4% of the node time of a 512-token prompt on Qwen2.5-1.5B Q6_K and Q4_K_M, and 20.0% on BF16 Qwen3-0.6B (section 47); 28-48% at 4,000 tokens (section 48). Not written. Upstream's tile kernel did not skip masked keys on batches under 1,024 queries: done 2026-11-08, with one block per tile on large grids, prompts 0.89-0.96x upstream, estimate (sections 49-50). The part that grows with the square of the length runs at about 42-47% of the FP32 peak (sections 48, 51); the four parameters of the FP32 table do not move it (section 52), and a new kernel written for it reached 0.97 TFLOP/s at best in four versions, below the tile kernel (section 54).
- **Generation with 6 query heads per KV head** read each KV head 3 times on the tile kernel: done 2026-11-08 for one query (groups of 6), 0.94-0.96x per token at 4,096 positions on Qwen2.5-1.5B (section 53). Other ratios that are not a power of 2 (7 on Qwen2.5-0.5B and -7B) still read 7 times; not done.
- **Experts (MUL_MAT_ID), one token.** Coded experts now go through `fused_moe_idx8_v3g16` (section 57, granite 0.776x plain BF16). Floor measured (section 58): coded / floor 1.071 on granite. Done 2026-11-08 (section 59): expert tensors take no slot; prompts decode each used expert just before its product. Open: on OLMoE with layers in host memory coded still does not pass plain's best generation (0.96x); experts in host memory with some layers on the GPU (OLMoE, section 56) not tried with the kernel; quantized experts (mmvq with ids) not measured on this GPU.
- **`mmv_bf16` with layers in host memory.** On Qwen3-1.7B BF16 with 26 of 28 layers on the GPU, llama.cpp's BF16 product is 0.751x our `mmv_bf16`'s generation time (section 62); with every layer on the GPU ours is faster. Not located; autotune turns `LLAMA_BF16_MMV` off when it measures this.
- **The coded kernel on fast memory.** Coded / plain generation time grows with memory bandwidth: 1.22-1.29x on an RTX 2000 Ada, 1.86-1.96x on an RTX A6000, 2.17-2.38x on an RTX 5090 (sections 64, 66, 67). There the exponent decode sets the time; the interleave (section 65) and the existing switches do not reach it.
  Interleaving the exponent words too (as the sign/mantissa bytes) needs each group of 32 blocks padded to its longest block: estimated from the files, the exponent stream would grow 1.54x and the coded tensors 1.13x (Qwen2.5-1.5B 1,982.5 → 2,246.5 MiB; granite 1,713.1 → 1,938.8 MiB; `results/generation/exp_layout/exp_pad.py`, `exp_pad.log`). Not done: it gives back a third of the saving for a gain not measured.
  The decode is half of the coded time on the GTX 1050 Ti (section 71). A fixed-length exponent code would be almost free to decode: 3 bits indexing each tensor's 7 most frequent exponents plus an escape to a raw exponent, estimated from the BF16 files at 0.701-0.704 of BF16 (idx8: 0.667-0.675; entropy bound 0.662-0.664; 2 bits 0.757-0.766, 4 bits 0.750; `results/generation/exp_layout/fixed_code.py`, `fixed_code.log`). The file could stay idx8 and the 3-bit form be made at load, for VRAM only. A choice of the author's (memory against speed). *Update 2026-11-09:* built as `LLAMA_IDX8_X3` (RESULTS.md section 72), default off: exact, 0.702-0.704 of BF16 in VRAM, x3 / idx8 generation 0.72-0.77x on the GTX 1050 Ti (x3 / plain 0.96x on Qwen2.5). Open: whether it becomes the default (the author's choice), load time (2.6-2.8x idx8's with the threaded builder, rest not located). On an H100 SXM x3 / idx8 is 0.72x too, but x3 / plain stays 2.02x (section 73): the rest of the coded kernel, not only the decode, is what grows with bandwidth there.

Checked here, nothing to do: `mmv_bf16` and the fused kernel in groups of 16 already load through the read-only path, `LDG.E.CI` (`round23/sass_clean_*.txt`), whose loss cost Strata half its speed on the P40. MoE routing, expert caches and draft heads do not apply to our path. Their warning that a card past its thermal limit loses clock does not fit our two levels, whose clock is constant (section 39).


- **Coded weights at 2-8 tokens per step** (2026-11-09). *Done*, RESULTS.md section 78: the x3 kernel by 2-8 vectors decodes once per step; coded is 0.92-0.97x plain BF16 at 2-8 sequences on the GTX 1050 Ti (was 0.38-0.68x with the slot). Default on. Open: the same for idx8 tensors (x3 off) and for experts (MUL_MAT_ID with several tokens still takes the sorted path, one expert decoded at a time); prompts (batches above 8) still decode into the slot; other GPUs not measured.

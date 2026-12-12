# Plan: weights decoded during inference inside llama.cpp

> **Status 2026-12-12:** the last status in this file is of 2026-11-07 (section 45); later work is in `RESULTS.md`
> sections 46-99. The llama.cpp clone named below was a local working copy.

Written 2026-11-05 at the author's request. In the private llama.cpp clone (b11727, commit 8f97d82, on top of `llamacpp_gqz/gqz_stream.patch`);
nothing goes upstream. So far a `.gqz` is decoded once, at load (`RESULTS.md` sections 25, 30): it saves disk, not VRAM. Here the weights stay coded
in VRAM and each layer is decoded when it runs, as the DF11 and idx8 runtimes do in transformers. Order set by the author: F16/BF16 first, then the idx8 kernels.

## Stage 1: F16 and BF16, one layer at a time, with the GQZ2 kernels

Scope: CUDA, one GPU, one model and one context at a time. `LLAMA_GQZ_LIVE=1` turns it on; off, nothing changes.

- **Slot.** Each `blk.N.` tensor that is coded and at least 64 KiB gets its address at load, inside one device buffer as large as the largest layer. All layers
  overlap at the same addresses, so tensor pointers never change and views stay valid. Other tensors (norms, the output matrix) are decoded at load as before.
  `LLAMA_GQZ_LIVE=2` puts the output matrix in the slot too.
- **Store.** The coded fields stay in VRAM with their tables and block starts (computed once). Decoding shares one scratch buffer, as large as the largest tensor needs.
- **Hook.** In `ggml_cuda_graph_evaluate_and_capture`, before a node runs (and before fusion is tried, looking a few nodes ahead), if the node reads a tensor
  of a layer that is not in the slot, the layer's kernels are launched on the node's own stream, so order holds without a host wait. A node that would read a tensor of another layer aborts rather than computing with wrong weights.
- **Other readers.** CUDA graphs are turned off while live tensors exist, since a captured graph would not re-check the slot. Reads and copies of a live tensor out of the
  backend decode its layer first.
- **Limits accepted for now.** A live tensor out of device memory at load is an error (it has no host copy to fall back on). Concurrent streams are refused.

Measured on the GTX 1050 Ti, Qwen3-0.6B in BF16 and F16: logits against the `.gguf`, each tensor against the CPU decoder, the VRAM used, the time at batch 512 and at batch 1. Predictions in `PREDICTIONS.md`.

## Stage 2: the idx8 kernels in llama.cpp

Whatever stage 1 gives, because it is the order the author set; stage 1's numbers say how much is at stake.

1. **idx8 decode** (`decode_idx8_v4s3`, `idx8-kernels/cuda/kernels.py`; exact on this GPU since 2026-10-26) in the same hook, reading the idx8 tensors `llamacpp_idx8/idx8.patch` already
   puts in a GGUF. It is a drop-in for stage 1's decode: same slot, faster kernel.
2. **Fused decode + product** (`FusedMatvec2` variant 4, `FusedMatvecAny`): `ggml_cuda_op_mul_mat` over an idx8 tensor at batch 1 decodes while multiplying, with no slot and no scratch. This is what made the
   transformers runtime 0.88-0.94x BF16 per token on large GPUs. It needs input widths that are multiples of 64 and has only run under torch. Not yet measured on this GPU in a product.
3. **Batches above 1**: decode into the slot (1) when the fused kernel does not apply.

## Stage 3: overflow to the CPU

Unlike transformers, llama.cpp puts what does not fit on the CPU (`-ngl`). A CPU layer stays decoded at load, for now. To measure: elapsed as `-ngl` falls, against the `.gguf`, expecting a cost proportional to the layers on the GPU. A large gap
is a margin to record. Then a live CPU path if the numbers ask for it.

Anything found on the way that llama.cpp could do better goes to `LLAMACPP_MARGINS.md`, solved or not.

## Status, 2026-11-05

Stages 1, 2 and the measurement of stage 3 are done on one model and one GPU: `RESULTS.md` section 31. Next, in order of what they would settle: a model that fits on the GPU only because it stays coded; real generation instead of `llama-perplexity`; a GPU with CUDA graphs; fused kernel variant 5. A live CPU path is not asked for by these numbers: without decoding on the GPU the CPU layers run as the `.gguf`'s.

## Status, later on 2026-11-05

Real generation walked end to end: `RESULTS.md` section 32. All weights coded in VRAM: 1.27x per token, 252 MiB less. Next, by the author's order: more speed on this path first (`LLAMACPP_MARGINS.md`, open items), then idx8 for F16 and other GPUs and architectures.

Later on 2026-11-05: section 33 explains blocks per launch and gives llama.cpp's product a 0.87-0.91x replacement for BF16. Left on this path: instructions per symbol in the fused kernel, launches per token, and the jump at 6,144 threads. Then idx8 for F16, other GPUs and architectures.

Later on 2026-11-05: section 34, groups of 16 by default, 1.39x. Next by the author's order: idx8 for F16, then a review of llama.cpp with quantized GGUFs for the same kinds of margin.

Later on 2026-11-05: section 35, idx8 for F16, exact on two files. 1.41x with low mantissa bits zero, 3.17x with them pseudorandom, that second cost not located. Next by the author's order: the review of llama.cpp with quantized GGUFs. Other GPUs after that.

Later on 2026-11-05: section 36, the first step of that review: 1 warp at one column on Pascal, 0.69-0.89x per token on 8 quantized files, on one GPU. Left of the review: 2-8 columns and `mmq.cu`.

2026-11-06: section 37 closes that review on Pascal: 0.465-0.981x at 2-8 columns, 0.79-0.96x at 16-32 columns, 0.83-0.84x on Q8_0 prompts, on one GPU. Next by the author's order: idx8 at F16 is done, so other GPUs and architectures, then new models.

Later on 2026-11-06: section 40, 11-bit table, occupancy 6 and blocks by the rule below Volta: all weights coded 1.192x `.gguf` on BF16 and 1.957x on `model-f16n`, on one GPU. Next by the author's list of 2026-11-06 (only the desktop, this machine and the Intel box): the fused kernel's rare paths, then the rest of `LLAMACPP_MARGINS.md`.

Later on 2026-11-06: sections 41 and 42, inputs queued (0.987-0.993x) and Q5_K measured and tuned. What is left of the fused kernel is per weight.

2026-11-07: section 43, the path on an Intel HD Graphics 500: new kernels 0.716x llama.cpp's; all weights coded 2.018x, 331 MiB less, exact.

Later on 2026-11-07: sections 44 and 45, BF16 on Intel, and sums by shuffles in the fused kernels below Volta: all coded 1.145x `.gguf` on BF16, 1.820x on `model-f16n`. Sources in `ATTRIBUTION.md`.

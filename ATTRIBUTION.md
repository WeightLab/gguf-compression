# Sources, licences and credit

What this work builds on or took ideas from. Licences are as read in each project's own `LICENSE` file on the date given, unless the line says otherwise. Add a line here when a source is used; say whether code or only an idea came from it. Check this file again before anything is published (`NORMS.md` 6.1, 6.4).

## Code this project's patch modifies

- **llama.cpp / ggml** ([ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)), commit 8f97d82da, MIT, "Copyright (c) 2023-2026 The ggml authors", read 2026-11-07. `llamacpp_gqz/gqz.patch`, `gqz_stream.patch` (on 8f97d82da) and `gqz_stream_v1.patch` (on v1.0.0, b1b770d90) are modifications of it, and the 47 files `results/**/mmvq_*.cu` with `results/generation/mmvq_ca/mmvq_ca.patch` are modified copies of its `ggml/src/ggml-cuda/mmvq.cu` at 8f97d82da; its MIT notice applies to what is derived from it and is in `LICENSE.llama.cpp`. It also includes OpenCL kernels of that project, changed for Intel (`RESULTS.md` section 43).

## Ideas taken, no code copied

- **Strata** ([Niko1221/Strata](https://github.com/Niko1221/Strata)), read at commit 146df3c468739147f520ac3816de806f71232571, MIT, "Copyright (c) 2026 Niko1221 and the Strata contributors", read 2026-11-07. From `src/kernels/cuda/q8_sm60.cuh`: a reduction by shuffle in place of shared memory and a barrier per row, in our fused kernels, written again (`RESULTS.md` section 45). From `docs/OLDER_GPUS.md` and `bench/results/2026-10-12-p40-sm61-kernels/README.md`: three more were tested or sized and are not in the patch: tables left in global memory, cuBLAS's choice of kernel with FP16 operands, and a wider dequantization kernel (`RESULTS.md` sections 45, 46). Their numbers are theirs, on other GPUs, and were not reproduced. If code is ever copied, the file keeps its notice and this line changes.

- **Strata, again** ([Niko1221/Strata](https://github.com/Niko1221/Strata)), docs read at commit 5f0ae5b55acfd618070709b4237303bbb19b49a7 on 2026-11-11 (licence as read on 2026-11-07): `docs/MMVQ_IL_TABLE.md`, a per-card table of how many matrix rows one warp takes (1, 2 or 4) by type, token count and row count, for 2-8 tokens; `docs/QSAROWS.md`, a kernel whose cost per row was in shared-memory loads and shuffles. Read before designing `RESULTS.md` sections 81-83 (rows per block at one column); no code read or copied.

- **Miner Llama** ([Cinderella-Man/miner-llama](https://github.com/Cinderella-Man/miner-llama)), read at commit 9e86eaf0289fcb04198b8d2918abab2aa9f0a0bf, MIT, "Copyright (c) 2023-2026 The ggml authors" (the licence of llama.cpp, which it forks; the fork adds no holder of its own there), read 2026-11-07. From `ggml/src/ggml-cuda/keepalive.cu`: one low-priority thread that keeps the GPU counted as busy, written again in `RESULTS.md` section 47's test and kept in the patch, off by default (`LLAMA_GQZ_KEEPALIVE`). Their numbers are theirs, on P106 cards.

- **NWC** ([parda21/NWC](https://github.com/parda21/NWC)), Apache-2.0, read at commit 648b35f on 2026-09-27 (for idx8-kernels' related work). Its layout 2 (`docs/results.md` section 10 at that commit, 2026-09-19) is the same form as our x3 (`RESULTS.md` section 72, 2026-11-09): ranks 0-6 for each matrix's seven most frequent exponents, rank 7 an exception stored apart, the remaining byte kept raw, decoded with PRMT (`__byte_perm`) lookups. It came first and was read before x3 was built, so x3 is credited to it; our layout (3-bit codes in u32 words, sign in the raw byte, escapes located by offsets per 32 blocks) and kernels inside llama.cpp were written again, no code copied. Added 2026-12-13: this line was missing when the repository went public.

- **ZipServ** (Fan et al., arXiv:2603.17435, ASPLOS '26; code [HPMLL/ZipServ_ASPLOS26](https://github.com/HPMLL/ZipServ_ASPLOS26), Apache-2.0), paper read 2026-09-27 and 2026-10-20. Its TCA-TBE format (section 4.2) is also a fixed 3-bit code per weight over 7 exponents (7 contiguous values above a base, not the 7 most frequent) with a fallback, the sign/mantissa byte kept, fused into a tensor-core GEMM. Prior work for x3 as well; nothing taken from its code. Added 2026-12-13, as above.

## Read for comparison, nothing taken

- **Strata Qwen3.6 Pascal Optimized** ([SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized](https://github.com/SirDebugALot/Strata-Qwen3.6-35B-A3B-Pascal-Optimized)), commit 2c6c8d5, MIT, "Copyright (c) 2026 Niko1221 and the Strata contributors" in its `LICENSE`; a fork of ansonsi/Strata-Qwen3.6-35B-A3B, itself from Niko1221/Strata.
- **pascallama.cpp** ([madsteph74/pascallama.cpp](https://github.com/madsteph74/pascallama.cpp)). Its README says MIT; its licence file was not read.

## Tools

- **NVIDIA CUDA Toolkit 12.6**: compiler, and OpenCL headers and `libOpenCL.so` for the Intel build (`results/intel/build_cl.sh`). Used to build, and not redistributed here.

## Models

Revisions and SHA-256 of the files used: `results/model_sha256.txt`, `results/ternary2/sources.txt`, `METHODOLOGY.md` and each section. No model file or weight tensor is in this repository; only measurements of them. Each model keeps its own licence; the licences below are those its Hugging Face model card declares, read 2026-12-12 (the lines further down were read on the dates they give).

- **Llama-3.2-1B-Instruct** (Meta; bartowski/Llama-3.2-1B-Instruct-GGUF at 067b946c): Llama 3.2 Community License. Sections 1-4 and the container sections.
- **Meta-Llama-3.1-8B-Instruct** (Meta; bartowski/Meta-Llama-3.1-8B-Instruct-GGUF at bf5b95e9): Llama 3.1 Community License. Sections 18-19 on.
- **gemma-2-2b-it** (Google; bartowski/gemma-2-2b-it-GGUF at 855f67ca): Gemma Terms of Use. Section 18.
- **Qwen2.5-1.5B-Instruct GGUFs** (bartowski/Qwen2.5-1.5B-Instruct-GGUF at 9eadc661): Apache 2.0. Section 18 on (the BF16 model is listed below).
- **bitnet_b1_58-large** (1bitLLM, MIT; TQ2_0 conversion gianni-cor/bitnet_b1_58-large-TQ2_0 at e3131d78, whose card declares no licence). Sections 6-7, 24.
- **BitNet b1.58 2B4T** (Microsoft, MIT; TQ2_0 GGUF Synapticode/bitnet-b1.58-2B-4T-tq2_0-gguf at f965b421, MIT). Sections 24, 29.
- **Falcon-E-1B-Base** and **Falcon3-1B-Instruct-1.58bit** (TII): Falcon LLM License. Section 24.
- **Llama3-8B-1.58-100B-tokens** (brunopio/Llama3-8B-1.58-100B-tokens-GGUF at d0edcae1; its card declares no licence; base model Meta-Llama-3-8B-Instruct, Llama 3 Community License). Section 24.
- **Qwen3-0.6B** (section 5), **Qwen3-0.6B-Base** (`model-bf16.gguf`, revision da87bfb6, sections 24, 29 on) and
  **Qwen3-8B** (section 99) (Qwen): Apache 2.0.

- **Qwen2.5-1.5B-Instruct** ([Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)), revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306, Apache 2.0, "Copyright 2024 Alibaba Cloud" in its `LICENSE`, read 2026-11-08. Converted to BF16 GGUF and idx8 for RESULTS.md section 55 (`results/generation/run_ay.sh`); the files are not redistributed here.
- **granite-3.1-1b-a400m-instruct** ([ibm-granite/granite-3.1-1b-a400m-instruct](https://huggingface.co/ibm-granite/granite-3.1-1b-a400m-instruct)), revision 0da7a48b0276d500ce5922fd2b33944091fc6c09, Apache 2.0 (model card), read 2026-11-08; RESULTS.md section 56. Not redistributed.
- **Qwen3-1.7B** ([Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)), revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e, Apache 2.0 (model card and `LICENSE`), read 2026-11-08; section 56. Not redistributed.
- **OLMoE-1B-7B-0125-Instruct** ([allenai/OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct)), revision b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e, Apache 2.0 (model card), read 2026-11-08; section 56. Not redistributed.
- **idx8-kernels** ([WeightLab/idx8-kernels](https://github.com/WeightLab/idx8-kernels), MIT, same author): the idx8 format, and the idx8 decode and fused product kernels the patch carries (`idx8-kernels.inc`, `decode_idx8_*`, `fused_mmvf_idx8*`, section 31) come from its `cuda/`; `FusedMoE` in `cuda/kernels.py`, the idea of picking experts on the GPU in one launch, reused for `fused_moe_idx8_v3g16` (section 57).
- **mixed-precision-quantization** ([WeightLab/mixed-precision-quantization](https://github.com/WeightLab/mixed-precision-quantization), MIT, same author): `scripts/idx8_gguf.py` writes the idx8 GGUFs, `scripts/prep_baselines.py` the BF16 GGUF `model-bf16.gguf` (Qwen3-0.6B-Base); the text `C1p.txt` is the decoded text of its C1p token set (WikiText-2 train from token 2^20; CC BY-SA 3.0 and GFDL per the dataset card; written by its `scripts/autoquant.py texts`; `data/qwen3-0.6b-base/manifest.json` there).
- **DeepSeek-Coder-V2-Lite-Instruct** ([deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct](https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct)), revision e434a23f91ba5b4923cf6c9d9a238eb4a08e3a11, DeepSeek License Agreement (model card: `license: other`, `license_name: deepseek-license`), read 2026-11-12; GGUF Q4_K_M by bartowski ([bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF](https://huggingface.co/bartowski/DeepSeek-Coder-V2-Lite-Instruct-GGUF), revision 8f248fa2072348f77a8bc37754e470de1f61866e); section 90. Not redistributed.
- **Qwen2.5-Coder-14B-Instruct** ([Qwen/Qwen2.5-Coder-14B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-14B-Instruct)), revision aedcc2d42b622764e023cf882b6652e646b95671, Apache 2.0 (model card), read 2026-11-12; GGUF Q4_K_M by bartowski ([bartowski/Qwen2.5-Coder-14B-Instruct-GGUF](https://huggingface.co/bartowski/Qwen2.5-Coder-14B-Instruct-GGUF), revision 5b379ec4bf71bafecb5f9081ad28b19939128988); section 90. Not redistributed.

## Read for review (nothing taken, except the two tandem.cpp ideas named in its line)

- **tandem.cpp** ([ewhacc/tandem.cpp](https://github.com/ewhacc/tandem.cpp)), read at commit e1acb8877bfcf92b4ae7c9f0e0f1d896dbf6c683, MIT, "Copyright (c) 2026 ewhacc", read 2026-11-09. Reviewed in RESULTS.md section 76; no code copied. Two of its ideas were then tried, written again: q8_1 activation reuse across products (section 77, `LLAMA_Q8_REUSE`, no measurable gain) and coded products by 2-8 vectors with one decode (sections 78, 80). Its other ideas listed there (expert deduplication, graphs per shape) were not tried.
- **ITLAB**, "tandem.cpp on AMD: we ported it, but it didn't win" (2026-11-07) and "llama.cpp b12191 vs tandem.cpp expert cache on AMD" (2026-11-08), [itlab.cl](https://itlab.cl/en/tandem-cpp-on-amd-port-rx-9070-xt/), read 2026-11-09: the only independent measurements of tandem.cpp found; their numbers are quoted in section 76.

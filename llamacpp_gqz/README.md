# GQZ2 containers in llama.cpp (patch)

*Which file holds what (noted 2026-12-12):* `gqz_stream.patch` (on b11727) is frozen at its state of 2026-11-14. The HIP
port, the wave64 `BALLOT32`, the HIP default of `LLAMA_IDX8_BLOCKS` and the "maintained by hand" header of
`idx8-kernels.inc` described below are in `gqz_stream_v1.patch` (on v1.0.0) only.

Apply a patch with `patch -p1` (or `git apply`) on a clean llama.cpp tree at its commit, then build with CMake as
llama.cpp's own docs say (`-DGGML_CUDA=ON`, `-DGGML_HIP=ON` or `-DGGML_OPENCL=ON`); the exact build lines of each run are
in its run script under `results/`. `llamacpp_idx8/idx8.patch`, cited below, is in mixed-precision-quantization.

`gqz.patch` applies to llama.cpp b11727 (commit 8f97d82) and adds:

- `src/llama-gqz.{h,cpp}`: `gguf_pack.py unpack` in C++ (zstd header through the system `libzstd.so.1`, raw chunks,
  the coded fields of Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS and TQ2_0 packed back into ggml blocks; blocks decoded in
  parallel from the index);
- `src/llama-model-loader.cpp`: a model path that starts with `GQZ2` is restored into a memory file (`memfd_create`,
  Linux) and loaded through `/proc/self/fd/<n>`;
- `tools/gqz-unpack`: `llama-gqz-unpack IN.gqz OUT.gguf [threads]`.

Results: `RESULTS.md` section 21. Build as [mixed-precision-quantization](https://github.com/WeightLab/mixed-precision-quantization)'s `llamacpp_idx8/README.md` says, targets
`llama-perplexity llama-gqz-unpack`.

`gqz_stream.patch` replaces it on the same commit: the container is read in one pass, each tensor decoded into its
buffer and, for a non-host buffer, sent to the device slice by slice. Results: `RESULTS.md` sections 25 and 26.

Since 2026-11-04 `gqz_stream.patch` also decodes F16 and BF16 tensors (types 6 and 7 of `gguf_pack.py`). Results: `RESULTS.md`
section 29.

It also decodes with CUDA kernels at load when built with `GGML_CUDA` (`RESULTS.md` section 30; `LLAMA_GQZ_NOGPU=1` keeps the CPU path), and since 2026-11-26 with `GGML_HIP` too (one MI300X, gfx942: exact, `RESULTS.md` sections 98-99). On HIP builds `LLAMA_IDX8_BLOCKS` defaults to 0, one tile per block (section 99; measured on one MI300X VF only, applied to every HIP target).

Since 2026-11-05 it also keeps tensors coded in VRAM and decodes each layer when it runs, with `LLAMA_GQZ_LIVE=1` (layers) or `2` (also the output matrix); `LLAMA_GQZ_LIVE_TIME=1` waits on each decode and reports its time. `LLAMACPP_LIVE_PLAN.md`.

Since 2026-11-05 it also includes `llamacpp_idx8/idx8.patch`'s loader, and `LLAMA_GQZ_LIVE=1` on an idx8 GGUF keeps its tensors coded in VRAM; `LLAMA_IDX8_FUSED=1` adds the decode inside the product at batch 1. `ggml/src/ggml-cuda/idx8-kernels.inc` started as the output of `gen_idx8_cuda_kernels.py` and has been maintained by hand in the patch since 2026-11-15 (the file's second line says so). Kernels only in the patch: the x3 family (`decode_x3`, `fused_mmvf_x3`, `fused_moe_x3`, the NC and ROWS variants, with the wave64 `BALLOT32` and width-32 shuffles of 2026-11-26), the range and `_il` decoders, `fused_mmvf_idx8_v3g16_il`, `fused_moe_idx8_v3g16(_il)` and `mmv_bf16_moe`; generated functions such as `idx8_body` also carry hand edits (`IL`). The generator has meanwhile taken idx8-kernels changes the patch does not have (`GMLUT`, `DIRECT`, `idx8_put4`). Regenerating the file would drop the hand-written kernels, so the script writes nothing unless given `--reference` (`test_gen_idx8_cuda_kernels.py`). (Corrected 2026-11-26: this paragraph listed `mmv_f16` as written by hand and said the script emits only five kernels; it emits the fused v3/v4/v5/F16 kernels and `mmv_f16` too.)

`LLAMA_IDX8_VARIANT`: the fused kernel for BF16, groups of 16 by default (`RESULTS.md` section 34); F16 tensors always use `fused_mmvf_idx8_f16` (section 35). `LLAMA_BF16_MMV=0` turns off `mmv_bf16` and `mmv_f16`. Below Volta, `mmvq.cu` uses 1 warp at one column on Q8_0, Q6_K, Q5_K, Q4_K, IQ4_XS (section 36); `GQZ_MMVQ_NWARPS` in that file overrides it at compile time, `LLAMA_MMVQ_SMALL_K=0` turns off `small_k`, `LLAMA_MMVQ_LOG=1` prints what each shape uses, `LLAMA_MMVQ_DUMP=file` writes the first plain product for `results/generation/mmvq_exact.py`. `LLAMA_IDX8_CHECK=1` compares each weight through products by basis vectors; `LLAMA_IDX8_PHASE=1` times launches on the tensors of `blk.1`.

Below Volta with DP4A, on Q8_0, Q6_K, Q4_K and IQ4_XS (section 37): `mmvq` at 1 warp, up to 4 columns on Q8_0 and 3 on the others; `mmq` above that, at threads 128 up to J 32, and I 128 on Q8_0 from J 40 (`mmq-config-pascal-dp4a.cuh`). `GQZ_MMQ_MIN_QSUM` in `vecdotq.cuh` is 2: the quantized activation sum on Q4_K at J 8; 1 at all widths, 0 as llama.cpp. `LLAMA_MMVQ_MAX=n` sets the handover at run time.

## OpenCL on Intel Gen9 (`RESULTS.md` section 43)

Build with `-DGGML_OPENCL=ON -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF`; `results/intel/build_cl.sh` has the whole line. On Intel the attention reductions and the block reads are on by default: `GQZ_CL_FA=0 GQZ_CL_1ROW=0` gives llama.cpp's kernels. `LLAMA_IDX8_CL=1` with an F16 or BF16 idx8 file keeps weights coded on the device; `GQZ_CL_BF16=1` keeps plain BF16 matrices as BF16 instead of converting them to F16 (section 44); `LLAMA_IDX8_CHECK=1` compares each weight through basis vectors.


Since 2026-11-12 `gqz_stream.patch` adds q8_0-q4_0 to the default `GGML_CUDA_FA_QUANTS` (K q8_0, V q4_0 in flash
attention's vector kernel; without it llama.cpp converts that pair to f16, `RESULTS.md` section 85). A build directory
configured before then keeps its cached list: pass `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q8_0-q8_0;q8_0-q4_0;f16-f16;bf16-bf16"`.
The KV cache stays f16 unless `-ctk`/`-ctv` say otherwise; `autotune` tests the types and suggests them (section 86).

Since 2026-11-12 `mmvq.cu` reads `LLAMA_MMVQ_PLAIN=WxR` and `LLAMA_MMVQ_FUSED=WxR` (W warps, R rows per block, each 1, 2
or 4) for Q8_0, Q6_K, Q5_K, Q4_K and IQ4_XS at one column on the GENERIC and PASCAL tables, for plain products and for
products with fusion (gate, bias, scale); unset, the table and `small_k` decide as before. The nine kernels per type and
fusion are compiled ahead (`results/generation/mmvq_rt/apply_mmvq_rt.py` made the change; `RESULTS.md` sections 84, 87).
`LLAMA_MMVQ_LOG=1` prints "set by" on the launches they set. `autotune` tries them.

*Changes of 2026-11-14 (from the code review and the reading of llama.cpp's source), not yet built or run:* the
switches above also act on the TURING and GB10 tables (NVIDIA, warp of 32; unmeasured there), still not on AMD (wave64 on
GCN/CDNA; ~~no exactness check on HIP~~ the idx8 check runs on HIP since 2026-11-26, sections 98-99, but these mmvq switches
were not run there); the PASCAL table is limited to compute capability 6.x, so Maxwell and Kepler keep
stock's GENERIC table, and the device-side choice no longer differs from stock in nvcc's host pass;
`LLAMA_CUDA_GRAPHS_PASCAL=1` keeps CUDA graphs on pre-Volta GPUs, which stock disables (autotune tries it); the
`LLAMA_IDX8_CHECK` helpers free their buffers when an allocation fails. To check on the desktop: build, then
`results/generation/mmvq_rt/rt_check.py` (section 87's exactness check) and autotune.

*Note 2026-11-15:* the 2026-11-14 changes were built and checked on the desktop (`RESULTS.md` section 94).

## llama.cpp v1.0.0 (`gqz_stream_v1.patch`, 2026-11-15)

`gqz_stream_v1.patch` is `gqz_stream.patch` ported to llama.cpp's tag `v1.0.0` (commit b1b770d90, 2026-11-13): the same
43 files, conflicts resolved by hand (`PREDICTIONS.md` LV lists them). Apply with `patch -p1` (or `git apply`) on a
`git archive v1.0.0` tree. Differences from the port, all upstream's:
- `quantize_q8_1` stores d x (sum of the quantized values) as the block sum; our `GQZ_Q8_1_SCALE_256` sits on the new code.
- CUDA graphs keep several instances per graph (`graph.cuh`); `LLAMA_CUDA_GRAPHS_PASCAL=1` acts on the same check.
- Flash attention's mask scan counts the columns read through `kv_rows`; our scan stride and threshold apply to them.
- `GGML_CUDA_FA_QUANTS` defaults to upstream's list plus q8_0-q4_0 (upstream added f8_e4m3-f8_e4m3).
- OpenCL: the F16 product with 2-8 columns has a narrow-tile kernel upstream; a matrix kept as BF16 (`GQZ_CL_BF16=1`)
  still goes to our BF16 copy of the wide one. ~~Not built yet (no OpenCL headers on the machine of the port).~~
  *2026-11-15:* builds, and runs exact on the Intel HD Graphics 500 (`RESULTS.md` section 97).
`gqz_stream.patch` stays for 8f97d82da. Results: `RESULTS.md` section 97.

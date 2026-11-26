# AM attempt 2 (2026-11-26, 01:24-01:30 UTC): transcribed, weaker evidence than a data file (NORMS 1.2)

The folder of this attempt (/root/g/out2 on the droplet) was not fetched before the droplet was destroyed (01:31:09
UTC, by the local watchdog when the job chain was stopped for a fix). These lines are copied from the run log as the
controller's watcher printed it during the run.

- AM2, `gpu_decode.py --backend cupy` (gpu_kernels.py with the hiprtc ulong fix), B = 256: all five files restored
  byte for byte (SHA-256), with and without --check-cpu: Llama-3.2-1B-Instruct Q8_0, Q6_K, Q4_K_M, IQ4_XS, and
  bitnet_b1_58-large-TQ2_0 (uploaded; its Hugging Face repo answered 401). Wall time of the time pass 2.22 s (Q8_0),
  1.91 (Q6_K), 1.85 (Q4_K_M), 1.31 (IQ4_XS), 0.56 (bitnet); check pass 47.7-48.8 s (CPU decode), 10.2 s (bitnet).
- AM3: `llama-gqz-unpack` gave model-bf16.gguf byte for byte. BF16 on the GPU against the CPU reference: mean KLD
  0.000564 +- 0.000008, same top 97.843 %. .gqz at load and LLAMA_GQZ_LIVE=1 against the .gguf: mean KLD -0.000019,
  same top 100.000 %. NOT the GPU path: LLAMA_GQZ_CUDA was compiled only with GGML_CUDA (fixed: GGML_CUDA OR GGML_HIP),
  and the loader matched buffer names "CUDA<n>" only (HIP names them "ROCm<n>"; fixed), so GQZ2 and idx8 decoded on
  the CPU at load.
- AM4: LLAMA_IDX8_CHECK printed 0 check lines (the live path did not run, see above); the ballot mutant likewise 0:
  the x3 fix is not tested by this attempt. Tokens plain against "coded": same (both BF16 after the CPU decode).
- AM5 round 1 (tokens/s, llama-bench -p 512 -n 128 -fa 1): Qwen3-0.6B BF16 stock pp 51,061 tg 495.7; patched
  pp 51,891 tg 493.6; Llama-3.2-1B Q8_0 stock pp 34,888 tg 703.5, patched pp 35,473 tg 703.8; Q4_K_M stock pp 33,028
  tg 742.8, patched pp 32,607 tg 740.3. The "idx8" and "gqz" rows of this round decoded at load, so they are BF16 runs.

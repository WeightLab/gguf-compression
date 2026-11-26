# gguf-compression

> AI-built, human-directed: Claude Code (Anthropic) did most of the coding, debugging and
> test runs; the author chose what to build and measure, and decides what is published.

Can the quantized weights of a llama.cpp GGUF file be compressed further, losslessly?
First question: a Q8_0 file (8-bit integers in blocks of 32 with one FP16 scale per
block), and whether an entropy code with an idx8-style block index (as in
`../idx8-kernels/cuda`) makes it smaller, and by how much.

Status (2026-10-29): four files of Llama-3.2-1B-Instruct (bartowski) and one ternary model
(bitnet_b1_58-large, TQ2_0), each written to a real compressed file and decoded back to the original
byte for byte (SHA-256), on a CPU (`gguf_pack.py`, `RESULTS.md` section 10). Per tensor: q with a
Huffman code and an idx8-style index every B symbols (the smaller of idx8's 8-bit field and the
narrowest fixed width); each metadata field with a Huffman code and its own index every 64 values, or
raw, or stored once; the header compressed with zstd -3; the F32 tensors raw. Every block can be
found from the index alone (random access). Measured, % of the original file;
zstd 1.5.7 on the whole file, `-T0`:

| file | written, index every 64 symbols | every 256 | zstd -3 | zstd -19 |
|---|---|---|---|---|
| Q8_0 | 94.34% | 93.29% | 95.63% | 95.55% |
| Q6_K | 97.63% | 96.27% | 99.40% | 98.93% |
| Q4_K_M | 97.75% | 96.04% | 97.99% | 97.67% |
| IQ4_XS | 98.96% | 97.19% | 98.71% | 98.05% |
| bitnet_b1_58-large TQ2_0 (ternary; blocks of 5-trit groups) | 81.25% | 80.48% | 83.14% | 83.15% |

The size model of sections 4 and 8 (code lengths, no file) predicted these within 0.03-0.18 points; the
difference is the metadata index it did not count. zstd given the same separated fields (section 11) is
0.03-0.75 points smaller at -19 than the B = 256 container, with no random access: the container without
its indexes is smaller than that zstd baseline in every file, so the difference is the cost of the index. Larger index blocks (up to 2048 symbols) were
measured only in the size model: a further 0.34-0.60 points smaller than at 256 (section 4).

Files with 16-bit tensors, since 2026-11-04 (`RESULTS.md` section 29), B = 256: BitNet b1.58 2B4T (TQ2_0 + one F16 tensor) 70.65% (zstd -3 76.32%), Qwen3-0.6B in BF16
66.72% (zstd -3 77.93%), restored byte for byte, logits identical in llama.cpp. `gpu_decode.py` now takes decode7 by default, chosen per stream.
In llama.cpp with the model on a GTX 1050 Ti (section 30), GPU kernels decode at load in 0.40-1.30 s against 2.31-8.18 s on the CPU, on seven files, and a `.gqz` run takes 1.05-1.35x the elapsed time of its `.gguf`.

llama.cpp's own product on quantized GGUFs at batch 1, one GTX 1050 Ti (`RESULTS.md` section 36): 1 warp per block in place of the table's 4, 0.69-0.89x per token on 8 files of 3 models. Logits move within what a rounding change alone moves them; the sums were checked against an exact sum on 2 Q8_0 files.

At batches, same GPU, against the table at the same source (`RESULTS.md` section 37; 8 files, except where said): 0.465-0.724x per token at 8 columns, 0.748-0.974x at 2, 0.818-0.960x at 16, 0.849-0.938x at 32; prompts of 512 at 0.83-0.84x on Q8_0 and 0.945-1.008x on the others. On one GPU; not a model of others.

Weights kept coded in VRAM inside llama.cpp, since 2026-11-05 (`RESULTS.md` sections 31, 32; Qwen3-0.6B, GTX 1050 Ti, greedy generation on four prompts of one English text): all of them, decoded inside the product at batch 1 by the idx8 kernel, 1.27x the time per token of all-decoded, same 128 tokens, logits within a KLD below 0.000005, device memory 252 MiB lower of 1,137 MiB of model. Per layer with exact logits, idx8 2.60x and GQZ2 5.75x at batch 1, 1.07-1.10x at batch 512. A BF16 `.gguf` all decoded is itself 0.87-0.91x faster with `mmv_bf16` (section 33), so all weights coded cost 1.41x against that; 1.145x since sections 40 and 45 (table of 11 bits, occupancy 6, blocks by what fits, sums by shuffles, below Volta). idx8 also codes F16 (sections 35, 40, 45): exact on two files, 1.161x with the low mantissa bits zero, 1.820x with them pseudorandom, which is the closer proxy for an F16 from F32 weights. On an Intel HD Graphics 500 with the OpenCL backend (section 43): 0.716x with our kernels, and all weights coded 2.018x, exact, with 331 MiB less; BF16 files likewise (section 44).

*Corrected 2026-10-28:* the first version of this table (an estimate) left the 7.83 MB header raw in
the idx8-style columns while zstd compressed it, which made the idx8-style files 0.23 (ternary) to 0.76
(IQ4_XS) points larger than like for like (review
`REVIEW_2026-10-28.md`, E1). zstd baselines are whole-file only; no format-aware baseline.

The ternary model as a zero mask plus a packed sign stream (`RESULTS.md` section 7, 2026-10-22):
a one-pass, table-free code at 2 - p0 bits per weight (1.6336 here, 1.65-1.69 with block
offsets; TQ1_0 is 1.6875); coding the two streams with Huffman and the index reaches 1.60-1.61,
not under the 5-trit code. The sign stream is incompressible; only the mask gives 0.05-0.06 bits per weight.

A decoder for GPUs (one C source for OpenCL and CUDA/HIP, sections 12-14) restores the containers byte for
byte on pocl (OpenCL on a CPU, all ten), a GTX 1050 Ti (CUDA, all ten) and an Intel HD Graphics 500
(OpenCL, all ten; Q8_0 without the CPU cross-check, for memory). On the GTX 1050 Ti the first kernels gave 0.20-0.94 GB/s of GGUF bytes
(section 13); v2, with aligned word reads and coalesced writes, gives 1.2-2.8 GB/s, 3.1-7.7 times faster,
still 1-2.5% of the card's bandwidth (section 15); v3, with a quarter of the local memory per work-group,
reaches 2.3-4.4 GB/s on the Llama files (section 16, medians of five runs). On the HD 500 v3 gives
0.11-0.19 GB/s, and its decode kernel is no faster than v1's: the access-pattern gain does not carry
over to that GPU (section 17). On an AMD MI300X (section 98) the decoder and the llama.cpp patch are exact (idx8 check 0 wrong, a wave64 ballot bug found and fixed); coded fused generation takes 2.14-2.17x BF16's time per token there with the defaults set on NVIDIA, 2.00x on Qwen3-8B with one tile per block, now the patch's HIP default (section 99; its exactness check as a default is transcribed, weaker evidence; measured on one MI300X only); in Qwen3-8B generation with the old default the fused idx8 product kernel is 86.9 % of the GPU's kernel time, about 93 % of the gap to BF16. The decoder's byte-for-byte restore on HIP rests on a transcription (section 98).

On three more models (Qwen2.5-1.5B, gemma-2-2b, Llama-3.1-8B; Q8_0, Q6_K, Q4_K_M, IQ4_XS each) the container
comes within 1 point of Llama-3.2-1B's size at each format (93.43-98.15% at B = 256), 0.66-3.23 points under
zstd -3 on the whole file; all 24 containers restore byte for byte on the CPU and on the GTX 1050 Ti
(1.6-4.5 GB/s). gemma's 590 M-weight embedding passed the format's u32 offsets; streams that long now use
u64 offsets (section 18). The 8B file's slower decode there was the GPU clock, not the model: the driver
lowers the clock while the GPU waits between kernels, and at the same clock the 8B file decodes as fast per
cycle (section 19).

Added 2026-11-04 (sections 22-25). The GTX 1050 Ti's driver lowers the clock when the load stays at 1.25% or less
for 3.2 s, and usually after 2.6 s or more of idle; a restore keeps the GPU busy 1.4-10.8% of its wall time, so it
loses clock unless the host work is overlapped. At equal clock the decoder's cost is per element (one line per kernel
fits Llama-3.2-1B and Llama-3.1-8B); the 8B file's lower GB/s is its fewer bytes per weight. Kernels v4 (four rounds,
section 23): decode3 is limited by latency, chiefly the stream reads inside each block's chain; a smaller tile with
fewer registers decodes 1.58x faster at B = 64, about 1.1x at B = 256 (not the default yet). llama.cpp now reads a
container in one pass, decoding each tensor into its buffer: logits identical, peak RSS 1.005-1.010x the .gguf's
(section 25). Five ternary models (section 24): the ones trained ternary from scratch have more zeros (0.37-0.42)
than the ones converted from full precision (0.30-0.36) and code to 75.5-77.1% of TQ2_0; where a file keeps its
embedding in F16 (BitNet b1.58 2B4T), zstd beats the container, which does not code 16-bit tensors yet.

Details and scope: `RESULTS.md`. Untested ideas: `IDEAS.md`.

Also measured, outside the GGUF question (`RESULTS.md` section 5, Qwen3-0.6B BF16): weight
matrices have no spatial structure for a blob-based (Gaussian-splat) fit, as stored or after
reordering FFN neurons; reordering neurons does not change the size of DF11's or idx8's
per-tensor codes, which ignore position (idx8's index could change slightly, not measured); a
coder using the neighbour's exponent could gain at most 0.013 bits per weight.

To reproduce: download the files (revisions and SHA-256 in `results/model_sha256.txt`)
into `models/`; packages in `requirements.txt`. The exact command line of each run is in
its env file:

| section | command | conditions |
|---|---|---|
| layout | `python gguf_read.py models/FILE.gguf` | `results/gguf_layout*.txt` |
| 1 | `python q8_measure.py models/Llama-3.2-1B-Instruct-Q8_0.gguf --out results/q8_measure.json --verify blk.0.attn_k.weight blk.15.ffn_down.weight` | `results/q8_measure_env.txt` |
| 2-3 | `python kquants_check.py FILE ...`; `python kq_measure.py FILE --out results/kq_measure_TYPE.json --verify NAMES` | `results/kq_measure_env.txt`, `results/kq_measure_IQ4_XS_env.txt` |
| 4 | `kq_measure.py` on the four files into `results/blocks/`, then `python blocks_table.py` | `results/blocks_env.txt` |
| 5 | `python structure.py models/Qwen3-0.6B/model.safetensors --out results/structure`; `python structure_summary.py`; `python validate_reorder.py models/Qwen3-0.6B results/structure/ffn_orders.npz` | `results/structure/env.txt` |
| 6 | `python kq_measure.py models/bitnet_b1_58-large-TQ2_0.gguf --out results/ternary/kq_measure_bitnet_TQ2_0.json --verify ...` | `results/ternary/env.txt` |
| 7 | `python ternary_split.py models/bitnet_b1_58-large-TQ2_0.gguf --out results/ternary/split.json --verify ... --mutant`; `python ternary_wholefile.py` | `results/ternary/split_env.txt` |
| zstd | `./zstd_split.sh models/FILE.gguf OFFSET 3 19`; `python zstd_split_table.py` | `results/zstd_split/zstd_split.txt` |
| 9 | GQZ1, Q8_0 only: `gguf_pack.py` and `run_container.sh` at commit d4256c5, `./run_container.sh 64 256` | `results/container/run_B*.log` |
| 10 | `./run_container.sh STEM 64 256` for each file; `python container_table.py` | `results/container/run_STEM_B*.log` |
| 11 | `python zstd_fields.py models/STEM.gguf --levels 3 19 --out results/zstd_fields/STEM.json`; `python zstd_ranges.py ... --out results/zstd_fields/STEM_ranges.json`; `python chunk_entropy.py models/STEM.gguf`; `python zstd_table.py`; `python zstd_vs_container.py` | `results/zstd_fields/STEM*.log` |
| 12 | `.venv/bin/python` with pyopencl and pocl (`requirements.txt`): `./run_gpu_decode.sh pocl`; `gpu_compile_check.py --nvrtc LIB --sm 61 80 90` | `results/gpu_decode/run_pocl.log` |

Tests: `python test_q8_measure.py`, `python -m pytest test_structure.py test_ternary_split.py test_gguf_pack.py
test_zstd_fields.py test_zstd_ranges.py test_clock_threshold_table.py test_ternary_safetensors.py test_ternary_rows.py
test_ternary_rowclass.py`, and with pyopencl `python -m pytest test_gpu_decode.py`;
mutant runners `mutants_kquants.py`, `mutants_ternary.py`, `mutants_gguf_pack.py`, `mutants_gpu.py` (records in `results/`). Method,
accounting and threats to validity: `METHODOLOGY.md`.

Norms: `NORMS.md`; reporting problems: `REPORTING.md`.

## How this was made

The code, the measurements and these notes were made with Claude Code (Anthropic), under
the author's direction.

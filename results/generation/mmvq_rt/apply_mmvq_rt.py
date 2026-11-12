"""Section 87: warps and rows per block at one column chosen at run time (LLAMA_MMVQ_PLAIN, LLAMA_MMVQ_FUSED).

    python3 apply_mmvq_rt.py <llama.cpp tree>/ggml/src/ggml-cuda/mmvq.cu [--mutant]

Edits mmvq.cu of llama.cpp 8f97d82 + gqz_stream.patch in place (each replaced text must occur once). --mutant launches
plain products with the grid of R rows per block but a kernel that computes one row per block (the test must fail).
"""

import sys
from pathlib import Path

EDITS = [
    (
        (
            "template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false>\n"
            "__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)\n"
            "static __global__ void mul_mat_vec_q("
        ),
        (
            "// gqz_nw, gqz_rpb > 0: warps and rows per block set by LLAMA_MMVQ_PLAIN / LLAMA_MMVQ_FUSED (gqz_mmvq_rt below)\n"
            "template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int gqz_nw = 0, int gqz_rpb = 0>\n"
            "__launch_bounds__((gqz_nw > 0 ? gqz_nw : calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters))*ggml_cuda_get_physical_warp_size(), 1)\n"
            "static __global__ void mul_mat_vec_q("
        ),
    ),
    (
        (
            "    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);\n"
            "    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);\n"
        ),
        (
            "    constexpr int nwarps = gqz_nw > 0 ? gqz_nw : calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);\n"
            "    constexpr int rows_per_cuda_block = gqz_rpb > 0 ? gqz_rpb : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);\n"
        ),
    ),
    (
        "template <ggml_type type>\nstatic void mul_mat_vec_q_moe_launch(",
        """// GQZ: warps (W) and rows (R) per block at one column, chosen at run time on the GENERIC and PASCAL tables for Q8_0, Q6_K,
// Q5_K, Q4_K and IQ4_XS: LLAMA_MMVQ_PLAIN=WxR for plain products, LLAMA_MMVQ_FUSED=WxR for products with fusion (a gate,
// a bias or a scale in the same kernel), W and R in 1, 2, 4. Unset: the table and small_k as before. The nine kernels per
// type and fusion are compiled ahead. RESULTS.md sections 84 (the study) and 87 (this switch); autotune tries them.
static constexpr __host__ __device__ bool gqz_mmvq_rt_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q4_K ||
           type == GGML_TYPE_IQ4_XS;
}

// 10*W + R, or 0 when unset or not one of the compiled pairs (with a warning)
static int gqz_mmvq_rt_parse(const char * name) {
    const char * s = getenv(name);
    if (s == nullptr || *s == '\\0') {
        return 0;
    }
    int w = 0, r = 0;
    char x = 0;
    if (sscanf(s, "%d%c%d", &w, &x, &r) == 3 && x == 'x' && (w == 1 || w == 2 || w == 4) && (r == 1 || r == 2 || r == 4)) {
        return 10*w + r;
    }
    fprintf(stderr, "%s=%s: expected WxR with W and R in 1, 2, 4; ignored\\n", name, s);
    return 0;
}

template <ggml_type type, int nw, int rpb>
static void gqz_mmvq_rt_launch(
        const bool fused, const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const int nrows_x, const int nchannels_dst, const int nsamples_dst, const int warp_size,
        const uint32_t ids_stride, cudaStream_t stream) {
    const dim3 block_nums((nrows_x + rpb - 1) / rpb, nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, nw, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    if (fused) {
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, 1, true, false, false, nw, rpb>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q<type, 1, false, false, false, nw, rpb>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
            channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
            sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
    }
}

template <ggml_type type>
static void gqz_mmvq_rt(const int code, const bool fused, const void * vx, const void * vy, const int32_t * ids,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const int nrows_x, const int nchannels_dst, const int nsamples_dst, const int warp_size,
        const uint32_t ids_stride, cudaStream_t stream) {
#define GQZ_MMVQ_RT_CASE(W, R) case 10*W + R: gqz_mmvq_rt_launch<type, W, R>(fused, vx, vy, ids, fusion, dst, ncols_x, \\
        nchannels_y, stride_row_x, stride_col_y, stride_col_dst, channel_ratio, stride_channel_x, stride_channel_y, \\
        stride_channel_dst, sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x, nchannels_dst, \\
        nsamples_dst, warp_size, ids_stride, stream); break;
    switch (code) {
        GQZ_MMVQ_RT_CASE(1, 1) GQZ_MMVQ_RT_CASE(1, 2) GQZ_MMVQ_RT_CASE(1, 4)
        GQZ_MMVQ_RT_CASE(2, 1) GQZ_MMVQ_RT_CASE(2, 2) GQZ_MMVQ_RT_CASE(2, 4)
        GQZ_MMVQ_RT_CASE(4, 1) GQZ_MMVQ_RT_CASE(4, 2) GQZ_MMVQ_RT_CASE(4, 4)
        default: GGML_ABORT("gqz_mmvq_rt: code %d", code);
    }
#undef GQZ_MMVQ_RT_CASE
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(""",
    ),
    (
        "            // LLAMA_MMVQ_SMALL_K=0: never, to compare with what the lists above choose\n",
        """            // LLAMA_MMVQ_PLAIN / LLAMA_MMVQ_FUSED: warps and rows per block set at run time (gqz_mmvq_rt above)
            if constexpr (gqz_mmvq_rt_type(type)) {
                static const int rt_plain = gqz_mmvq_rt_parse("LLAMA_MMVQ_PLAIN");
                static const int rt_fused = gqz_mmvq_rt_parse("LLAMA_MMVQ_FUSED");
                const bool fused = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                   fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
                const int rt = fused ? rt_fused : rt_plain;
                if (rt != 0 && (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL)) {
                    const int nch = nchannels_dst + (fusion.shared_up != nullptr);
                    gqz_mmvq_rt<type>(rt, fused, vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y,
                        stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                        stride_sample_x, stride_sample_y, stride_sample_dst, nrows_x, nch, nsamples_dst, warp_size, ids_stride,
                        stream);
                    static const bool rt_log = getenv("LLAMA_MMVQ_LOG") != nullptr;
                    static std::set<std::pair<uint64_t, int>> rt_seen;
                    if (rt_log && rt_seen.insert({(uint64_t(ncols_x) << 32) | uint32_t(nrows_x), int(fused)}).second) {
                        fprintf(stderr, "MMVQ %s ncols %d nrows %d: threads %d, rows per block %d, small_k 0, fused %d, blocks %d, set by %s\\n",
                            ggml_type_name(type), ncols_x, nrows_x, (rt / 10) * warp_size, rt % 10, int(fused),
                            (nrows_x + rt % 10 - 1) / (rt % 10), fused ? "LLAMA_MMVQ_FUSED" : "LLAMA_MMVQ_PLAIN");
                    }
                    break;
                }
            }
            // LLAMA_MMVQ_SMALL_K=0: never, to compare with what the lists above choose
""",
    ),
]

MUTANT = (
    "        ggml_cuda_kernel_launch(mul_mat_vec_q<type, 1, false, false, false, nw, rpb>, launch_params,",
    "        ggml_cuda_kernel_launch(mul_mat_vec_q<type, 1, false, false, false, nw, 1>, launch_params,",
)


def main():
    p = Path(sys.argv[1])
    s = p.read_text()
    edits = EDITS + ([MUTANT] if "--mutant" in sys.argv[2:] else [])
    for old, new in edits:
        if s.count(old) != 1:
            raise SystemExit(f"{p}: expected once, found {s.count(old)}: {old[:80]!r}")
        s = s.replace(old, new)
    p.write_text(s)
    print(f"{p.name}: {len(edits)} edits")


if __name__ == "__main__":
    main()

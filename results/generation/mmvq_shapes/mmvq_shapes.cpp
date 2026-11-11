// One quantized matrix-vector product (MUL_MAT, one column) of a chosen type and shape on the CUDA backend, timed.
// RESULTS.md section 81, predictions BX. The library under test is whichever libggml-cuda the loader finds first
// (run_bx.sh puts one build per warp count on LD_LIBRARY_PATH).
//
//   mmvq_shapes <type> <K> <N> <cache dir> [rounds]
//
// K: row length (weights per row, the product's inner dimension); N: rows. M copies of the matrix (distinct buffers,
// same values) go in one graph so that the weights read per compute are at least 64 MB, larger than the L2. Each round
// computes the graph once and times it on the host (ggml_backend_graph_compute waits for the GPU); the time per product
// is the round's time / M. It includes each node's quantization of the vector to q8_1, as generation does.
// Check: copy 0's output against the host sum in double of the dequantized weights times the F32 vector (relative L2);
// the GPU rounds the vector to 8 bits, so this is a coarse check (about 1e-3), which a dropped K block fails by far.
// Output: one JSON line on stdout.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static ggml_type type_from_name(const char * name) {
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n && strcmp(n, name) == 0) {
            return (ggml_type) t;
        }
    }
    fprintf(stderr, "unknown type %s\n", name);
    exit(2);
}

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <type> <K> <N> <cache dir> [rounds]\n", argv[0]);
        return 2;
    }
    const ggml_type type   = type_from_name(argv[1]);
    const int64_t   K      = atoll(argv[2]);
    const int64_t   N      = atoll(argv[3]);
    const std::string cache = argv[4];
    const int       rounds = argc > 5 ? atoi(argv[5]) : 21;
    if (K % ggml_blck_size(type) != 0) {
        fprintf(stderr, "K %lld is not a multiple of the block size %lld\n", (long long) K, (long long) ggml_blck_size(type));
        return 2;
    }

    const size_t row_bytes = ggml_row_size(type, K);
    const size_t w_bytes   = row_bytes * N;
    const int    M         = (int) std::min<size_t>(64, std::max<size_t>(1, (64u << 20) / w_bytes + 1));

    // weights: N(0,1) values, quantized once and kept in the cache dir so every library reads the same bytes
    std::vector<uint8_t> q(w_bytes);
    std::vector<float>   x(K);
    const std::string path = cache + "/" + argv[1] + "_" + argv[2] + "_" + argv[3] + ".bin";
    FILE * f = fopen(path.c_str(), "rb");
    if (f && fread(q.data(), 1, w_bytes, f) == w_bytes && fread(x.data(), sizeof(float), K, f) == (size_t) K) {
        fclose(f);
    } else {
        if (f) {
            fclose(f);
        }
        std::mt19937 rng(1234);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> w((size_t) K * N);
        for (auto & v : w) {
            v = nd(rng);
        }
        for (auto & v : x) {
            v = nd(rng);
        }
        ggml_quantize_chunk(type, w.data(), q.data(), 0, N, K, nullptr);
        f = fopen(path.c_str(), "wb");
        if (!f || fwrite(q.data(), 1, w_bytes, f) != w_bytes || fwrite(x.data(), sizeof(float), K, f) != (size_t) K) {
            fprintf(stderr, "cannot write %s\n", path.c_str());
            return 1;
        }
        fclose(f);
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "no CUDA backend\n");
        return 1;
    }

    const size_t graph_size = 2 * (size_t) M + 8;
    ggml_init_params ip = { ggml_tensor_overhead() * (2 * M + 4) + ggml_graph_overhead_custom(graph_size, false), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    std::vector<ggml_tensor *> ws(M), ys(M);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_size, false);
    for (int m = 0; m < M; ++m) {
        ws[m] = ggml_new_tensor_2d(ctx, type, K, N);
        ys[m] = ggml_mul_mat(ctx, ws[m], xt);
        ggml_build_forward_expand(gf, ys[m]);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    ggml_backend_tensor_set(xt, x.data(), 0, K * sizeof(float));
    for (int m = 0; m < M; ++m) {
        ggml_backend_tensor_set(ws[m], q.data(), 0, w_bytes);
    }

    for (int i = 0; i < 5; ++i) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "compute failed\n");
            return 1;
        }
    }
    std::vector<double> us(rounds);
    for (int r = 0; r < rounds; ++r) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        const auto t1 = std::chrono::steady_clock::now();
        us[r] = std::chrono::duration<double, std::micro>(t1 - t0).count() / M;
    }

    // check copy 0 against the host sum in double
    std::vector<float> y(N);
    ggml_backend_tensor_get(ys[0], y.data(), 0, N * sizeof(float));
    const auto * tr = ggml_get_type_traits(type);
    std::vector<float> wrow(K);
    double num = 0.0, den = 0.0;
    for (int64_t n = 0; n < N; ++n) {
        tr->to_float(q.data() + n * row_bytes, wrow.data(), K);
        double s = 0.0;
        for (int64_t k = 0; k < K; ++k) {
            s += (double) wrow[k] * (double) x[k];
        }
        num += (y[n] - s) * (y[n] - s);
        den += s * s;
    }
    const double rel_l2 = std::sqrt(num / den);
    uint64_t h = 1469598103934665603ull;  // FNV-1a over the output's bytes
    for (size_t i = 0; i < N * sizeof(float); ++i) {
        h = (h ^ ((const uint8_t *) y.data())[i]) * 1099511628211ull;
    }

    std::vector<double> s = us;
    std::sort(s.begin(), s.end());
    printf("{\"type\": \"%s\", \"K\": %lld, \"N\": %lld, \"M\": %d, \"w_bytes\": %zu, \"rounds\": %d, \"us\": [",
           argv[1], (long long) K, (long long) N, M, w_bytes, rounds);
    for (int r = 0; r < rounds; ++r) {
        printf("%s%.4f", r ? ", " : "", us[r]);
    }
    printf("], \"us_median\": %.4f, \"us_min\": %.4f, \"rel_l2\": %.6e, \"out_fnv\": \"%016llx\"}\n", s[rounds / 2], s[0], rel_l2,
           (unsigned long long) h);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}

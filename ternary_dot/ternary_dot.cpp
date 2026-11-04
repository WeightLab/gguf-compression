// One matrix-vector product over a real TQ2_0 tensor, in TQ2_0 and TQ1_0 with ggml's own kernels, and in a mask + signs
// format decoded while multiplying. Every kernel's result is checked against a scalar product of the trits.
//
// Format "mask": for each block of 256 weights, a 256-bit mask (1 = non-zero); the scales d (a table per block here, read
// the same way by all mask kernels; counted both per block and per distinct value, since these tensors hold one or two);
// a stream of one sign bit per non-zero weight (1 = negative); one 32-bit sign offset per row. A row's product reads its
// signs in order, so no offset per block is needed.
//
// Usage: ternary_dot FILE OFFSET ROWS COLS MODE [ROUNDS THREADS...]
//   MODE check: sizes and correctness only, no timing. MODE time: also one tab-separated row per kernel, thread count
//   and round. Exit 1 if any kernel differs from the scalar product.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <time.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

constexpr int K = 256;
struct tq2_block { uint8_t qs[K / 4]; uint16_t d; };
struct tq1_block { uint8_t qs[(K - 4 * K / 64) / 5]; uint8_t qh[K / 64]; uint16_t d; };
struct q8k_block { float d; int8_t qs[K]; int16_t bsums[K / 16]; };
static_assert(sizeof(tq2_block) == 66 && sizeof(tq1_block) == 54, "block sizes of ggml-common.h");

extern "C" {
void ggml_vec_dot_tq2_0_q8_K(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc);
void ggml_vec_dot_tq1_0_q8_K(int n, float * s, size_t bs, const void * x, size_t bx, const void * y, size_t by, int nrc);
void dequantize_row_tq2_0(const tq2_block * x, float * y, int64_t k);
void dequantize_row_tq1_0(const tq1_block * x, float * y, int64_t k);
void quantize_row_tq1_0_ref(const float * x, tq1_block * y, int64_t k);
float ggml_fp16_to_fp32(uint16_t);
void ggml_cpu_init(void);  // fills the FP16 table; without this call ggml's kernels gave wrong results on the dev box (2026-11-04)
}

struct mask_block { uint64_t m[4]; };

struct tensors {
    int64_t rows, cols, nb;  // nb = blocks per row
    std::vector<tq2_block> t2;
    std::vector<tq1_block> t1;
    std::vector<int8_t> trits;
    std::vector<float> ds;  // the scale of each block, in a table so that all mask kernels read it alike
    std::vector<mask_block> masks;
    std::vector<uint8_t> signs;  // padded: kernels read 8 bytes at a time
    std::vector<uint32_t> row_off;
    uint64_t nnz = 0;
};

static uint8_t PDEP8[256][256];

static void make_lut() {
    for (int m = 0; m < 256; m++) {
        for (int s = 0; s < 256; s++) {
            int out = 0, k = 0;
            for (int b = 0; b < 8; b++) {
                if (m >> b & 1) {
                    if (s >> k & 1) out |= 1 << b;
                    k++;
                }
            }
            PDEP8[m][s] = (uint8_t) out;
        }
    }
}

// ---------------- ground truth: the trits, one at a time

static float dot_ref(const tensors & T, int64_t row, const q8k_block * y) {
    float sumf = 0;
    const int8_t * t = &T.trits[row * T.cols];
    for (int64_t i = 0; i < T.nb; i++) {
        int sum = 0;
        for (int j = 0; j < K; j++) sum += t[i * K + j] * y[i].qs[j];
        sumf += (float) sum * (T.ds[row * T.nb + i] * y[i].d);
    }
    return sumf;
}

// ---------------- the kernels

static float dot_tq2(const tensors & T, int64_t row, const q8k_block * y) {
    float s;
    ggml_vec_dot_tq2_0_q8_K((int) T.cols, &s, 0, &T.t2[row * T.nb], 0, y, 0, 1);
    return s;
}

static float dot_tq1(const tensors & T, int64_t row, const q8k_block * y) {
    float s;
    ggml_vec_dot_tq1_0_q8_K((int) T.cols, &s, 0, &T.t1[row * T.nb], 0, y, 0, 1);
    return s;
}

static inline uint64_t sign_window(const uint8_t * signs, uint64_t off) {
    uint64_t w;
    memcpy(&w, signs + (off >> 3), 8);
    return w >> (off & 7);
}

// walks the set bits of the mask; no SIMD, no table
static float dot_mask_scalar(const tensors & T, int64_t row, const q8k_block * y) {
    const uint8_t * signs = T.signs.data();
    uint64_t off = T.row_off[row];
    float sumf = 0;
    for (int64_t i = 0; i < T.nb; i++) {
        const mask_block & b = T.masks[row * T.nb + i];
        int sum = 0;
        for (int w = 0; w < 4; w++) {
            uint64_t m = b.m[w];
            const int8_t * q = y[i].qs + 64 * w;
            while (m) {
                const int t = __builtin_ctzll(m);
                m &= m - 1;
                const int neg = (signs[off >> 3] >> (off & 7)) & 1;
#ifdef MUT_SIGN_OFFSET
                off += neg ? 2 : 1;
#else
                off++;
#endif
                sum += (q[t] ^ -neg) + neg;
            }
        }
        sumf += (float) sum * (T.ds[row * T.nb + i] * y[i].d);
    }
    return sumf;
}

#ifdef __AVX2__
static inline int hsum_i32(__m256i v) {
    __m128i a = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0x4E));
    a = _mm_add_epi32(a, _mm_shuffle_epi32(a, 0xB1));
    return _mm_cvtsi128_si32(a);
}

// 32 bits to 32 bytes of 0xFF or 0
static inline __m256i bits_to_bytes(uint32_t x) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x((long long) 0x8040201008040201ULL);
    const __m256i v = _mm256_shuffle_epi8(_mm256_set1_epi32((int) x), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(v, bit), bit);
}

template <typename Expand>
static inline float dot_mask_avx2(const tensors & T, int64_t row, const q8k_block * y, Expand expand) {
    const uint8_t * signs = T.signs.data();
    uint64_t off = T.row_off[row];
    const __m256i one8 = _mm256_set1_epi8(1), one16 = _mm256_set1_epi16(1);
    float sumf = 0;
    for (int64_t i = 0; i < T.nb; i++) {
        const uint32_t * m = (const uint32_t *) T.masks[row * T.nb + i].m;
        __m256i acc = _mm256_setzero_si256();
        for (int w = 0; w < 8; w++) {
#ifdef MUT_MASK_BIT
            const uint32_t mw = m[w] & 0x7FFFFFFFu;
#else
            const uint32_t mw = m[w];
#endif
            const uint32_t neg = expand(mw, signs, off);
            off += (uint64_t) _mm_popcnt_u32(m[w]);
            const __m256i q = _mm256_loadu_si256((const __m256i *) (y[i].qs + 32 * w));
            const __m256i keep = _mm256_and_si256(q, bits_to_bytes(mw));
            const __m256i n = bits_to_bytes(neg);
            const __m256i v = _mm256_sub_epi8(_mm256_xor_si256(keep, n), n);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(one8, v), one16));
        }
        sumf += (float) hsum_i32(acc) * (T.ds[row * T.nb + i] * y[i].d);
    }
    return sumf;
}

static float dot_mask_avx2_lut(const tensors & T, int64_t row, const q8k_block * y) {
    return dot_mask_avx2(T, row, y, [](uint32_t m, const uint8_t * signs, uint64_t off) {
        uint32_t out = 0;
        for (int k = 0; k < 4; k++) {
            const uint32_t mb = (m >> (8 * k)) & 255;
            uint16_t w;
            memcpy(&w, signs + (off >> 3), 2);
            out |= (uint32_t) PDEP8[mb][(w >> (off & 7)) & 255] << (8 * k);
            off += (uint64_t) _mm_popcnt_u32(mb);
        }
        return out;
    });
}

#ifdef __BMI2__
static float dot_mask_avx2_pdep(const tensors & T, int64_t row, const q8k_block * y) {
    return dot_mask_avx2(T, row, y, [](uint32_t m, const uint8_t * signs, uint64_t off) {
        return (uint32_t) _pdep_u64(sign_window(signs, off), m);
    });
}
#endif
#endif

// ---------------- setup

static tensors load(const char * path, int64_t offset, int64_t rows, int64_t cols) {
    tensors T;
    T.rows = rows, T.cols = cols, T.nb = cols / K;
    if (cols % K) { fprintf(stderr, "FAIL cols %lld is not a multiple of %d\n", (long long) cols, K); exit(2); }
    const int64_t blocks = rows * T.nb, n = rows * cols;
    T.t2.resize(blocks);
    std::ifstream f(path, std::ios::binary);
    f.seekg(offset);
    f.read((char *) T.t2.data(), blocks * sizeof(tq2_block));
    if (!f) { fprintf(stderr, "FAIL short read\n"); exit(2); }
    std::vector<float> w(n);
    dequantize_row_tq2_0(T.t2.data(), w.data(), n);
    T.trits.resize(n);
    T.ds.resize(blocks);
    T.masks.assign(blocks, mask_block{});
    T.row_off.resize(rows);
    std::vector<uint8_t> neg;
    neg.reserve(n);
    for (int64_t b = 0; b < blocks; b++) {
        const float d = ggml_fp16_to_fp32(T.t2[b].d);
        T.ds[b] = d;
        if (b % T.nb == 0) T.row_off[b / T.nb] = (uint32_t) neg.size();
        for (int j = 0; j < K; j++) {
            const float v = w[b * K + j];
            const int t = v > 0 ? 1 : v < 0 ? -1 : 0;
            if (std::fabs(v) != (t ? d : 0.0f)) { fprintf(stderr, "FAIL block %lld holds a value other than 0 or +-d\n", (long long) b); exit(2); }
            T.trits[b * K + j] = (int8_t) t;
            if (t) {
                T.masks[b].m[j / 64] |= 1ULL << (j % 64);
                neg.push_back(t < 0);
            }
        }
    }
    T.nnz = neg.size();
    if (T.nnz >> 32) { fprintf(stderr, "FAIL more non-zeros than a 32-bit offset holds\n"); exit(2); }
    T.signs.assign((neg.size() + 7) / 8 + 8, 0);
    for (size_t i = 0; i < neg.size(); i++) T.signs[i >> 3] |= (uint8_t) (neg[i] << (i & 7));
    T.t1.resize(blocks);
    quantize_row_tq1_0_ref(w.data(), T.t1.data(), n);
    std::vector<float> back(n);
    dequantize_row_tq1_0(T.t1.data(), back.data(), n);
    if (memcmp(back.data(), w.data(), n * sizeof(float))) { fprintf(stderr, "FAIL TQ1_0 does not restore the weights\n"); exit(2); }
    return T;
}

static std::vector<q8k_block> make_y(int64_t nb) {
    std::vector<q8k_block> y(nb);
    std::mt19937 g(12345);
    std::normal_distribution<float> n(0.0f, 30.0f);
    for (auto & b : y) {
        b.d = 1.0f;
        for (int j = 0; j < K; j++) b.qs[j] = (int8_t) std::clamp((int) std::lround(n(g)), -127, 127);
        for (int j = 0; j < K / 16; j++) {
            int s = 0;
            for (int l = 0; l < 16; l++) s += b.qs[j * 16 + l];
            b.bsums[j] = (int16_t) s;
        }
    }
    return y;
}

using dot_fn = float (*)(const tensors &, int64_t, const q8k_block *);
struct kernel { const char * name; dot_fn f; };

static double now() {
    timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + 1e-9 * t.tv_nsec;
}

// each thread does all its passes, so that creating the threads is one cost per measurement, not one per pass
static double run_passes(const tensors & T, dot_fn f, const q8k_block * y, int threads, int passes) {
    std::vector<std::thread> pool;
    std::vector<double> part(threads, 0.0);
    for (int t = 0; t < threads; t++) {
        pool.emplace_back([&, t] {
            const int64_t a = T.rows * t / threads, b = T.rows * (t + 1) / threads;
            double s = 0;
            for (int p = 0; p < passes; p++) {
                for (int64_t r = a; r < b; r++) s += f(T, r, y);
            }
            part[t] = s;
        });
    }
    for (auto & p : pool) p.join();
    double s = 0;
    for (double x : part) s += x;
    return s;
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s FILE OFFSET ROWS COLS check|time [ROUNDS THREADS...]\n", argv[0]); return 2; }
    ggml_cpu_init();
    make_lut();
    const int64_t offset = atoll(argv[2]), rows = atoll(argv[3]), cols = atoll(argv[4]);
    const std::string mode = argv[5];
    const tensors T = load(argv[1], offset, rows, cols);
    const auto y = make_y(T.nb);

    std::vector<kernel> K2 = {{"tq2_ggml", dot_tq2}, {"tq1_ggml", dot_tq1}, {"mask_scalar", dot_mask_scalar}};
#ifdef __AVX2__
    K2.push_back({"mask_avx2_lut", dot_mask_avx2_lut});
#ifdef __BMI2__
    K2.push_back({"mask_avx2_pdep", dot_mask_avx2_pdep});
#endif
#endif

    const double n = (double) rows * cols;
    std::vector<float> distinct(T.ds);
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    const double base = (256.0 * T.masks.size() + (double) T.nnz + 32.0 * rows) / n;
    printf("# %lld x %lld, %.0f weights, zeros %.4f; distinct d %zu; bits per weight: TQ2_0 %.4f, TQ1_0 %.4f, mask %.4f with d per block, %.4f with each distinct d once (mask 1, signs %.4f, row offset %.4f)\n",
           (long long) rows, (long long) cols, n, 1.0 - T.nnz / n, distinct.size(), 8.0 * sizeof(tq2_block) / K, 8.0 * sizeof(tq1_block) / K,
           base + 16.0 / K, base + 16.0 * distinct.size() / n, T.nnz / n, 32.0 * rows / n);

    // correctness: every row, every kernel, against the trits. A single wrong trit moves a row by |q| d out of a sum of
    // about 0.6 * cols * 24 d, about 1e-3 of it; the tolerance allows for float summation order only.
    int bad = 0;
    for (const auto & k : K2) {
        int64_t wrong = 0;
        double worst = 0;
        for (int64_t r = 0; r < rows; r++) {
            const float a = dot_ref(T, r, y.data()), b = k.f(T, r, y.data());
            double scale = 0;
            for (int64_t i = 0; i < T.nb; i++) scale += T.ds[r * T.nb + i];
            scale *= K * 14.0;
            const double e = scale > 0 ? std::fabs((double) a - b) / scale : (a == b ? 0.0 : 1.0);
            worst = std::max(worst, e);
            if (e > 1e-5) wrong++;
        }
        printf("# check %s: %lld of %lld rows differ, worst %.3g\n", k.name, (long long) wrong, (long long) rows, worst);
        if (wrong) bad = 1;
    }
    if (bad) { printf("# FAIL\n"); return 1; }
    printf("# all kernels equal the scalar product\n");
    if (mode != "time") return 0;

    const int rounds = argc > 6 ? atoi(argv[6]) : 7;
    std::vector<int> ths;
    for (int a = 7; a < argc; a++) ths.push_back(atoi(argv[a]));
    if (ths.empty()) ths.push_back(1);
    const int passes = (int) std::ceil(4e8 / n);
    printf("kernel\tthreads\tround\tpasses\tseconds\tG_weights_per_s\tchecksum\n");
    for (int th : ths) {
        for (int r = 0; r < rounds; r++) {
            for (size_t i = 0; i < K2.size(); i++) {
                const kernel & k = K2[(i + r) % K2.size()];  // the order rotates each round
                const double t0 = now();
                const double c = run_passes(T, k.f, y.data(), th, passes);
                const double s = now() - t0;
                printf("%s\t%d\t%d\t%d\t%.6f\t%.4f\t%.6g\n", k.name, th, r, passes, s, passes * n / s / 1e9, c);
            }
        }
    }
    return 0;
}

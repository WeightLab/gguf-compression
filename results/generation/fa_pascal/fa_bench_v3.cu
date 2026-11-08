// Microbenchmark: FP32 flash attention for prompts on Pascal (head 128, F16 K and V, causal by position), against a
// plain reference kernel. Shapes as llama.cpp's prompt batches: nq queries at positions depth..depth+nq-1, nkv = depth + nq keys.
// gguf-compression RESULTS.md section 54. Build: nvcc -O3 -arch=sm_61 -o fa_bench fa_bench.cu
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

constexpr int D = 128;
constexpr int BQ = 64;   // queries per block
constexpr int BK = 16;   // keys per step
constexpr int NT = 128;  // threads
constexpr int KS = BK + 1;  // K row stride in shared memory (padding against bank conflicts)
constexpr int PS = BQ + 4;  // P row stride

// Q: [nq][nh][D] f32. K, V: [nkv][nkvh][D] f16. O: [nq][nh][D] f32.
__global__ void __launch_bounds__(NT, 2) fa_tile(const float * __restrict__ Q, const half * __restrict__ K, const half * __restrict__ V,
        float * __restrict__ O, int nq, int nh, int nkvh, int nkv, int depth, float scale) {
    __shared__ __align__(16) float QsT[D][BQ];      // 32 KiB, Q transposed and scaled
    __shared__ __align__(16) float KV[D * KS];      // 8.5 KiB: K transposed [D][KS], then V [BK][D]
    __shared__ __align__(16) float PT[BK][PS];      // 4.25 KiB, probabilities transposed

    const int t = threadIdx.x;
    const int h = blockIdx.y;
    const int hk = h / (nh / nkvh);
    const int q0 = blockIdx.x * BQ;

    // load Q: each thread reads float4 along D
    for (int i = t; i < BQ * D / 4; i += NT) {
        const int q = i / (D / 4), d4 = (i % (D / 4)) * 4;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + q < nq) v = *(const float4 *) &Q[((size_t) (q0 + q) * nh + h) * D + d4];
        QsT[d4 + 0][q] = v.x * scale; QsT[d4 + 1][q] = v.y * scale; QsT[d4 + 2][q] = v.z * scale; QsT[d4 + 3][q] = v.w * scale;
    }

    const int tq = t / 8;          // rows 4*tq .. 4*tq+3
    const int tk = t % 8;          // keys 2*tk, 2*tk+1 in a step; output columns tk*4 + 32*j
    float o[4][16];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int c = 0; c < 16; c++) o[r][c] = 0.f;
    float m[4], l[4];
#pragma unroll
    for (int r = 0; r < 4; r++) { m[r] = -INFINITY; l[r] = 0.f; }

    // 16 keys of K or V in registers: 2 x 8 halves per thread, rows of 256 bytes read by 16 threads
    auto load_kv = [&](const half * __restrict__ X, int k0, uint4 * r) {
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int idx = t + u * NT, k = idx / 16, d8 = (idx % 16) * 8;
            r[u] = make_uint4(0, 0, 0, 0);
            if (k0 + k < nkv) r[u] = __ldg((const uint4 *) &X[((size_t) (k0 + k) * nkvh + hk) * D + d8]);
        }
    };
    // keys this block can see: up to the last query's position
    const int kend = min(nkv, depth + min(q0 + BQ, nq));
    uint4 kr[2], vr[2];
    load_kv(K, 0, kr);
    for (int k0 = 0; k0 < kend; k0 += BK) {
        __syncthreads();
        // K step, transposed into KV[d*KS + k]
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int idx = t + u * NT, k = idx / 16, d8 = (idx % 16) * 8;
            const half2 * h2 = (const half2 *) &kr[u];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 f = __half22float2(h2[j]);
                KV[(d8 + 2 * j) * KS + k] = f.x; KV[(d8 + 2 * j + 1) * KS + k] = f.y;
            }
        }
        __syncthreads();
        load_kv(V, k0, vr);
        float s[4][2];
#pragma unroll
        for (int r = 0; r < 4; r++) { s[r][0] = 0.f; s[r][1] = 0.f; }
#pragma unroll 8
        for (int d = 0; d < D; d++) {
            const float4 qv = *(const float4 *) &QsT[d][4 * tq];
            const float2 kv = make_float2(KV[d * KS + 2 * tk], KV[d * KS + 2 * tk + 1]);
            s[0][0] = fmaf(qv.x, kv.x, s[0][0]); s[0][1] = fmaf(qv.x, kv.y, s[0][1]);
            s[1][0] = fmaf(qv.y, kv.x, s[1][0]); s[1][1] = fmaf(qv.y, kv.y, s[1][1]);
            s[2][0] = fmaf(qv.z, kv.x, s[2][0]); s[2][1] = fmaf(qv.z, kv.y, s[2][1]);
            s[3][0] = fmaf(qv.w, kv.x, s[3][0]); s[3][1] = fmaf(qv.w, kv.y, s[3][1]);
        }
        // causal mask by position, online softmax per row over the 8 lanes that share it
        float alpha[4];
#pragma unroll
        for (int r = 0; r < 4; r++) {
            const int qpos = depth + q0 + 4 * tq + r;
#pragma unroll
            for (int c = 0; c < 2; c++) {
                const int kpos = k0 + 2 * tk + c;
                if (kpos > qpos || kpos >= nkv) s[r][c] = -INFINITY;
            }
            float mx = fmaxf(s[r][0], s[r][1]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
            const float mn = fmaxf(m[r], mx);
            alpha[r] = mn == -INFINITY ? 1.f : __expf(m[r] - mn);
            const float p0 = mn == -INFINITY ? 0.f : __expf(s[r][0] - mn);
            const float p1 = mn == -INFINITY ? 0.f : __expf(s[r][1] - mn);
            float ps = p0 + p1;
            ps += __shfl_xor_sync(0xffffffff, ps, 1);
            ps += __shfl_xor_sync(0xffffffff, ps, 2);
            ps += __shfl_xor_sync(0xffffffff, ps, 4);
            l[r] = l[r] * alpha[r] + ps;
            m[r] = mn;
            s[r][0] = p0; s[r][1] = p1;
        }
        __syncthreads();  // everyone done reading K
        // P transposed, V step as [k][d]
#pragma unroll
        for (int r = 0; r < 4; r++) { PT[2 * tk][4 * tq + r] = s[r][0]; PT[2 * tk + 1][4 * tq + r] = s[r][1]; }
#pragma unroll
        for (int u = 0; u < 2; u++) {
            const int idx = t + u * NT, k = idx / 16, d8 = (idx % 16) * 8;
            const half2 * h2 = (const half2 *) &vr[u];
            const float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]), f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
            *(float4 *) &KV[k * D + d8] = make_float4(f0.x, f0.y, f1.x, f1.y);
            *(float4 *) &KV[k * D + d8 + 4] = make_float4(f2.x, f2.y, f3.x, f3.y);
        }
#pragma unroll
        for (int r = 0; r < 4; r++)
#pragma unroll
            for (int c = 0; c < 16; c++) o[r][c] *= alpha[r];
        __syncthreads();
        if (k0 + BK < kend) load_kv(K, k0 + BK, kr);  // next step's K, while this step's P x V runs
#pragma unroll 4
        for (int k = 0; k < BK; k++) {
            const float4 pv = *(const float4 *) &PT[k][4 * tq];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 v = *(const float4 *) &KV[k * D + tk * 4 + 32 * j];
                o[0][4*j+0] = fmaf(pv.x, v.x, o[0][4*j+0]); o[0][4*j+1] = fmaf(pv.x, v.y, o[0][4*j+1]); o[0][4*j+2] = fmaf(pv.x, v.z, o[0][4*j+2]); o[0][4*j+3] = fmaf(pv.x, v.w, o[0][4*j+3]);
                o[1][4*j+0] = fmaf(pv.y, v.x, o[1][4*j+0]); o[1][4*j+1] = fmaf(pv.y, v.y, o[1][4*j+1]); o[1][4*j+2] = fmaf(pv.y, v.z, o[1][4*j+2]); o[1][4*j+3] = fmaf(pv.y, v.w, o[1][4*j+3]);
                o[2][4*j+0] = fmaf(pv.z, v.x, o[2][4*j+0]); o[2][4*j+1] = fmaf(pv.z, v.y, o[2][4*j+1]); o[2][4*j+2] = fmaf(pv.z, v.z, o[2][4*j+2]); o[2][4*j+3] = fmaf(pv.z, v.w, o[2][4*j+3]);
                o[3][4*j+0] = fmaf(pv.w, v.x, o[3][4*j+0]); o[3][4*j+1] = fmaf(pv.w, v.y, o[3][4*j+1]); o[3][4*j+2] = fmaf(pv.w, v.z, o[3][4*j+2]); o[3][4*j+3] = fmaf(pv.w, v.w, o[3][4*j+3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const int q = q0 + 4 * tq + r;
        if (q >= nq) continue;
        const float inv = 1.f / l[r];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            float4 v = make_float4(o[r][4*j] * inv, o[r][4*j+1] * inv, o[r][4*j+2] * inv, o[r][4*j+3] * inv);
            *(float4 *) &O[((size_t) q * nh + h) * D + tk * 4 + 32 * j] = v;
        }
    }
}

// reference: one thread per (query, head), two passes, FP32
__global__ void fa_ref(const float * Q, const half * K, const half * V, float * O, int nq, int nh, int nkvh, int nkv, int depth, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nq * nh) return;
    const int q = i / nh, h = i % nh, hk = h / (nh / nkvh);
    const float * qp = Q + ((size_t) q * nh + h) * D;
    const int last = min(nkv - 1, depth + q);
    float mx = -INFINITY;
    for (int k = 0; k <= last; k++) {
        const half * kp = K + ((size_t) k * nkvh + hk) * D;
        float s = 0.f;
        for (int d = 0; d < D; d++) s += qp[d] * scale * __half2float(kp[d]);
        mx = fmaxf(mx, s);
    }
    float acc[D];
    for (int d = 0; d < D; d++) acc[d] = 0.f;
    float l = 0.f;
    for (int k = 0; k <= last; k++) {
        const half * kp = K + ((size_t) k * nkvh + hk) * D;
        const half * vp = V + ((size_t) k * nkvh + hk) * D;
        float s = 0.f;
        for (int d = 0; d < D; d++) s += qp[d] * scale * __half2float(kp[d]);
        const float p = expf(s - mx);
        l += p;
        for (int d = 0; d < D; d++) acc[d] += p * __half2float(vp[d]);
    }
    for (int d = 0; d < D; d++) O[((size_t) q * nh + h) * D + d] = acc[d] / l;
}

int main(int argc, char ** argv) {
    const int nq = argc > 1 ? atoi(argv[1]) : 512, depth = argc > 2 ? atoi(argv[2]) : 4096;
    const int nh = argc > 3 ? atoi(argv[3]) : 12, nkvh = argc > 4 ? atoi(argv[4]) : 2;
    const int reps = argc > 5 ? atoi(argv[5]) : 20;
    const int mutant = argc > 6 ? atoi(argv[6]) : 0;  // 1: the kernel sees one key step fewer
    const int nkv = depth + nq;
    const float scale = 1.f / sqrtf((float) D);
    std::vector<float> hq((size_t) nq * nh * D);
    std::vector<half> hk((size_t) nkv * nkvh * D), hv(hk.size());
    srand(1);
    auto rnd = [] { return (float) rand() / RAND_MAX * 2.f - 1.f; };
    for (auto & x : hq) x = rnd() * 2.f;
    for (auto & x : hk) x = __float2half(rnd() * 2.f);
    for (auto & x : hv) x = __float2half(rnd());
    float *dq, *dout, *dref; half *dk, *dv;
    CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dout, hq.size() * 4)); CK(cudaMalloc(&dref, hq.size() * 4));
    CK(cudaMalloc(&dk, hk.size() * 2)); CK(cudaMalloc(&dv, hv.size() * 2));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice));
    const dim3 grid((nq + BQ - 1) / BQ, nh);
    const int nkv_k = mutant ? nkv - BK : nkv;
    fa_tile<<<grid, NT>>>(dq, dk, dv, dout, nq, nh, nkvh, nkv_k, depth, scale);
    CK(cudaGetLastError());
    fa_ref<<<(nq * nh + 127) / 128, 128>>>(dq, dk, dv, dref, nq, nh, nkvh, nkv, depth, scale);
    CK(cudaDeviceSynchronize());
    std::vector<float> a(hq.size()), b(hq.size());
    CK(cudaMemcpy(a.data(), dout, a.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), dref, b.size() * 4, cudaMemcpyDeviceToHost));
    double maxerr = 0, maxref = 0;
    for (size_t i = 0; i < a.size(); i++) { maxerr = std::max(maxerr, (double) fabsf(a[i] - b[i])); maxref = std::max(maxref, (double) fabsf(b[i])); }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    std::vector<float> ms;
    for (int r = 0; r < reps; r++) {
        cudaEventRecord(e0);
        fa_tile<<<grid, NT>>>(dq, dk, dv, dout, nq, nh, nkvh, nkv_k, depth, scale);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float x; cudaEventElapsedTime(&x, e0, e1); ms.push_back(x);
    }
    std::sort(ms.begin(), ms.end());
    const double med = ms[ms.size() / 2];
    double pairs = 0;  // useful query-key pairs
    for (int q = 0; q < nq; q++) pairs += std::min(nkv, depth + q + 1);
    const double flop = pairs * nh * D * 4.0;
    int regs = 0; cudaFuncAttributes fa; if (cudaFuncGetAttributes(&fa, fa_tile) == cudaSuccess) regs = fa.numRegs;
    int bps = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fa_tile, NT, 0);
    printf("nq %d depth %d nh %d nkvh %d mutant %d: max abs err %.3e (max |ref| %.3f), median %.4f ms, min %.4f, %.3f TFLOP/s useful, regs %d, local %zu B, blocks/SM %d\n",
           nq, depth, nh, nkvh, mutant, maxerr, maxref, med, ms[0], flop / med / 1e9, regs, fa.localSizeBytes, bps);
    return 0;
}

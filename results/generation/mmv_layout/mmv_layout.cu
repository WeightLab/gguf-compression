// PREDICTIONS BH1-BH3. BF16 matrix x F32 vector, three memory layouts (RESULTS.md section 63):
//   a: mmv_bf16's scheme (idx8-kernels.inc): a thread per block of 64 consecutive weights, partial sums in shared memory;
//   b: the same scheme over weights interleaved in 8-byte units across each group of 32 blocks (a warp's load is contiguous);
//   c: a warp per row, lanes striding the row 4 weights at a time, shuffle reduction (the shape of llama.cpp's product).
// Checked against a double-precision host product. nvcc -O3 -arch=sm_61 mmv_layout.cu -o mmv_layout; ./mmv_layout [mutant]
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <numeric>
#include <vector>
#include <cuda_runtime.h>

typedef long long i64;
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)

__global__ void mmv_a(const unsigned short* __restrict__ w, i64 n_blocks, int in_features, const float* __restrict__ xin, float* __restrict__ out,
                      int n_tiles, int mutant) {
    extern __shared__ float s_part[];
    const int T = blockDim.x, tid = threadIdx.x, bpr = in_features >> 6, rows = T / bpr;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        __syncthreads();
        const i64 lb = (i64)tile * T + tid;
        float acc = 0.f;
        if (lb < n_blocks && !(mutant && lb == 0)) {
            const unsigned short* wb = w + lb * 64;
            const float* x = xin + (lb * 64) % in_features;
            float acc2 = 0.f;
            #pragma unroll 2
            for (int k = 0; k < 64; k += 4) {
                const uint2 wv = *(const uint2*)(wb + k);
                const float4 xs = *(const float4*)(x + k);
                acc  = fmaf(__uint_as_float(wv.x << 16), xs.x, acc);
                acc2 = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), xs.y, acc2);
                acc  = fmaf(__uint_as_float(wv.y << 16), xs.z, acc);
                acc2 = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), xs.w, acc2);
            }
            acc += acc2;
        }
        s_part[tid] = acc;
        __syncthreads();
        const i64 rr = (i64)tile * rows + tid;
        if (tid < rows && rr * bpr < n_blocks) {
            float y = 0.f;
            for (int j = 0; j < bpr; ++j) y += s_part[tid * bpr + j];
            out[rr] = y;
        }
    }
}

// weights as uint2 units: unit u (0..15) of block b sits at group(b) * 512 + u * 32 + b % 32
__global__ void mmv_b(const uint2* __restrict__ w, i64 n_blocks, int in_features, const float* __restrict__ xin, float* __restrict__ out, int n_tiles) {
    extern __shared__ float s_part[];
    const int T = blockDim.x, tid = threadIdx.x, bpr = in_features >> 6, rows = T / bpr;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        __syncthreads();
        const i64 lb = (i64)tile * T + tid;
        float acc = 0.f;
        if (lb < n_blocks) {
            const uint2* wb = w + (lb >> 5) * 512 + (lb & 31);
            const float* x = xin + (lb * 64) % in_features;
            float acc2 = 0.f;
            #pragma unroll 2
            for (int u = 0; u < 16; ++u) {
                const uint2 wv = wb[u * 32];
                const float4 xs = *(const float4*)(x + 4 * u);
                acc  = fmaf(__uint_as_float(wv.x << 16), xs.x, acc);
                acc2 = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), xs.y, acc2);
                acc  = fmaf(__uint_as_float(wv.y << 16), xs.z, acc);
                acc2 = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), xs.w, acc2);
            }
            acc += acc2;
        }
        s_part[tid] = acc;
        __syncthreads();
        const i64 rr = (i64)tile * rows + tid;
        if (tid < rows && rr * bpr < n_blocks) {
            float y = 0.f;
            for (int j = 0; j < bpr; ++j) y += s_part[tid * bpr + j];
            out[rr] = y;
        }
    }
}

__global__ void mmv_c(const unsigned short* __restrict__ w, int out_features, int in_features, const float* __restrict__ xin, float* __restrict__ out) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= out_features) return;
    const unsigned short* wr = w + (i64)row * in_features;
    float acc = 0.f, acc2 = 0.f;
    for (int i = lane * 4; i < in_features; i += 128) {
        const uint2 wv = *(const uint2*)(wr + i);
        const float4 xs = *(const float4*)(xin + i);
        acc  = fmaf(__uint_as_float(wv.x << 16), xs.x, acc);
        acc2 = fmaf(__uint_as_float(wv.x & 0xFFFF0000u), xs.y, acc2);
        acc  = fmaf(__uint_as_float(wv.y << 16), xs.z, acc);
        acc2 = fmaf(__uint_as_float(wv.y & 0xFFFF0000u), xs.w, acc2);
    }
    acc += acc2;
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) out[row] = acc;
}

static float bf2f(unsigned short v) { unsigned u = (unsigned) v << 16; float f; memcpy(&f, &u, 4); return f; }

int main(int argc, char** argv) {
    const int mutant = argc > 1 && atoi(argv[1]) != 0;
    const int shapes[][2] = {{2048, 6144}, {6144, 2048}, {2048, 151936}, {1024, 3072}, {1536, 8960}};
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("device %s, %d SMs%s\n", prop.name, sms, mutant ? ", MUTANT (a skips block 0)" : "");
    srand(12345);
    for (auto& s : shapes) {
        const int in = s[0], outf = s[1];
        const i64 n = (i64)in * outf, nb = n / 64;
        std::vector<unsigned short> w(n), wi(n);
        std::vector<float> x(in);
        for (i64 i = 0; i < n; i++) { float f = ((rand() & 0xFFFF) / 65536.f - 0.5f) * 0.1f; unsigned u; memcpy(&u, &f, 4); w[i] = (unsigned short)(u >> 16); }
        for (int i = 0; i < in; i++) x[i] = (rand() & 0xFFFF) / 65536.f - 0.5f;
        // interleave: uint2 unit u of block b -> (b / 32) * 512 + u * 32 + b % 32 (in uint2 units of 4 weights)
        for (i64 b = 0; b < nb; b++)
            for (int u = 0; u < 16; u++) memcpy(&wi[((b >> 5) * 512 + u * 32 + (b & 31)) * 4], &w[b * 64 + u * 4], 8);
        std::vector<double> ref(outf, 0.0);
        for (int r = 0; r < outf; r++) { double a = 0; for (int c = 0; c < in; c++) a += (double) bf2f(w[(i64)r * in + c]) * x[c]; ref[r] = a; }
        unsigned short *dw, *dwi; float *dx, *dy;
        CK(cudaMalloc(&dw, n * 2)); CK(cudaMalloc(&dwi, n * 2)); CK(cudaMalloc(&dx, in * 4)); CK(cudaMalloc(&dy, outf * 4));
        CK(cudaMemcpy(dw, w.data(), n * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dwi, wi.data(), n * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dx, x.data(), in * 4, cudaMemcpyHostToDevice));
        const int bpr = in / 64, base = std::lcm(bpr, 32), T = base * std::max(1, 32 / base);
        const int rows = T / bpr, n_tiles = (int)((outf + rows - 1) / rows), grid = std::min(std::max(1, 768 * sms / T), n_tiles);
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        const int REPS = 200;
        double gbs[3]; double err[3];
        for (int v = 0; v < 3; v++) {
            auto launch = [&]() {
                if (v == 0) mmv_a<<<grid, T, T * 4>>>(dw, nb, in, dx, dy, n_tiles, mutant);
                else if (v == 1) mmv_b<<<grid, T, T * 4>>>((const uint2*) dwi, nb, in, dx, dy, n_tiles);
                else mmv_c<<<(outf + 7) / 8, 256>>>(dw, outf, in, dx, dy);
            };
            CK(cudaMemset(dy, 0, outf * 4));
            launch(); CK(cudaDeviceSynchronize());
            std::vector<float> y(outf);
            CK(cudaMemcpy(y.data(), dy, outf * 4, cudaMemcpyDeviceToHost));
            double e = 0, m = 0;
            for (int r = 0; r < outf; r++) { e = std::max(e, fabs(y[r] - ref[r])); m = std::max(m, fabs(ref[r])); }
            err[v] = e / m;
            for (int i = 0; i < 10; i++) launch();
            cudaEventRecord(e0);
            for (int i = 0; i < REPS; i++) launch();
            cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            gbs[v] = n * 2.0 / (ms / REPS * 1e-3) / 1e9;
        }
        printf("in %5d out %6d (T %d grid %d): a %.1f GB/s err %.2e | b %.1f GB/s err %.2e | c %.1f GB/s err %.2e | b/a %.3f c/a %.3f b/c %.3f\n",
               in, outf, T, grid, gbs[0], err[0], gbs[1], err[1], gbs[2], err[2], gbs[1] / gbs[0], gbs[2] / gbs[0], gbs[1] / gbs[2]);
        cudaFree(dw); cudaFree(dwi); cudaFree(dx); cudaFree(dy);
    }
    return 0;
}

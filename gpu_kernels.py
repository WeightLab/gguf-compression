"""Kernels of the GPU decoder for GQZ2 containers (gguf_pack.py), one source for OpenCL C (Intel, AMD,
NVIDIA, pocl) and CUDA/HIP (cupy). One work-item per index block, per raw value or per quantization block;
no shared memory, no subgroup operations, so the source does not depend on the device's warp size.

- idx_starts: block start bits from the index as written (superblock offset + lengths before the block in
  its superblock; idx8 field with escapes, or fixed width).
- decode: Huffman decode of each block from its start: a window table for codes up to LUT_BITS bits,
  canonical decode (first code and rank per length) for longer ones.
- map_values: FP16 field symbols (ranks in the field's value table) to their 16-bit patterns;
- unpack_fixed: values of w bits, MSB first (raw fields).
- repack_*: one quantization block's fields into its GGUF bytes, as kquants.pack_* (ggml's layouts).
Fields arrive as one value per element: q and 6/8-bit fields as uchar, FP16 fields as their 16-bit
patterns (ushort); TQ2_0's q as 5-trit groups (uchar).
"""

LUT_BITS = 12

SRC = r"""
#ifdef __OPENCL_VERSION__
#define KERNEL __kernel
#define G __global
#define GID ((ulong)get_global_id(0))
#define DEV static inline
#else
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
#define KERNEL extern "C" __global__
#define G
#define GID ((ulong)blockIdx.x * blockDim.x + threadIdx.x)
#define DEV __device__ static inline
#endif

#define SUPER 32

/* L bits (L <= 25) of a big-endian bit string starting at bit pos; buffers are padded with 8 bytes. */
DEV uint peek(G const uchar* s, ulong pos, uint L) {
    ulong j = pos >> 3;
    ulong v = ((ulong)s[j] << 32) | ((ulong)s[j + 1] << 24) | ((ulong)s[j + 2] << 16) | ((ulong)s[j + 3] << 8)
              | (ulong)s[j + 4];
    return (uint)((v >> (40 - (uint)(pos & 7) - L)) & ((1u << L) - 1u));
}

DEV uint block_len(uint form, uint mn, G const uchar* fields, uint w, G const uint* esc, uint nesc, ulong j) {
    if (form == 1) return mn + peek(fields, j * w, w);
    uint f = fields[j];
    if (f != 255) return mn + f;
    uint lo = 0, hi = nesc; /* escapes sorted by block: (block, length) pairs */
    while (lo < hi) {
        uint mid = (lo + hi) >> 1;
        if ((ulong)esc[2 * mid] < j) lo = mid + 1; else hi = mid;
    }
    return esc[2 * lo + 1];
}

/* nb indexed blocks; with has_tail, a short last block nb starts at tail (its own u32 in the container). */
KERNEL void idx_starts(uint form, uint mn, G const uchar* fields, uint w, G const uint* esc, uint nesc,
                       G const uint* so, ulong nb, uint has_tail, uint tail, G ulong* starts) {
    ulong b = GID;
    if (has_tail && b == nb) { starts[b] = tail; return; }
    if (b >= nb) return;
    ulong sb = b / SUPER;
    ulong s = so[sb];
    for (ulong j = sb * SUPER; j < b; j++) s += block_len(form, mn, fields, w, esc, nesc, j);
    starts[b] = s;
}

/* lut: (symbol << 5) | length for every LUT_BITS-bit window whose code has at most lut_bits bits, else 0;
   first/rank/count: per length 1..24, the canonical first code, the rank of its first symbol, the count;
   sorted: symbols in canonical order. */
KERNEL void decode(G const uchar* stream, G const ulong* starts, ulong nb, uint B, ulong n, uint lut_bits,
                   G const uint* lut, uint maxl, G const uint* first, G const uint* rank, G const uint* count,
                   G const ushort* sorted, G ushort* out) {
    ulong b = GID;
    if (b >= nb) return;
    ulong pos = starts[b];
    ulong o = b * B;
    ulong e = o + B < n ? o + B : n;
    for (; o < e; o++) {
        uint t = lut[peek(stream, pos, lut_bits)];
        uint l = t & 31u, sym;
        if (l) {
            sym = t >> 5;
        } else {
            sym = 0xFFFFu;
            for (l = lut_bits + 1; l <= maxl; l++) {
                uint c = peek(stream, pos, l);
                if (c >= first[l] && c - first[l] < count[l]) { sym = sorted[rank[l] + c - first[l]]; break; }
            }
        }
        out[o] = (ushort)sym;
        pos += l;
    }
}

KERNEL void map_values(G const ushort* idx, G const ushort* vals, ulong n, G ushort* out) {
    ulong i = GID;
    if (i < n) out[i] = vals[idx[i]];
}

KERNEL void unpack_fixed(G const uchar* buf, uint w, ulong n, G ushort* out) {
    ulong i = GID;
    if (i < n) out[i] = (ushort)peek(buf, i * w, w);
}

DEV void put16(G uchar* o, ushort v) { o[0] = (uchar)(v & 255); o[1] = (uchar)(v >> 8); }

KERNEL void repack_q8_0(G const ushort* q, G const ushort* d, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k >= nblk) return;
    G uchar* o = out + k * 34;
    put16(o, d[k]);
    for (int i = 0; i < 32; i++) o[2 + i] = (uchar)(q[k * 32 + i] ^ 0x80);
}

KERNEL void repack_q6_k(G const ushort* q, G const ushort* scales, G const ushort* d, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k >= nblk) return;
    G const ushort* x = q + k * 256;
    G uchar* o = out + k * 210;
    for (int h = 0; h < 2; h++)
        for (int i = 0; i < 32; i++) {
            uint q0 = x[128 * h + i], q1 = x[128 * h + 32 + i], q2 = x[128 * h + 64 + i], q3 = x[128 * h + 96 + i];
            o[64 * h + i] = (uchar)((q0 & 15) | ((q2 & 15) << 4));
            o[64 * h + 32 + i] = (uchar)((q1 & 15) | ((q3 & 15) << 4));
            o[128 + 32 * h + i] = (uchar)((q0 >> 4) | ((q1 >> 4) << 2) | ((q2 >> 4) << 4) | ((q3 >> 4) << 6));
        }
    for (int i = 0; i < 16; i++) o[192 + i] = (uchar)scales[k * 16 + i];
    put16(o + 208, d[k]);
}

DEV void scales_mins_k4(G uchar* o, G const ushort* sc, G const ushort* mn) {
    for (int i = 0; i < 4; i++) {
        o[i] = (uchar)((sc[i] & 63) | ((sc[4 + i] >> 4) << 6));
        o[4 + i] = (uchar)((mn[i] & 63) | ((mn[4 + i] >> 4) << 6));
        o[8 + i] = (uchar)((sc[4 + i] & 15) | ((mn[4 + i] & 15) << 4));
    }
}

KERNEL void repack_q4_k(G const ushort* q, G const ushort* scales, G const ushort* mins, G const ushort* d,
                        G const ushort* dmin, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k >= nblk) return;
    G const ushort* x = q + k * 256;
    G uchar* o = out + k * 144;
    put16(o, d[k]);
    put16(o + 2, dmin[k]);
    scales_mins_k4(o + 4, scales + k * 8, mins + k * 8);
    for (int c = 0; c < 4; c++)
        for (int i = 0; i < 32; i++) o[16 + 32 * c + i] = (uchar)(x[64 * c + i] | (x[64 * c + 32 + i] << 4));
}

KERNEL void repack_q5_k(G const ushort* q, G const ushort* scales, G const ushort* mins, G const ushort* d,
                        G const ushort* dmin, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k >= nblk) return;
    G const ushort* x = q + k * 256;
    G uchar* o = out + k * 176;
    put16(o, d[k]);
    put16(o + 2, dmin[k]);
    scales_mins_k4(o + 4, scales + k * 8, mins + k * 8);
    for (int i = 0; i < 32; i++) {
        uint h = 0;
        for (int c = 0; c < 4; c++) {
            uint lo = x[64 * c + i], hi = x[64 * c + 32 + i];
            o[48 + 32 * c + i] = (uchar)((lo & 15) | ((hi & 15) << 4));
            h |= ((lo >> 4) << (2 * c)) | ((hi >> 4) << (2 * c + 1));
        }
        o[16 + i] = (uchar)h;
    }
}

KERNEL void repack_iq4_xs(G const ushort* q, G const ushort* scales, G const ushort* d, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k >= nblk) return;
    G const ushort* x = q + k * 256;
    G const ushort* sc = scales + k * 8;
    G uchar* o = out + k * 136;
    put16(o, d[k]);
    uint sh = 0;
    for (int ib = 0; ib < 8; ib++) sh |= (uint)(sc[ib] >> 4) << (2 * ib);
    put16(o + 2, (ushort)sh);
    for (int j = 0; j < 4; j++) o[4 + j] = (uchar)((sc[2 * j] & 15) | ((sc[2 * j + 1] & 15) << 4));
    for (int ib = 0; ib < 8; ib++)
        for (int i = 0; i < 16; i++) o[8 + 16 * ib + i] = (uchar)(x[32 * ib + i] | (x[32 * ib + 16 + i] << 4));
}

/* q: 5-trit groups of the whole tensor (first trit lowest); weight g is digit g % 5 of group g / 5. */
DEV uint trit(G const ushort* groups, ulong g) {
    uint v = groups[g / 5];
    for (uint r = (uint)(g % 5); r; r--) v /= 3;
    return v % 3;
}

KERNEL void repack_tq2_0(G const ushort* groups, G const ushort* d, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k >= nblk) return;
    G uchar* o = out + k * 66;
    ulong base = k * 256;
    for (int j = 0; j < 2; j++)
        for (int m = 0; m < 32; m++) {
            uint v = 0;
            for (int l = 0; l < 4; l++) v |= trit(groups, base + 128 * j + 32 * l + m) << (2 * l);
            o[32 * j + m] = (uchar)v;
        }
    put16(o + 64, d[k]);
}
"""

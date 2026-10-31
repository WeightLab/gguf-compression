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
Kernels v2 (2026-10-30, PREDICTIONS.md "kernels v2"), same inputs and outputs:
- decode2: the stream read as aligned big-endian 32-bit words into a 64-bit bit buffer; a work-group's 64
  blocks of output staged in local memory (B <= MAX_B2) and written out coalesced;
- repack2_*: one work-item per output byte group of a quantization block, so neighbouring work-items read
  neighbouring values; TQ2_0's trits from a 243 x 5 digit table.
Kernels v3 (2026-10-31, PREDICTIONS.md "decode3"): decode3 stages chunks of CH symbols per block, so a
work-group needs WG * CH ushort of local memory for any B; the other v3 kernels are v2's.
v1-v3 use no subgroup operations; v2 uses local memory and a work-group barrier (work-groups of WG).
Fields arrive as one value per element: q and 6/8-bit fields as uchar, FP16 fields as their 16-bit
patterns (ushort); TQ2_0's q as 5-trit groups (uchar).
"""

LUT_BITS = 12
WG = 64  # work-group size of every launch (gpu_decode.py)
MAX_B2 = 256  # largest index block decode2 stages in local memory

SRC = r"""
#ifdef __OPENCL_VERSION__
#define KERNEL __kernel
#define G __global
#define GID ((ulong)get_global_id(0))
#define DEV static inline
#define LOCAL __local
#define BARRIER() barrier(CLK_LOCAL_MEM_FENCE)
#define LID ((uint)get_local_id(0))
#define GRP ((ulong)get_group_id(0))
#define RESTRICT restrict
#else
typedef unsigned char uchar;
typedef unsigned short ushort;
typedef unsigned int uint;
typedef unsigned long long ulong;
#define KERNEL extern "C" __global__
#define G
#define GID ((ulong)blockIdx.x * blockDim.x + threadIdx.x)
#define DEV __device__ static inline
#define LOCAL __shared__
#define BARRIER() __syncthreads()
#define LID ((uint)threadIdx.x)
#define GRP ((ulong)blockIdx.x)
#define RESTRICT __restrict__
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

/* nb indexed blocks; with has_tail, a short last block nb starts at tail (its own u32 or u64 in the
   container); so: the superblock offsets, widened to u64 on the host. */
KERNEL void idx_starts(uint form, uint mn, G const uchar* fields, uint w, G const uint* esc, uint nesc,
                       G const ulong* so, ulong nb, uint has_tail, ulong tail, G ulong* starts) {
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

/* ---------------- v2 ---------------- */
#define WG 64
#define MAX_B2 256

DEV uint bswap32(uint x) { return (x >> 24) | ((x >> 8) & 0xFF00u) | ((x << 8) & 0xFF0000u) | (x << 24); }

/* words: the stream as little-endian uint32 of its bytes (padded); a block starts at bit pos. */
KERNEL void decode2(G const uint* RESTRICT words, G const ulong* RESTRICT starts, ulong nb, uint B, ulong n,
                    uint lut_bits, G const uint* RESTRICT lut, uint maxl, G const uint* RESTRICT first,
                    G const uint* RESTRICT rank, G const uint* RESTRICT count, G const ushort* RESTRICT sorted,
                    G ushort* out) {
    LOCAL ushort tile[WG * MAX_B2];
    ulong b0 = GRP * WG;
    ulong b = b0 + LID;
    if (b < nb) {
        ulong pos = starts[b];
        ulong w = pos >> 5;
        ulong buf = ((ulong)bswap32(words[w]) << 32) | (ulong)bswap32(words[w + 1]);
        uint skip = (uint)(pos & 31);
        buf <<= skip;
        uint avail = 64 - skip;
        w += 2;
        ulong o = b * B;
        ulong e = o + B < n ? o + B : n;
        uint t0 = LID * B;
        for (uint k = 0; o + k < e; k++) {
            if (avail < 32) {
                buf |= (ulong)bswap32(words[w]) << (32 - avail);
                avail += 32;
                w++;
            }
            uint t = lut[(uint)(buf >> (64 - lut_bits))];
            uint l = t & 31u, sym;
            if (l) {
                sym = t >> 5;
            } else {
                sym = 0xFFFFu;
                for (l = lut_bits + 1; l <= maxl; l++) {
                    uint c = (uint)(buf >> (64 - l));
                    if (c >= first[l] && c - first[l] < count[l]) { sym = sorted[rank[l] + c - first[l]]; break; }
                }
            }
            tile[t0 + k] = (ushort)sym;
            buf <<= l;
            avail -= l;
        }
    }
    BARRIER();
    ulong base = b0 * B;
    ulong total = (nb - b0 < WG ? nb - b0 : WG) * (ulong)B;
    if (base + total > n) total = n - base;
    for (ulong i = LID; i < total; i += WG) out[base + i] = tile[i];
}

/* repack v2: one work-item per (block, position); the block's header bytes by position 0. */
KERNEL void repack2_q8_0(G const ushort* RESTRICT q, G const ushort* RESTRICT d, ulong nblk, G uchar* out) {
    ulong g = GID;
    if (g >= nblk * 32) return;
    ulong k = g >> 5;
    uint i = (uint)(g & 31);
    G uchar* o = out + k * 34;
    if (i == 0) put16(o, d[k]);
    o[2 + i] = (uchar)(q[g] ^ 0x80);
}

KERNEL void repack2_q6_k(G const ushort* RESTRICT q, G const ushort* RESTRICT scales, G const ushort* RESTRICT d,
                         ulong nblk, G uchar* out) {
    ulong g = GID;
    if (g >= nblk * 64) return;
    ulong k = g >> 6;
    uint h = (uint)((g >> 5) & 1), i = (uint)(g & 31);
    G const ushort* x = q + k * 256 + 128 * h;
    G uchar* o = out + k * 210;
    uint q0 = x[i], q1 = x[32 + i], q2 = x[64 + i], q3 = x[96 + i];
    o[64 * h + i] = (uchar)((q0 & 15) | ((q2 & 15) << 4));
    o[64 * h + 32 + i] = (uchar)((q1 & 15) | ((q3 & 15) << 4));
    o[128 + 32 * h + i] = (uchar)((q0 >> 4) | ((q1 >> 4) << 2) | ((q2 >> 4) << 4) | ((q3 >> 4) << 6));
    if (h == 0 && i < 16) o[192 + i] = (uchar)scales[k * 16 + i];
    if (h == 0 && i == 0) put16(o + 208, d[k]);
}

KERNEL void repack2_q4_k(G const ushort* RESTRICT q, G const ushort* RESTRICT scales, G const ushort* RESTRICT mins,
                         G const ushort* RESTRICT d, G const ushort* RESTRICT dmin, ulong nblk, G uchar* out) {
    ulong g = GID;
    if (g >= nblk * 128) return;
    ulong k = g >> 7;
    uint c = (uint)((g >> 5) & 3), i = (uint)(g & 31);
    G const ushort* x = q + k * 256;
    G uchar* o = out + k * 144;
    o[16 + 32 * c + i] = (uchar)(x[64 * c + i] | (x[64 * c + 32 + i] << 4));
    if (c == 0 && i == 0) {
        put16(o, d[k]);
        put16(o + 2, dmin[k]);
        scales_mins_k4(o + 4, scales + k * 8, mins + k * 8);
    }
}

KERNEL void repack2_q5_k(G const ushort* RESTRICT q, G const ushort* RESTRICT scales, G const ushort* RESTRICT mins,
                         G const ushort* RESTRICT d, G const ushort* RESTRICT dmin, ulong nblk, G uchar* out) {
    ulong g = GID;
    if (g >= nblk * 32) return;
    ulong k = g >> 5;
    uint i = (uint)(g & 31);
    G const ushort* x = q + k * 256;
    G uchar* o = out + k * 176;
    uint h = 0;
    for (int c = 0; c < 4; c++) {
        uint lo = x[64 * c + i], hi = x[64 * c + 32 + i];
        o[48 + 32 * c + i] = (uchar)((lo & 15) | ((hi & 15) << 4));
        h |= ((lo >> 4) << (2 * c)) | ((hi >> 4) << (2 * c + 1));
    }
    o[16 + i] = (uchar)h;
    if (i == 0) {
        put16(o, d[k]);
        put16(o + 2, dmin[k]);
        scales_mins_k4(o + 4, scales + k * 8, mins + k * 8);
    }
}

KERNEL void repack2_iq4_xs(G const ushort* RESTRICT q, G const ushort* RESTRICT scales, G const ushort* RESTRICT d,
                           ulong nblk, G uchar* out) {
    ulong g = GID;
    if (g >= nblk * 128) return;
    ulong k = g >> 7;
    uint ib = (uint)((g >> 4) & 7), i = (uint)(g & 15);
    G const ushort* x = q + k * 256;
    G uchar* o = out + k * 136;
    o[8 + 16 * ib + i] = (uchar)(x[32 * ib + i] | (x[32 * ib + 16 + i] << 4));
    if (ib == 0 && i == 0) {
        G const ushort* sc = scales + k * 8;
        put16(o, d[k]);
        uint sh = 0;
        for (int j = 0; j < 8; j++) sh |= (uint)(sc[j] >> 4) << (2 * j);
        put16(o + 2, (ushort)sh);
        for (int j = 0; j < 4; j++) o[4 + j] = (uchar)((sc[2 * j] & 15) | ((sc[2 * j + 1] & 15) << 4));
    }
}

/* digits: 243 x 5 table, digits[5 * v + r] = (v / 3^r) % 3. */
KERNEL void repack2_tq2_0(G const ushort* RESTRICT groups, G const ushort* RESTRICT d, G const uchar* RESTRICT digits,
                          ulong nblk, G uchar* out) {
    ulong g = GID;
    if (g >= nblk * 64) return;
    ulong k = g >> 6;
    uint j = (uint)((g >> 5) & 1), m = (uint)(g & 31);
    ulong base = k * 256 + 128 * j + m;
    uint v = 0;
    for (int l = 0; l < 4; l++) {
        ulong w = base + 32 * l;
        v |= (uint)digits[5 * (uint)groups[w / 5] + (uint)(w % 5)] << (2 * l);
    }
    out[k * 66 + 32 * j + m] = (uchar)v;
    if (j == 0 && m == 0) put16(out + k * 66 + 64, d[k]);
}

/* ---------------- v3 ---------------- */
#define CH 64

/* decode3: as decode2, staged in chunks of CH symbols per block (WG * CH ushort of local memory for any B):
   every work-item decodes its block's chunk c into the tile, then the work-group writes the chunk out
   coalesced (each block's chunk is contiguous in out) before chunk c + 1. */
KERNEL void decode3(G const uint* RESTRICT words, G const ulong* RESTRICT starts, ulong nb, uint B, ulong n,
                    uint lut_bits, G const uint* RESTRICT lut, uint maxl, G const uint* RESTRICT first,
                    G const uint* RESTRICT rank, G const uint* RESTRICT count, G const ushort* RESTRICT sorted,
                    G ushort* out) {
    LOCAL ushort tile[WG * CH];
    ulong b0 = GRP * WG;
    ulong b = b0 + LID;
    int active = b < nb;
    ulong buf = 0, w = 0, o = 0, e = 0;
    uint avail = 0;
    if (active) {
        ulong pos = starts[b];
        w = pos >> 5;
        buf = ((ulong)bswap32(words[w]) << 32) | (ulong)bswap32(words[w + 1]);
        uint skip = (uint)(pos & 31);
        buf <<= skip;
        avail = 64 - skip;
        w += 2;
        o = b * B;
        e = o + B < n ? o + B : n;
    }
    uint nch = (B + CH - 1) / CH;
    for (uint c = 0; c < nch; c++) {
        if (active) {
            for (uint k = 0; k < CH && o < e; k++, o++) {
                if (avail < 32) {
                    buf |= (ulong)bswap32(words[w]) << (32 - avail);
                    avail += 32;
                    w++;
                }
                uint t = lut[(uint)(buf >> (64 - lut_bits))];
                uint l = t & 31u, sym;
                if (l) {
                    sym = t >> 5;
                } else {
                    sym = 0xFFFFu;
                    for (l = lut_bits + 1; l <= maxl; l++) {
                        uint cc = (uint)(buf >> (64 - l));
                        if (cc >= first[l] && cc - first[l] < count[l]) { sym = sorted[rank[l] + cc - first[l]]; break; }
                    }
                }
                tile[LID * CH + k] = (ushort)sym;
                buf <<= l;
                avail -= l;
            }
        }
        BARRIER();
        for (uint i = LID; i < WG * CH; i += WG) {
            ulong bj = b0 + i / CH;
            uint kk = c * CH + i % CH;
            if (bj < nb && kk < B) {
                ulong gidx = bj * B + kk;
                if (gidx < n) out[gidx] = tile[i];
            }
        }
        BARRIER();
    }
}
"""

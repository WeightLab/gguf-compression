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
Kernels v4 candidates (2026-11-04, PREDICTIONS.md "kernels v4"), same inputs and output as decode3: decode4p (the
tile's rows padded to CH + 2 so a warp's writes hit 32 banks), decode4s (+ the window table in local memory),
decode4i (+ two blocks per work-item, decoded in alternation), decode4si (both), decode4n (no tile; diagnostic).
Round 2 (2026-11-04): decode5_32, decode5_16 (chunks of 32 or 16 symbols: a smaller tile, more work-groups per SM)
and decode5_32r, decode5_16r (the same with registers capped on CUDA so 24 or 32 work-groups fit).
Round 4 (2026-11-04): decode6_32, decode6_16 (each chunk's stream words copied to local memory with coalesced
reads before the decode). Round 3's diag_* kernels measure parts of decode3 and do not decode.
Round 5 (2026-11-04): decode7_64, decode7_32, decode7_16r (the next stream word requested one refill ahead).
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
#if defined(__HIPCC_RTC__)
// hiprtc already defines ulong as unsigned long (64 bits on Linux, as here); redefining it is an error (MI300X, 2026-11-26)
#else
typedef unsigned long long ulong;
#endif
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

/* F16 and BF16: q and m (kquants.py) back into a little-endian 16-bit value */
DEV uint f16_value(uint q, uint m) { return ((m >> 7) << 15) | ((q >> 3) << 10) | ((m & 0x7F) << 3) | (q & 7); }
DEV uint bf16_value(uint q, uint m) { return ((m >> 7) << 15) | (q << 7) | (m & 0x7F); }

KERNEL void repack_f16(G const ushort* q, G const ushort* m, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k < nblk) put16(out + 2 * k, f16_value(q[k], m[k]));
}

KERNEL void repack_bf16(G const ushort* q, G const ushort* m, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k < nblk) put16(out + 2 * k, bf16_value(q[k], m[k]));
}

KERNEL void repack2_f16(G const ushort* RESTRICT q, G const ushort* RESTRICT m, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k < nblk) put16(out + 2 * k, f16_value(q[k], m[k]));
}

KERNEL void repack2_bf16(G const ushort* RESTRICT q, G const ushort* RESTRICT m, ulong nblk, G uchar* out) {
    ulong k = GID;
    if (k < nblk) put16(out + 2 * k, bf16_value(q[k], m[k]));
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

/* ---------------- v4 candidates (2026-11-04, PREDICTIONS.md "kernels v4") ---------------- */
/* Same inputs and output as decode3. TS: the tile's row stride, CH + 2 ushort = 33 words, so the 32 lanes of a
   warp writing symbol k of their blocks hit 32 different banks (decode3's stride of CH ushort = 32 words puts
   them all in one bank). */
#define TS (CH + 2)

#define REFILL(buf, avail, w)                                    \
    if (avail < 32) {                                            \
        buf |= (ulong)bswap32(words[w]) << (32 - avail);         \
        avail += 32;                                             \
        w++;                                                     \
    }

/* one symbol from buf with the window table T (global or local), canonical decode above it */
#define DECODE_ONE(T, buf, avail, sym)                                                                      \
    {                                                                                                       \
        uint t_ = T[(uint)(buf >> (64 - lut_bits))];                                                        \
        uint l_ = t_ & 31u;                                                                                 \
        if (l_) {                                                                                           \
            sym = t_ >> 5;                                                                                  \
        } else {                                                                                            \
            sym = 0xFFFFu;                                                                                  \
            for (l_ = lut_bits + 1; l_ <= maxl; l_++) {                                                     \
                uint cc = (uint)(buf >> (64 - l_));                                                         \
                if (cc >= first[l_] && cc - first[l_] < count[l_]) { sym = sorted[rank[l_] + cc - first[l_]]; break; } \
            }                                                                                               \
        }                                                                                                   \
        buf <<= l_;                                                                                         \
        avail -= l_;                                                                                        \
    }

DEV void start_block(G const uint* words, G const ulong* starts, ulong b, uint B, ulong n, ulong* buf, uint* avail,
                     ulong* w, ulong* o, ulong* e) {
    ulong pos = starts[b];
    ulong ww = pos >> 5;
    ulong bb = ((ulong)bswap32(words[ww]) << 32) | (ulong)bswap32(words[ww + 1]);
    uint skip = (uint)(pos & 31);
    *buf = bb << skip;
    *avail = 64 - skip;
    *w = ww + 2;
    *o = b * B;
    *e = *o + B < n ? *o + B : n;
}

/* write chunk c of the NBW blocks starting at b0 from the tile (row stride TS) to out, coalesced */
#define WRITE_CHUNK(NBW)                                             \
    BARRIER();                                                       \
    for (uint i = LID; i < (NBW) * CH; i += WG) {                    \
        ulong bj = b0 + i / CH;                                      \
        uint kk = c * CH + (i % CH);                                 \
        if (bj < nb && kk < B) {                                     \
            ulong gidx = bj * B + kk;                                \
            if (gidx < n) out[gidx] = tile[(i / CH) * TS + i % CH];  \
        }                                                            \
    }                                                                \
    BARRIER();

#define DECODE_ARGS                                                                                          \
    G const uint* RESTRICT words, G const ulong* RESTRICT starts, ulong nb, uint B, ulong n, uint lut_bits,   \
        G const uint* RESTRICT lut, uint maxl, G const uint* RESTRICT first, G const uint* RESTRICT rank,     \
        G const uint* RESTRICT count, G const ushort* RESTRICT sorted, G ushort* out

/* decode4p: decode3 with the padded tile. */
KERNEL void decode4p(DECODE_ARGS) {
    LOCAL ushort tile[WG * TS];
    ulong b0 = GRP * WG, b = b0 + LID;
    int active = b < nb;
    ulong buf = 0, w = 0, o = 0, e = 0;
    uint avail = 0;
    if (active) start_block(words, starts, b, B, n, &buf, &avail, &w, &o, &e);
    uint nchunks = (B + CH - 1) / CH;
    for (uint c = 0; c < nchunks; c++) {
        if (active) {
            for (uint k = 0; k < CH && o < e; k++, o++) {
                uint sym;
                REFILL(buf, avail, w)
                DECODE_ONE(lut, buf, avail, sym)
                tile[LID * TS + k] = (ushort)sym;
            }
        }
        WRITE_CHUNK(WG)
    }
}

/* decode4n (diagnostic): no tile; each work-item writes its symbols straight to out (strided, uncoalesced). */
KERNEL void decode4n(DECODE_ARGS) {
    ulong b = GID;
    if (b >= nb) return;
    ulong buf, w, o, e;
    uint avail;
    start_block(words, starts, b, B, n, &buf, &avail, &w, &o, &e);
    for (; o < e; o++) {
        uint sym;
        REFILL(buf, avail, w)
        DECODE_ONE(lut, buf, avail, sym)
        out[o] = (ushort)sym;
    }
}

/* decode4s: decode4p with the window table copied to local memory first (LUT_MAX entries at most). */
#define LUT_MAX 4096
KERNEL void decode4s(DECODE_ARGS) {
    LOCAL ushort tile[WG * TS];
    LOCAL uint slut[LUT_MAX];
    for (uint i = LID; i < (1u << lut_bits); i += WG) slut[i] = lut[i];
    BARRIER();
    ulong b0 = GRP * WG, b = b0 + LID;
    int active = b < nb;
    ulong buf = 0, w = 0, o = 0, e = 0;
    uint avail = 0;
    if (active) start_block(words, starts, b, B, n, &buf, &avail, &w, &o, &e);
    uint nchunks = (B + CH - 1) / CH;
    for (uint c = 0; c < nchunks; c++) {
        if (active) {
            for (uint k = 0; k < CH && o < e; k++, o++) {
                uint sym;
                REFILL(buf, avail, w)
                DECODE_ONE(slut, buf, avail, sym)
                tile[LID * TS + k] = (ushort)sym;
            }
        }
        WRITE_CHUNK(WG)
    }
}

/* decode4i: two blocks per work-item (blocks b0 + LID and b0 + WG + LID of a group of 2 WG), their symbols decoded
   in alternation: two independent dependency chains per work-item. */
#define DECODE_PAIR(T)                                                                                       \
    ulong b0 = GRP * 2 * WG, ba = b0 + LID, bb2 = ba + WG;                                                  \
    int act0 = ba < nb, act1 = bb2 < nb;                                                                    \
    ulong buf0 = 0, w0 = 0, o0 = 0, e0 = 0, buf1 = 0, w1 = 0, o1 = 0, e1 = 0;                               \
    uint av0 = 0, av1 = 0;                                                                                  \
    if (act0) start_block(words, starts, ba, B, n, &buf0, &av0, &w0, &o0, &e0);                             \
    if (act1) start_block(words, starts, bb2, B, n, &buf1, &av1, &w1, &o1, &e1);                            \
    uint nchunks = (B + CH - 1) / CH;                                                                           \
    for (uint c = 0; c < nchunks; c++) {                                                                        \
        for (uint k = 0; k < CH; k++) {                                                                     \
            uint s0, s1;                                                                                    \
            int g0 = act0 && o0 < e0, g1 = act1 && o1 < e1;                                                 \
            if (g0) { REFILL(buf0, av0, w0) }                                                               \
            if (g1) { REFILL(buf1, av1, w1) }                                                               \
            if (g0) { DECODE_ONE(T, buf0, av0, s0) tile[LID * TS + k] = (ushort)s0; o0++; }                 \
            if (g1) { DECODE_ONE(T, buf1, av1, s1) tile[(WG + LID) * TS + k] = (ushort)s1; o1++; }          \
        }                                                                                                   \
        WRITE_CHUNK(2 * WG)                                                                                 \
    }

KERNEL void decode4i(DECODE_ARGS) {
    LOCAL ushort tile[2 * WG * TS];
    DECODE_PAIR(lut)
}

/* decode4si: decode4i with the window table in local memory. */
KERNEL void decode4si(DECODE_ARGS) {
    LOCAL ushort tile[2 * WG * TS];
    LOCAL uint slut[LUT_MAX];
    for (uint i = LID; i < (1u << lut_bits); i += WG) slut[i] = lut[i];
    BARRIER();
    DECODE_PAIR(slut)
}

/* ---------------- v4 round 2 (2026-11-04, PREDICTIONS.md "kernels v4, round 2") ---------------- */
/* Round 1 found decode3 limited by latency: time falls with the work-groups resident per SM, and every candidate that
   used more local memory or registers per chain was slower. decode5_<CH>: decode3 with chunks of CHV symbols (a tile
   of WG * CHV ushort, so more work-groups fit); the _r forms also cap registers (CUDA __launch_bounds__: at least MINB
   work-groups of WG per SM), so registers do not become the limit instead. */
#if defined(__CUDACC_RTC__) || defined(__CUDACC__)
#define BOUNDS(minb) __launch_bounds__(WG, minb)
#else
#define BOUNDS(minb)
#endif

#define DECODE_CH(NAME, CHV, B_ATTR)                                                                         \
    KERNEL void B_ATTR NAME(DECODE_ARGS) {                                                                   \
        LOCAL ushort tile[WG * CHV];                                                                         \
        ulong b0 = GRP * WG, b = b0 + LID;                                                                   \
        int active = b < nb;                                                                                 \
        ulong buf = 0, w = 0, o = 0, e = 0;                                                                  \
        uint avail = 0;                                                                                      \
        if (active) start_block(words, starts, b, B, n, &buf, &avail, &w, &o, &e);                           \
        uint nck = (B + CHV - 1) / CHV;                                                                      \
        for (uint c = 0; c < nck; c++) {                                                                     \
            if (active) {                                                                                    \
                for (uint k = 0; k < CHV && o < e; k++, o++) {                                               \
                    uint sym;                                                                                \
                    REFILL(buf, avail, w)                                                                    \
                    DECODE_ONE(lut, buf, avail, sym)                                                         \
                    tile[LID * CHV + k] = (ushort)sym;                                                       \
                }                                                                                            \
            }                                                                                                \
            BARRIER();                                                                                       \
            for (uint i = LID; i < WG * CHV; i += WG) {                                                      \
                ulong bj = b0 + i / CHV;                                                                     \
                uint kk = c * CHV + i % CHV;                                                                 \
                if (bj < nb && kk < B) {                                                                     \
                    ulong gidx = bj * B + kk;                                                                \
                    if (gidx < n) out[gidx] = tile[i];                                                       \
                }                                                                                            \
            }                                                                                                \
            BARRIER();                                                                                       \
        }                                                                                                    \
    }

DECODE_CH(decode5_32, 32, )
DECODE_CH(decode5_16, 16, )
DECODE_CH(decode5_32r, 32, BOUNDS(24))
DECODE_CH(decode5_16r, 16, BOUNDS(32))

/* ---------------- round 3 diagnostics (2026-11-04, PREDICTIONS.md "kernels v4, round 3") ---------------- */
/* Each is decode3 with one part taken out, to measure what that part costs; their outputs are NOT the decode (each
   writes one checksum per block to out[b], or the symbols without the table), so they are never used to restore.
   diag_notable: every code read as lut_bits bits, symbol = those bits, no window-table read (the bench passes the
   stream's mean code length rounded down as lut_bits, so it reads no more bits than the stream has);
   diag_norefill: the window table and shifts as decode3, but the bit buffer is never refilled from memory (it
   wraps around its 64 bits); diag_notile: decode3's decode, no tile and no write-out (a checksum per block). */
#define DIAG_LOOP(REFILL_STMT, LOOKUP)                                                                       \
    ulong b = GID;                                                                                           \
    if (b >= nb) return;                                                                                     \
    ulong buf, w, o, e;                                                                                      \
    uint avail, acc = 0;                                                                                     \
    start_block(words, starts, b, B, n, &buf, &avail, &w, &o, &e);                                           \
    for (; o < e; o++) {                                                                                     \
        uint sym;                                                                                            \
        REFILL_STMT                                                                                          \
        LOOKUP                                                                                               \
        acc = acc * 31u + sym;                                                                               \
    }                                                                                                        \
    out[b] = (ushort)acc;

#define LOOKUP_TABLE DECODE_ONE(lut, buf, avail, sym)
#define LOOKUP_FIXED { sym = (uint)(buf >> (64 - lut_bits)); buf <<= lut_bits; avail -= lut_bits; }
#define REFILL_NONE { if (avail < 32) { buf = (buf << 1) | (buf >> 63); avail += 32; } }

KERNEL void diag_notile(DECODE_ARGS) { DIAG_LOOP(REFILL(buf, avail, w), LOOKUP_TABLE) }
KERNEL void diag_notable(DECODE_ARGS) { DIAG_LOOP(REFILL(buf, avail, w), LOOKUP_FIXED) }
KERNEL void diag_norefill(DECODE_ARGS) { DIAG_LOOP(REFILL_NONE, LOOKUP_TABLE) }
KERNEL void diag_nothing(DECODE_ARGS) { DIAG_LOOP(REFILL_NONE, LOOKUP_FIXED) }

/* ---------------- round 4 (2026-11-04, PREDICTIONS.md "kernels v4, round 4") ---------------- */
/* decode6_<CH>: round 3 found the per-work-item stream reads the largest cost (a warp's 32 loads hit 32 sectors).
   At every chunk of CHV symbols the work-group copies each block's next KV words into local memory, consecutive
   work-items reading consecutive words of one block (coalesced), then decodes from there; a chunk that needs more
   than KV words reads the rest from global memory. The stream buffer is padded so the copy never reads past it
   (gpu_decode.py: STREAM_PAD). Row stride KV + 1 words: work-items reading their own rows hit different banks. */
#define DECODE6(NAME, CHV, KV)                                                                               \
    KERNEL void NAME(DECODE_ARGS) {                                                                          \
        LOCAL ushort tile[WG * CHV];                                                                         \
        LOCAL uint inw[WG * (KV + 1)];                                                                       \
        LOCAL ulong wpos[WG];                                                                                \
        ulong b0 = GRP * WG, b = b0 + LID;                                                                   \
        int active = b < nb;                                                                                 \
        ulong buf = 0, w = 0, o = 0, e = 0;                                                                  \
        uint avail = 0;                                                                                      \
        if (active) start_block(words, starts, b, B, n, &buf, &avail, &w, &o, &e);                           \
        uint ncs = (B + CHV - 1) / CHV;                                                                      \
        for (uint c = 0; c < ncs; c++) {                                                                     \
            wpos[LID] = w;                                                                                   \
            BARRIER();                                                                                       \
            for (uint i = LID; i < WG * KV; i += WG) {                                                       \
                uint blk = i / KV, j = i % KV;                                                               \
                if (b0 + blk < nb) inw[blk * (KV + 1) + j] = words[wpos[blk] + j];                           \
            }                                                                                                \
            BARRIER();                                                                                       \
            ulong w0 = w;                                                                                    \
            if (active) {                                                                                    \
                for (uint k = 0; k < CHV && o < e; k++, o++) {                                               \
                    uint sym;                                                                                \
                    if (avail < 32) {                                                                        \
                        ulong jj = w - w0;                                                                   \
                        uint x = jj < KV ? inw[LID * (KV + 1) + (uint)jj] : words[w];                        \
                        buf |= (ulong)bswap32(x) << (32 - avail);                                            \
                        avail += 32;                                                                         \
                        w++;                                                                                 \
                    }                                                                                        \
                    DECODE_ONE(lut, buf, avail, sym)                                                         \
                    tile[LID * CHV + k] = (ushort)sym;                                                       \
                }                                                                                            \
            }                                                                                                \
            BARRIER();                                                                                       \
            for (uint i = LID; i < WG * CHV; i += WG) {                                                      \
                ulong bj = b0 + i / CHV;                                                                     \
                uint kc = c * CHV + i % CHV;                                                                 \
                if (bj < nb && kc < B) {                                                                     \
                    ulong gidx = bj * B + kc;                                                                \
                    if (gidx < n) out[gidx] = tile[i];                                                       \
                }                                                                                            \
            }                                                                                                \
            BARRIER();                                                                                       \
        }                                                                                                    \
    }

DECODE6(decode6_32, 32, 16)
DECODE6(decode6_16, 16, 8)

/* ---------------- round 5 (2026-11-04, PREDICTIONS.md "kernels v4, round 5") ---------------- */
/* decode7_<CH>: decode5's chunks with the next stream word loaded one refill ahead (a register double buffer): at
   each refill the word already in nxt is used and the following one is requested, so a load's latency overlaps the
   decoding of the symbols until the next refill instead of stalling the chain (round 3: the stream reads in the chain
   are the largest cost). Reads one word past what decode3 reads; the stream buffer is padded (STREAM_PAD). */
#define DECODE7(NAME, CHV, B_ATTR)                                                                           \
    KERNEL void B_ATTR NAME(DECODE_ARGS) {                                                                   \
        LOCAL ushort tile[WG * CHV];                                                                         \
        ulong b0 = GRP * WG, b = b0 + LID;                                                                   \
        int active = b < nb;                                                                                 \
        ulong buf = 0, w = 0, o = 0, e = 0;                                                                  \
        uint avail = 0, nxt = 0;                                                                             \
        if (active) {                                                                                        \
            start_block(words, starts, b, B, n, &buf, &avail, &w, &o, &e);                                   \
            nxt = words[w];                                                                                  \
        }                                                                                                    \
        uint ncp = (B + CHV - 1) / CHV;                                                                      \
        for (uint c = 0; c < ncp; c++) {                                                                     \
            if (active) {                                                                                    \
                for (uint k = 0; k < CHV && o < e; k++, o++) {                                               \
                    uint sym;                                                                                \
                    if (avail < 32) {                                                                        \
                        buf |= (ulong)bswap32(nxt) << (32 - avail);                                          \
                        avail += 32;                                                                         \
                        w++;                                                                                 \
                        nxt = words[w];                                                                      \
                    }                                                                                        \
                    DECODE_ONE(lut, buf, avail, sym)                                                         \
                    tile[LID * CHV + k] = (ushort)sym;                                                       \
                }                                                                                            \
            }                                                                                                \
            BARRIER();                                                                                       \
            for (uint i = LID; i < WG * CHV; i += WG) {                                                      \
                ulong bj = b0 + i / CHV;                                                                     \
                uint kp = c * CHV + i % CHV;                                                                 \
                if (bj < nb && kp < B) {                                                                     \
                    ulong gidx = bj * B + kp;                                                                \
                    if (gidx < n) out[gidx] = tile[i];                                                       \
                }                                                                                            \
            }                                                                                                \
            BARRIER();                                                                                       \
        }                                                                                                    \
    }

DECODE7(decode7_64, 64, )
DECODE7(decode7_32, 32, )
DECODE7(decode7_16r, 16, BOUNDS(32))
"""

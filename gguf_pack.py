"""A real container for a GGUF file of Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS, TQ2_0, F16 and BF16 tensors: written, then
decoded back from the written bytes alone (PREDICTIONS.md, "a real Q8_0 container" 2026-10-28 and "the
container for every format" 2026-10-29). Format GQZ2; GQZ1 (Q8_0 only, RESULTS.md section 9) is this
file at commit d4256c5.

Layout (little-endian):
- magic b"GQZ2", u64 original size, u64 data offset, u16 B (q symbols per index block), u32 length +
  the header bytes (everything before the data offset) compressed with zstd level 3;
- u32 number of chunks, then the chunks covering the data region in file order:
  - kind 0 (raw): u64 length, the bytes (F32 tensors, alignment padding, an F16 or BF16 tensor that would not shrink);
  - kind 1 (quantized tensor): u8 type (TYPES), u64 weights, then its fields in SPEC order.
- a field (kquants.py's fields; TQ2_0's q as 5-trit groups, kq_measure.trit_groups): u8 mode.
  - mode 0, raw: the values at their stored width (STORED_BITS), packed MSB first.
  - mode 1, coded: the code table, an index over blocks of B symbols (q) or DG values (metadata), u64
    stream bits, the stream (canonical Huffman, MSB first). Table: for FP16 fields u32 distinct values,
    the values (u16 each) and their code lengths (5 bits each); for the others one 5-bit length per
    symbol of the alphabet (ALPHABET for q, 256 for int8, 64 for 6-bit fields).
  - mode 2, constant: the one value (its bytes).
  q is always coded; a metadata field is coded when that (with its table and index) is smaller than raw.
  F16 and BF16 (types 6 and 7, added 2026-11-04; older files are unchanged) have two 8-bit fields, kquants.py: q is
  coded as usual and m is a metadata field with the alphabet of 256.
- index (over the full blocks; a short last block, when there are others, is left out and its start
  follows as one u32): u8 form, u32 shortest block length; form 0 (idx8): one u8 per block (length - shortest, 255 =
  escape), u32 escapes + (u32 block, u32 length) each; form 1 (fixed): u8 width w, w bits per block packed
  MSB first; then one u32 absolute bit offset per 32 blocks. The form is the smaller of the two by the
  size model of kq_measure.py (index_bits / index_bits_fixed). Wide streams (added 2026-10-31, RESULTS
  section 18): when the last block starts at bit 2^32 or later, the form byte has its bit 0x80 set and the
  superblock offsets and the short block's start are u64; every other stream is written as before.

The decoder finds every block's start from the index (superblock offset plus the lengths before it in
its superblock), never from the encoder. Code lengths are capped at CAP bits. Symbols are held in 8 or 16
bits and coded in chunks, to bound memory.

    python gguf_pack.py pack FILE.gguf OUT.gqz [--block 64] [--json results/container/X.json]
    python gguf_pack.py unpack OUT.gqz RESTORED.gguf
"""

import argparse
import json
import math
import os
import struct
import sys
import time

import numpy as np

try:  # Python 3.14+
    from compression import zstd
except ImportError:  # older Pythons: the zstandard package, same calls used here
    import zstandard

    class zstd:
        compress = staticmethod(lambda b, level=3: zstandard.ZstdCompressor(level=level).compress(b))
        decompress = staticmethod(lambda b: zstandard.ZstdDecompressor().decompress(b))


import gguf_read
import kquants
from kq_measure import ALPHABET, GROUP, STORED_BITS, trit_groups
from q8_measure import canonical_codes, huffman_lengths

MAGIC = b"GQZ2"
SUPER = 32  # blocks per absolute offset
WIDE = 1 << 32  # a stream whose last block starts here or later stores its offsets as u64 (wide)
WIDE_FLAG = 0x80  # set in the index's form byte of a wide stream
DG = 64  # metadata values per index block
CAP = 24  # longest code; the window decoder needs CAP + 7 <= 32
CHUNK = 1 << 17  # blocks encoded or decoded at once
MAX_STEP = 1 << 25  # symbols encoded at once, at most: at B = 1000, CHUNK * B filled the dev box's memory (2026-11-04)
TYPES = ["Q8_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "TQ2_0", "F16", "BF16"]
PER_BLOCK = {"Q8_0": 32, "Q4_K": 256, "Q5_K": 256, "Q6_K": 256, "IQ4_XS": 256, "TQ2_0": 256, "F16": 1, "BF16": 1}
SIXTEEN = ("F16", "BF16")  # fall back to a raw chunk when coding does not shrink them
ALPHABET = {**ALPHABET, "F16": 256, "BF16": 256}
STORED_BITS = {**STORED_BITS, "F16": {"q": 8, "m": 8}, "BF16": {"q": 8, "m": 8}}
# field -> (values per quantization block, dtype); the order is the container's
SPEC = {
    "Q8_0": {"q": (32, "u1"), "d": (1, "<f2")},
    "Q6_K": {"q": (256, "u1"), "scales": (16, "i1"), "d": (1, "<f2")},
    "Q4_K": {"q": (256, "u1"), "scales": (8, "u1"), "mins": (8, "u1"), "d": (1, "<f2"), "dmin": (1, "<f2")},
    "Q5_K": {"q": (256, "u1"), "scales": (8, "u1"), "mins": (8, "u1"), "d": (1, "<f2"), "dmin": (1, "<f2")},
    "IQ4_XS": {"q": (256, "u1"), "scales": (8, "u1"), "d": (1, "<f2")},
    "TQ2_0": {"q": (256, "u1"), "d": (1, "<f2")},
    "F16": {"q": (1, "u1"), "m": (1, "u1")},
    "BF16": {"q": (1, "u1"), "m": (1, "u1")},
}


# ---------- bits ----------


class BitWriter:
    """Appends codes MSB first; packs whole bytes as they fill."""

    def __init__(self):
        self.parts, self.rest, self.nbits = [], np.zeros(0, np.uint8), 0

    def write(self, codes, lengths):
        """codes (uint64) of lengths (int) in order."""
        lengths = lengths.astype(np.int64)
        n = int(lengths.sum())
        if n == 0:
            return
        bits = np.zeros(n, np.uint8)
        starts = np.cumsum(lengths) - lengths
        for b in range(int(lengths.max())):
            sel = lengths > b
            bits[starts[sel] + b] = ((codes[sel] >> (lengths[sel] - 1 - b).astype(np.uint64)) & np.uint64(1)).astype(
                np.uint8
            )
        bits = np.concatenate([self.rest, bits])
        k = bits.size - bits.size % 8
        self.parts.append(np.packbits(bits[:k]))
        self.rest = bits[k:]
        self.nbits += n

    def getvalue(self):
        tail = [np.packbits(self.rest)] if self.rest.size else []
        return np.concatenate(self.parts + tail).tobytes() if self.parts or tail else b""


def pack_fixed(values, w):
    """values (non-negative ints) at w bits each, MSB first, in chunks."""
    if w == 8:
        return np.asarray(values).astype(np.uint8).tobytes()
    bw = BitWriter()
    step = 1 << 22
    for c0 in range(0, len(values), step):
        v = values[c0 : c0 + step]
        bw.write(v.astype(np.uint64), np.full(len(v), w, np.uint8))
    return bw.getvalue()


def read_fixed(buf, n, w):
    """n unsigned values of w bits, MSB first, in chunks."""
    data = np.frombuffer(buf, np.uint8)
    weights = 1 << np.arange(w - 1, -1, -1, dtype=np.int64)
    out = np.empty(n, np.int64)
    step = 1 << 20  # values per chunk; a multiple of 8, so each chunk starts on a byte
    for c0 in range(0, n, step):
        m = min(step, n - c0)
        b0 = c0 * w // 8
        bits = np.unpackbits(data[b0 : b0 + math.ceil(m * w / 8)])[: m * w].reshape(m, w).astype(np.int64)
        out[c0 : c0 + m] = bits @ weights
    return out


def lut(lengths):
    """Window table: for each maxl-bit window (maxl = longest code), its first symbol and that code's length."""
    maxl = int(lengths.max())
    codes = canonical_codes(lengths)
    sym = np.zeros(1 << maxl, np.uint16)
    ln = np.zeros(1 << maxl, np.uint8)
    for s in np.nonzero(lengths)[0]:
        l = int(lengths[s])
        lo = int(codes[s]) << (maxl - l)
        hi = (int(codes[s]) + 1) << (maxl - l)
        sym[lo:hi], ln[lo:hi] = s, l
    return sym, ln, maxl


def decode_blocks(stream, nbits, starts, sizes, lengths):
    """Symbols (uint16) of every block: block i starts at bit starts[i] and holds sizes[i] symbols."""
    sym_t, len_t, maxl = lut(lengths)
    data = np.frombuffer(stream + b"\0" * 8, np.uint8)
    out = np.empty(int(sizes.sum()), np.uint16)
    first = np.cumsum(sizes) - sizes
    mask = np.uint32((1 << maxl) - 1)
    for c0 in range(0, len(starts), CHUNK):
        pos = starts[c0 : c0 + CHUNK].astype(np.int64).copy()
        sz, base = sizes[c0 : c0 + CHUNK], first[c0 : c0 + CHUNK]
        for k in range(int(sz.max())):
            act = np.nonzero(sz > k)[0]
            p = pos[act]
            if (p + 1 > nbits).any():
                raise ValueError("block runs past the stream")
            j = p >> 3
            w = (
                (data[j].astype(np.uint32) << 24)
                | (data[j + 1].astype(np.uint32) << 16)
                | (data[j + 2].astype(np.uint32) << 8)
                | data[j + 3]
            )
            win = (w >> (32 - maxl - (p & 7)).astype(np.uint32)) & mask
            l = len_t[win]
            if (l == 0).any():
                raise ValueError("invalid code")
            out[base[act] + k] = sym_t[win]
            pos[act] = p + l
    return out


# ---------- index ----------


def index_choice(bb):
    """(form, size-model bits) of the smaller index for per-block bit lengths bb."""
    nb, mn = len(bb), int(bb.min())
    esc = int((bb - mn >= 255).sum())
    idx8 = nb * 8 + math.ceil(nb / SUPER) * 32 + esc * 64
    w = max(1, int(bb.max() - mn).bit_length())
    fixed = nb * w + math.ceil(nb / SUPER) * 32 + 5
    return (0, idx8) if idx8 <= fixed else (1, fixed)


def write_index(f, bb, wide=False):
    form, _ = index_choice(bb)
    mn = int(bb.min())
    f.write(struct.pack("<BI", form | (WIDE_FLAG if wide else 0), mn))
    rel = bb - mn
    if form == 0:
        f.write(np.minimum(rel, 255).astype(np.uint8).tobytes())
        esc = np.nonzero(rel >= 255)[0]
        f.write(struct.pack("<I", len(esc)))
        f.write(np.stack([esc, bb[esc]], 1).astype("<u4").tobytes())
    else:
        w = max(1, int(rel.max()).bit_length())
        f.write(struct.pack("<B", w))
        f.write(pack_fixed(rel, w))
    starts = np.cumsum(bb) - bb
    so = starts[::SUPER]
    if not wide and so.size and int(so.max()) >= 1 << 32:
        raise ValueError("stream past the u32 offsets")
    f.write(so.astype("<u8" if wide else "<u4").tobytes())
    return form


def read_index(f, nb):
    """Start bit of every block, from the index alone."""
    form, mn = struct.unpack("<BI", f.read(5))
    wide, form = form & WIDE_FLAG, form & ~WIDE_FLAG
    if form == 0:
        rel = np.frombuffer(f.read(nb), np.uint8).astype(np.int64)
        (ne,) = struct.unpack("<I", f.read(4))
        esc = np.frombuffer(f.read(8 * ne), "<u4").reshape(-1, 2).astype(np.int64)
        lens = rel + mn
        lens[esc[:, 0]] = esc[:, 1]
    else:
        (w,) = struct.unpack("<B", f.read(1))
        lens = read_fixed(f.read(math.ceil(nb * w / 8)), nb, w) + mn
    so = np.frombuffer(f.read((8 if wide else 4) * math.ceil(nb / SUPER)), "<u8" if wide else "<u4").astype(np.int64)
    cs = np.cumsum(lens) - lens
    return so[np.arange(nb) // SUPER] + cs - cs[(np.arange(nb) // SUPER) * SUPER]


# ---------- one coded stream ----------


def symbol_step(B):
    """Symbols per encoding step: a whole number of blocks, CHUNK of them or fewer so that it stays under MAX_STEP."""
    return max(1, min(CHUNK, MAX_STEP // B)) * B


def block_sizes(n, B):
    nb = math.ceil(n / B)
    s = np.full(nb, B, np.int64)
    s[-1] = n - B * (nb - 1)
    return s


def block_bits(sym, lengths, B):
    """Bits of each block of B symbols, in chunks (sym in 8 or 16 bits)."""
    l8 = lengths.astype(np.uint8)
    step = symbol_step(B)
    out = []
    for c0 in range(0, len(sym), step):
        L = l8[sym[c0 : c0 + step]]
        out.append(np.add.reduceat(L, np.arange(0, len(L), B), dtype=np.int64))
    return np.concatenate(out) if out else np.zeros(0, np.int64)


def short_tail(n, B):
    """True when the last block is shorter than B and not the only one: it is left out of the index's
    fields (its length would set the shortest length) and gets its own u32 offset, as in kq_measure."""
    return n > B and n % B != 0


def is_wide(bb):
    """True when the last block of a stream with per-block lengths bb starts at bit WIDE or later."""
    return int(bb[:-1].sum()) >= WIDE


def stream_index_bits(bb, n, B):
    """Size-model bits of the index of a stream with per-block lengths bb (wide: 32 more bits per offset)."""
    tail = short_tail(n, B)
    bits = index_choice(bb[:-1])[1] + 32 if tail else index_choice(bb)[1]
    if is_wide(bb):
        bits += 32 * (math.ceil((len(bb) - tail) / SUPER) + tail)
    return bits


def encode_stream(f, sym, lengths, B, acct, key):
    """Index + stream of the symbols sym under code lengths."""
    codes = canonical_codes(lengths)
    l8 = lengths.astype(np.uint8)
    bb = block_bits(sym, lengths, B)
    p0 = f.tell()
    wide = is_wide(bb)
    if short_tail(len(sym), B):
        acct[f"{key}_index_form"] = write_index(f, bb[:-1], wide)
        f.write(struct.pack("<Q" if wide else "<I", int(bb[:-1].sum())))
    else:
        acct[f"{key}_index_form"] = write_index(f, bb, wide)
    acct[f"{key}_index_wide"] = wide
    acct[f"{key}_index_bytes"] = f.tell() - p0
    acct[f"{key}_index_model_bits"] = stream_index_bits(bb, len(sym), B)
    bw = BitWriter()
    step = symbol_step(B)
    for c0 in range(0, len(sym), step):
        s = sym[c0 : c0 + step]
        bw.write(codes[s], l8[s])
    data = bw.getvalue()
    f.write(struct.pack("<Q", bw.nbits))
    f.write(data)
    acct[f"{key}_stream_bits"] = bw.nbits
    acct[f"{key}_stream_bytes"] = len(data) + 8
    acct[f"{key}_blocks"] = len(bb)


def decode_stream(f, n, lengths, B):
    sizes = block_sizes(n, B)
    if short_tail(n, B):
        wide = f.read(1)[0] & WIDE_FLAG
        f.seek(-1, 1)
        starts = read_index(f, len(sizes) - 1)
        starts = np.append(starts, struct.unpack("<Q" if wide else "<I", f.read(8 if wide else 4))[0])
    else:
        starts = read_index(f, len(sizes))
    (nbits,) = struct.unpack("<Q", f.read(8))
    stream = f.read(math.ceil(nbits / 8))
    return decode_blocks(stream, nbits, starts, sizes, lengths)


def pack_lengths(lengths):
    return pack_fixed(lengths.astype(np.int64), 5)


# ---------- one field ----------


def alphabet(kind, name, dtype):
    if name == "q":
        return ALPHABET[kind]
    return 256 if dtype == "i1" or name == "m" else 64  # int8 scales (Q6_K), m of F16 and BF16; 6-bit scales and mins


def counts(sym, A):
    """Histogram of 8-bit symbols in chunks (np.bincount widens its input to int64)."""
    return sum(np.bincount(sym[i : i + (1 << 24)], minlength=A) for i in range(0, sym.size, 1 << 24))


def encode_field(f, kind, name, values, B, acct):
    """values: the field's array as kquants gives it (TQ2_0 q already in 5-trit groups)."""
    dtype = SPEC[kind][name][1]
    n = values.size
    key = name
    if dtype == "<f2":
        vals, inv, cnt = np.unique(values.view(np.uint16).reshape(-1), return_inverse=True, return_counts=True)
        sym = inv.astype(np.uint16)
        A = len(vals)
        table_bits = 32 + 21 * A
    else:
        sym = values.reshape(-1).view(np.uint8)
        A = alphabet(kind, name, dtype)
        cnt = counts(sym, A)
        if len(cnt) > A:
            raise ValueError(f"{kind} {name}: value {len(cnt) - 1} outside the alphabet of {A}")
        vals = None
        table_bits = 5 * A
    acct[f"{key}_values"] = int(n)
    nz = int((cnt > 0).sum())
    if name != "q" and nz == 1:
        f.write(struct.pack("<B", 2))
        f.write(values.reshape(-1)[:1].tobytes())
        acct[f"{key}_mode"], acct[f"{key}_bytes"] = 2, 1 + values.dtype.itemsize
        return
    lengths = huffman_lengths(cnt, maxlen=CAP)
    raw_bits = STORED_BITS[kind][name] * n
    if name != "q":
        coded = int((cnt * lengths).sum()) + table_bits + stream_index_bits(block_bits(sym, lengths, DG), n, DG)
        if coded >= raw_bits:
            f.write(struct.pack("<B", 0))
            w = STORED_BITS[kind][name]
            raw = values.reshape(-1).view(np.uint16 if dtype == "<f2" else np.uint8)
            f.write(pack_fixed(raw if w == 8 else raw.astype(np.int64), w))
            acct[f"{key}_mode"], acct[f"{key}_bytes"] = 0, 1 + math.ceil(raw_bits / 8)
            return
    p0 = f.tell()
    f.write(struct.pack("<B", 1))
    if dtype == "<f2":
        f.write(struct.pack("<I", A) + vals.astype("<u2").tobytes())
    f.write(pack_lengths(lengths))
    acct[f"{key}_mode"] = 1
    acct[f"{key}_table_bytes"] = f.tell() - p0 - 1
    acct[f"{key}_table_model_bits"] = table_bits - (32 if dtype == "<f2" else 0)
    acct[f"{key}_max_code"] = int(lengths.max())
    encode_stream(f, sym, lengths, B if name == "q" else DG, acct, key)
    acct[f"{key}_bytes"] = f.tell() - p0


def decode_field(f, kind, name, n, B):
    """The field's values as a flat array of its dtype (TQ2_0 q: the 5-trit groups)."""
    dtype = SPEC[kind][name][1]
    (mode,) = struct.unpack("<B", f.read(1))
    if mode == 2:
        return np.full(n, np.frombuffer(f.read(np.dtype(dtype).itemsize), dtype)[0])
    if mode == 0:
        w = STORED_BITS[kind][name]
        if w == 8:
            return np.frombuffer(f.read(n), np.uint8).view(dtype)
        raw = read_fixed(f.read(math.ceil(n * w / 8)), n, w)
        return raw.astype(np.uint16).view(dtype) if dtype == "<f2" else raw.astype(np.uint8).view(dtype)
    if dtype == "<f2":
        (A,) = struct.unpack("<I", f.read(4))
        vals = np.frombuffer(f.read(2 * A), "<u2")
    else:
        A = alphabet(kind, name, dtype)
    lengths = read_fixed(f.read(math.ceil(5 * A / 8)), A, 5)
    sym = decode_stream(f, n, lengths, B if name == "q" else DG)
    if dtype == "<f2":
        return vals[sym].view(dtype)
    return sym.astype(np.uint8).view(dtype)


# ---------- one tensor ----------


def encode_tensor(f, kind, fields, B, acct):
    n = fields["q"].size
    f.write(struct.pack("<BQ", TYPES.index(kind), n))
    acct["type"], acct["weights"] = kind, int(n)
    for name in SPEC[kind]:
        v = fields[name]
        if kind == "TQ2_0" and name == "q":
            v, acct["group_padding"] = trit_groups(v.reshape(-1))
        encode_field(f, kind, name, v, B, acct)


def decode_tensor(f, B):
    """The tensor's bytes as stored in the GGUF file."""
    t, n = struct.unpack("<BQ", f.read(9))
    kind = TYPES[t]
    nblk = n // PER_BLOCK[kind]
    fields = {}
    for name, (per, dtype) in SPEC[kind].items():
        m = nblk * per
        if kind == "TQ2_0" and name == "q":
            g = decode_field(f, kind, name, math.ceil(n / GROUP), B).astype(np.uint16)
            digits = (g[:, None] // (3 ** np.arange(GROUP, dtype=np.uint16))) % 3
            v = digits.astype(np.uint8).reshape(-1)[:n]
        else:
            v = decode_field(f, kind, name, m, B)
        fields[name] = v.reshape(nblk, per) if per > 1 else v
    return np.asarray(kquants.PACK[kind](fields)).tobytes()


# ---------- file ----------


def pack(src, dst, B, json_out):
    t0 = time.time()
    g = gguf_read.read(src)
    off = g["data_start"]
    size = os.path.getsize(src)
    tensors = sorted(g["tensors"], key=lambda t: t["abs_offset"])
    chunks, pos = [], off
    for t in tensors:
        if t["abs_offset"] > pos:
            chunks.append(("raw", pos, t["abs_offset"] - pos, None))
        chunks.append(("q" if t["type_name"] in TYPES else "raw", t["abs_offset"], t["nbytes"], t))
        pos = t["abs_offset"] + t["nbytes"]
    if pos < size:
        chunks.append(("raw", pos, size - pos, None))
    rows = []
    acct = {"file": os.path.basename(src), "format": "GQZ2", "original_bytes": size, "block": B, "d_block": DG, "cap": CAP}
    with open(src, "rb") as s, open(dst, "wb") as f:
        hdr = zstd.compress(s.read(off), level=3)
        f.write(MAGIC + struct.pack("<QQHI", size, off, B, len(hdr)) + hdr)
        f.write(struct.pack("<I", len(chunks)))
        acct["header_zstd_bytes"], acct["header_bytes"] = len(hdr), off
        raw_total = 0
        for kind, start, n, t in chunks:
            if kind == "raw":
                s.seek(start)
                f.write(struct.pack("<BQ", 0, n) + s.read(n))
                raw_total += n
                continue
            _raw, fields = kquants.read_tensor(src, t)
            r = {"name": t["name"]}
            p0 = f.tell()
            f.write(struct.pack("<B", 1))
            encode_tensor(f, t["type_name"], fields, B, r)
            del fields
            if t["type_name"] in SIXTEEN and f.tell() - p0 >= 9 + n:  # as a raw chunk: kind, length, the bytes
                f.seek(p0)
                f.truncate()
                f.write(struct.pack("<BQ", 0, n) + _raw.tobytes())
                raw_total += n
                print(f"{t['name']:28s} {t['type_name']:6s} {r['weights']:>11,d} w  raw, coding does not shrink it")
                continue
            del _raw
            r["bytes"] = f.tell() - p0
            rows.append(r)
            modes = " ".join(f"{k}:{r[f'{k}_mode']}" for k in SPEC[t["type_name"]])
            print(
                f"{t['name']:28s} {t['type_name']:6s} {r['weights']:>11,d} w  {r['bytes']:>11,d} B  {modes}", flush=True
            )
        acct["packed_bytes"] = f.tell()
    acct["raw_chunk_bytes"] = raw_total
    acct["chunks"] = len(chunks)
    acct["coded_tensors"] = len(rows)
    acct["fraction_of_original"] = acct["packed_bytes"] / size
    acct["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(acct, indent=1))
    if json_out:
        with open(json_out, "w") as fj:
            json.dump({"summary": acct, "tensors": rows}, fj, indent=1)


def unpack(src, dst):
    t0 = time.time()
    with open(src, "rb") as f, open(dst, "wb") as o:
        if f.read(4) != MAGIC:
            sys.exit("not a GQZ2 file")
        size, _off, B, hl = struct.unpack("<QQHI", f.read(22))
        o.write(zstd.decompress(f.read(hl)))
        (nc,) = struct.unpack("<I", f.read(4))
        for _ in range(nc):
            (kind,) = struct.unpack("<B", f.read(1))
            if kind == 0:
                (n,) = struct.unpack("<Q", f.read(8))
                o.write(f.read(n))
            else:
                o.write(decode_tensor(f, B))
        if o.tell() != size:
            sys.exit(f"restored {o.tell()} bytes, expected {size}")
        if f.read(1):
            sys.exit("bytes left after the last chunk")
    print(f"restored {size} bytes in {time.time() - t0:.1f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pack")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--block", type=int, default=64)
    p.add_argument("--json")
    u = sp.add_parser("unpack")
    u.add_argument("src")
    u.add_argument("dst")
    a = ap.parse_args()
    if a.cmd == "pack":
        pack(a.src, a.dst, a.block, a.json)
    else:
        unpack(a.src, a.dst)


if __name__ == "__main__":
    main()

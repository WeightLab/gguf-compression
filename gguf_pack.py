"""A real container for a Q8_0 GGUF file: written, then decoded back from the written bytes alone
(PREDICTIONS.md, "a real Q8_0 container", 2026-10-28).

Layout (little-endian):
- magic b"GQZ1", u64 original size, u64 data offset, u16 B (q symbols per index block),
  u32 length + the header bytes (everything before the data offset) compressed with zstd level 3;
- u32 number of chunks, then the chunks covering the data region in file order:
  - kind 0 (raw): u64 length, the bytes (F32 tensors, alignment padding);
  - kind 1 (Q8_0 tensor): u64 weights, then the q field and the d field.
- q field (one int8 per weight, as its byte): 256 code lengths of 5 bits (160 bytes), an index over
  blocks of B symbols, u64 stream bits, the stream (canonical Huffman, MSB first).
- d field (one FP16 scale per 32 weights): u8 mode; mode 0: the raw 16-bit values; mode 1: u32
  distinct values, the values (u16 each), their code lengths (5 bits each), an index over blocks of
  DG values, u64 stream bits, the stream.
- index: u8 form, u32 shortest block length; form 0 (idx8): one u8 per block (length - shortest,
  255 = escape), u32 escapes + (u32 block, u32 length) each; form 1 (fixed): u8 width w, w bits per
  block packed MSB first; then one u32 absolute bit offset per 32 blocks. The form is the smaller of
  the two by the size model of kq_measure.py (index_bits / index_bits_fixed).

The decoder finds every block's start from the index (superblock offset plus the lengths before it
in its superblock), never from the encoder. Code lengths are capped at CAP bits.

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
from compression import zstd

import gguf_read
from q8_measure import canonical_codes, huffman_lengths

MAGIC = b"GQZ1"
SUPER = 32  # blocks per absolute offset
DG = 64  # d values per index block
CAP = 24  # longest code; the window decoder needs CAP + 7 <= 32
CHUNK = 1 << 17  # blocks encoded or decoded at once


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


def read_fixed(buf, n, w):
    """n unsigned values of w bits, MSB first."""
    bits = np.unpackbits(np.frombuffer(buf, np.uint8))[: n * w].reshape(n, w).astype(np.int64)
    return bits @ (1 << np.arange(w - 1, -1, -1, dtype=np.int64))


def lut(lengths):
    """Window table: for each maxl-bit window (maxl = longest code), its first symbol and that code's length."""
    maxl = int(lengths.max())
    codes = canonical_codes(lengths)
    sym = np.zeros(1 << maxl, np.int64)
    ln = np.zeros(1 << maxl, np.int64)
    for s in np.nonzero(lengths)[0]:
        l = int(lengths[s])
        lo = int(codes[s]) << (maxl - l)
        hi = (int(codes[s]) + 1) << (maxl - l)
        sym[lo:hi], ln[lo:hi] = s, l
    return sym, ln, maxl


def decode_blocks(stream, nbits, starts, sizes, lengths):
    """Symbols of every block: block i starts at bit starts[i] and holds sizes[i] symbols."""
    sym_t, len_t, maxl = lut(lengths)
    data = np.frombuffer(stream + b"\0" * 8, np.uint8).astype(np.uint32)
    out = np.empty(int(sizes.sum()), np.int64)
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
            w = (data[j] << 24) | (data[j + 1] << 16) | (data[j + 2] << 8) | data[j + 3]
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


def write_index(f, bb):
    form, _ = index_choice(bb)
    mn = int(bb.min())
    f.write(struct.pack("<BI", form, mn))
    rel = bb - mn
    if form == 0:
        f.write(np.minimum(rel, 255).astype(np.uint8).tobytes())
        esc = np.nonzero(rel >= 255)[0]
        f.write(struct.pack("<I", len(esc)))
        f.write(np.stack([esc, bb[esc]], 1).astype("<u4").tobytes())
    else:
        w = max(1, int(rel.max()).bit_length())
        bw = BitWriter()
        bw.write(rel.astype(np.uint64), np.full(len(rel), w))
        f.write(struct.pack("<B", w))
        f.write(bw.getvalue())
    starts = np.cumsum(bb) - bb
    so = starts[::SUPER]
    if so.size and int(so.max()) >= 1 << 32:
        raise ValueError("stream past the u32 offsets")
    f.write(so.astype("<u4").tobytes())
    return form


def read_index(f, nb):
    """Start bit of every block, from the index alone."""
    form, mn = struct.unpack("<BI", f.read(5))
    if form == 0:
        rel = np.frombuffer(f.read(nb), np.uint8).astype(np.int64)
        (ne,) = struct.unpack("<I", f.read(4))
        esc = np.frombuffer(f.read(8 * ne), "<u4").reshape(-1, 2).astype(np.int64)
        lens = rel + mn
        lens[esc[:, 0]] = esc[:, 1]
    else:
        (w,) = struct.unpack("<B", f.read(1))
        lens = read_fixed(f.read(math.ceil(nb * w / 8)), nb, w) + mn
    so = np.frombuffer(f.read(4 * math.ceil(nb / SUPER)), "<u4").astype(np.int64)
    cs = np.cumsum(lens) - lens
    return so[np.arange(nb) // SUPER] + cs - cs[(np.arange(nb) // SUPER) * SUPER]


# ---------- one coded field ----------


def block_sizes(n, B):
    nb = math.ceil(n / B)
    s = np.full(nb, B, np.int64)
    s[-1] = n - B * (nb - 1)
    return s


def encode_field(f, sym, lengths, B, acct, key):
    """Index + stream of the symbols sym (ints) under code lengths; returns stream bits."""
    codes = canonical_codes(lengths)
    L = lengths[sym]
    sizes = block_sizes(len(sym), B)
    nb = len(sizes)
    bb = np.add.reduceat(L, np.arange(0, len(sym), B)) if len(sym) else np.zeros(0, np.int64)
    p0 = f.tell()
    acct[f"{key}_index_form"] = write_index(f, bb.astype(np.int64))
    acct[f"{key}_index_bytes"] = f.tell() - p0
    acct[f"{key}_index_model_bits"] = index_choice(bb.astype(np.int64))[1]
    bw = BitWriter()
    step = CHUNK * B
    for c0 in range(0, len(sym), step):
        bw.write(codes[sym[c0 : c0 + step]], L[c0 : c0 + step])
    data = bw.getvalue()
    f.write(struct.pack("<Q", bw.nbits))
    f.write(data)
    acct[f"{key}_stream_bits"] = bw.nbits
    acct[f"{key}_stream_bytes"] = len(data) + 8
    acct[f"{key}_blocks"] = nb
    return bw.nbits


def decode_field(f, n, lengths, B):
    sizes = block_sizes(n, B)
    starts = read_index(f, len(sizes))
    (nbits,) = struct.unpack("<Q", f.read(8))
    stream = f.read(math.ceil(nbits / 8))
    return decode_blocks(stream, nbits, starts, sizes, lengths)


def pack_lengths(lengths):
    bw = BitWriter()
    bw.write(lengths.astype(np.uint64), np.full(len(lengths), 5))
    return bw.getvalue()


# ---------- Q8_0 tensor ----------


def encode_q8(f, d, q, B, acct):
    n = q.size
    f.write(struct.pack("<Q", n))
    qs = q.reshape(-1).view(np.uint8).astype(np.int64)
    c = np.bincount(qs, minlength=256)
    ql = huffman_lengths(c, maxlen=CAP)
    acct["q_max_code"] = int(ql.max())
    f.write(pack_lengths(ql))
    acct["q_table_bytes"] = 160
    encode_field(f, qs, ql, B, acct, "q")
    # d: raw, or coded with its own index
    dv = d.view(np.uint16)
    vals, inv, cnt = np.unique(dv, return_inverse=True, return_counts=True)
    dl = huffman_lengths(cnt, maxlen=CAP)
    coded_bits = int((cnt * dl).sum())
    bb = np.add.reduceat(dl[inv], np.arange(0, len(inv), DG))
    model = coded_bits + index_choice(bb.astype(np.int64))[1] + 21 * len(vals)
    acct["d_values"], acct["d_distinct"] = len(dv), len(vals)
    if model >= 16 * len(dv):
        f.write(struct.pack("<B", 0))
        f.write(dv.astype("<u2").tobytes())
        acct["d_mode"], acct["d_raw_bytes"] = 0, 2 * len(dv)
        return
    f.write(struct.pack("<BI", 1, len(vals)))
    f.write(vals.astype("<u2").tobytes())
    f.write(pack_lengths(dl))
    acct["d_mode"] = 1
    acct["d_table_bytes"] = 5 + 2 * len(vals) + math.ceil(5 * len(vals) / 8)
    acct["d_max_code"] = int(dl.max())
    encode_field(f, inv.astype(np.int64), dl, DG, acct, "d")


def decode_q8(f, B):
    (n,) = struct.unpack("<Q", f.read(8))
    ql = read_fixed(f.read(160), 256, 5)
    q = decode_field(f, n, ql, B).astype(np.uint8)
    nd = n // 32
    (mode,) = struct.unpack("<B", f.read(1))
    if mode == 0:
        dv = np.frombuffer(f.read(2 * nd), "<u2")
    else:
        (nv,) = struct.unpack("<I", f.read(4))
        vals = np.frombuffer(f.read(2 * nv), "<u2")
        dl = read_fixed(f.read(math.ceil(5 * nv / 8)), nv, 5)
        dv = vals[decode_field(f, nd, dl, DG)]
    out = np.empty((nd, 34), np.uint8)
    out[:, :2] = dv.astype("<u2").view(np.uint8).reshape(nd, 2)
    out[:, 2:] = q.reshape(nd, 32)
    return out.tobytes()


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
        chunks.append(("q8" if t["type_name"] == "Q8_0" else "raw", t["abs_offset"], t["nbytes"], t))
        pos = t["abs_offset"] + t["nbytes"]
    if pos < size:
        chunks.append(("raw", pos, size - pos, None))
    rows, acct = [], {"file": src.split("/")[-1], "original_bytes": size, "block": B, "d_block": DG, "cap": CAP}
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
            d, q = gguf_read.q8_blocks(src, t)
            r = {"name": t["name"], "weights": int(q.size)}
            p0 = f.tell()
            f.write(struct.pack("<B", 1))
            encode_q8(f, d, q, B, r)
            r["bytes"] = f.tell() - p0
            rows.append(r)
            print(
                f"{t['name']:28s} {r['weights']:>11,d} w  {r['bytes']:>11,d} B  q form {r['q_index_form']}"
                f"  d mode {r['d_mode']}",
                flush=True,
            )
        acct["packed_bytes"] = f.tell()
    acct["raw_chunk_bytes"] = raw_total
    acct["chunks"] = len(chunks)
    acct["q8_tensors"] = len(rows)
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
            sys.exit("not a GQZ1 file")
        size, _off, B, hl = struct.unpack("<QQHI", f.read(22))
        o.write(zstd.decompress(f.read(hl)))
        (nc,) = struct.unpack("<I", f.read(4))
        for _ in range(nc):
            (kind,) = struct.unpack("<B", f.read(1))
            if kind == 0:
                (n,) = struct.unpack("<Q", f.read(8))
                o.write(f.read(n))
            else:
                o.write(decode_q8(f, B))
        if o.tell() != size:
            sys.exit(f"restored {o.tell()} bytes, expected {size}")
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

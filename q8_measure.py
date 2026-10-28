"""How much smaller can a Q8_0 GGUF get losslessly? Per Q8_0 tensor, measured on the file:

- q (the int8 values): Shannon entropy; the exact size of a Huffman code built for the
  tensor (code lengths limited to 32 bits, as DF11 and idx8 limit them); the size of an
  idx8-style index: the stream cut into blocks of 64 symbols, each block's bit length
  stored in 8 bits as (length - shortest length) with 255 as an escape, a 32-bit offset
  per 32 blocks, and 64 bits per escape (block number and length);
- d (the FP16 scales): stored as is (16 bits), their entropy, and a Huffman code on their
  high byte (sign, exponent, top 2 mantissa bits) with the low byte kept raw, and a
  Huffman code on the whole 16-bit value, its table counted as 16 + 5 bits per distinct
  value;
- whether every block has a q of +127 or -127.

Code tables are counted: 256 code lengths of 5 bits for q, 256 for the scale high byte.

Losslessness is checked by really encoding and decoding: for the tensors named in
--verify, the Huffman bitstream of q is built, and every 64-symbol block is decoded starting
from its own offset (random access, as a GPU kernel would), and compared with q. The offsets
are the encoder's cumulative block lengths: the index format (8-bit fields, escapes, 32-bit
offsets) is counted, not written or decoded; the d code is not roundtripped.

    python q8_measure.py FILE.gguf --out results/q8_measure.json [--verify NAME ...]
"""

import argparse
import heapq
import json
import math
import time

import numpy as np

import gguf_read

BLOCK = 64  # symbols per idx8 block
SUPER = 32  # blocks per 32-bit offset
MAXLEN = 32


def huffman_lengths(counts, maxlen=MAXLEN):
    """Code lengths of a Huffman code for the symbols with count > 0 (0 for the others);
    if a length exceeds maxlen, counts are flattened until none does."""
    counts = np.asarray(counts, dtype=np.int64)
    c = counts.copy()
    while True:
        items = [(int(v), i, None) for i, v in enumerate(c) if v > 0]
        if len(items) == 1:
            out = np.zeros(len(c), np.int64)
            out[items[0][1]] = 1
            return out
        heap = [(v, i, (i,)) for v, i, _ in items]
        heapq.heapify(heap)
        depth = np.zeros(len(c), np.int64)
        tie = len(c)
        while len(heap) > 1:
            a, b = heapq.heappop(heap), heapq.heappop(heap)
            for s in a[2] + b[2]:
                depth[s] += 1
            tie += 1
            heapq.heappush(heap, (a[0] + b[0], tie, a[2] + b[2]))
        if depth.max() <= maxlen:
            return depth
        c = np.where(c > 0, np.maximum(c // 2, 1), 0)  # flatten and retry


def canonical_codes(lengths):
    """Canonical Huffman codes (as ints) for the given lengths."""
    order = sorted((int(l), s) for s, l in enumerate(lengths) if l > 0)  # Python ints: no overflow
    codes = np.zeros(len(lengths), np.uint64)
    code, prev = 0, order[0][0]
    for l, s in order:
        code <<= l - prev
        codes[s] = code
        code += 1
        prev = l
    return codes


def entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def index_cost(block_bits):
    """idx8 index for per-block bit lengths: bits, escapes, shortest length."""
    nb = len(block_bits)
    minlen = int(block_bits.min())
    esc = int((block_bits - minlen >= 255).sum())
    return nb * 8 + math.ceil(nb / SUPER) * 32 + esc * 64, esc, minlen


def verify(q_sym, lengths, flip_bit=None):
    """Encode q with the canonical code, then decode every 64-symbol block starting from its
    own offset (the cumulative block lengths, not a decoded index). Returns True if every block decodes to its symbols. flip_bit corrupts one
    bit of the stream before decoding (for the test that this check can fail)."""
    lengths = np.asarray(lengths, dtype=np.int64)
    codes = canonical_codes(lengths)
    L = lengths[q_sym]
    C = codes[q_sym]
    ends = np.cumsum(L)
    starts = ends - L
    nbits = int(ends[-1])
    # Bitstream: each code written MSB first at its start position.
    stream = np.zeros((nbits + 7) // 8 + 8, np.uint8)
    maxl = int(L.max())
    for b in range(maxl):  # bit b of each code (from MSB)
        sel = L > b
        bit = ((C[sel] >> (L[sel] - 1 - b).astype(np.uint64)) & 1).astype(np.uint8)
        pos = starts[sel] + b
        np.bitwise_or.at(stream, pos >> 3, (bit << (7 - (pos & 7))).astype(np.uint8))
    if flip_bit is not None:
        stream[flip_bit >> 3] ^= np.uint8(0x80 >> (flip_bit & 7))
    # Index: offset of each 64-symbol block, from per-block lengths (what the file stores).
    nb = len(q_sym) // BLOCK
    block_bits = L[: nb * BLOCK].reshape(nb, BLOCK).sum(1)
    offsets = np.concatenate([[0], np.cumsum(block_bits)])
    # Decoder: canonical decode from the offset, symbol by symbol (all blocks in parallel).
    by_len = {}
    for s, l in enumerate(lengths):
        if l > 0:
            by_len.setdefault(int(l), {})[int(codes[s])] = s
    first = {}  # canonical: for each length, codes are contiguous
    for l, d in by_len.items():
        first[l] = (min(d), max(d), d)
    pos = offsets[:-1].copy()
    out = np.empty((nb, BLOCK), np.int64)
    bits_all = np.unpackbits(stream)
    for k in range(BLOCK):
        code = np.zeros(nb, np.uint64)
        done = np.zeros(nb, bool)
        sym = np.full(nb, -1, np.int64)
        for l in range(1, maxl + 1):
            code = (code << np.uint64(1)) | bits_all[pos + l - 1].astype(np.uint64)
            if l in first:
                lo, hi, d = first[l]
                hit = ~done & (code >= lo) & (code <= hi)
                if hit.any():
                    sym[hit] = [d.get(int(c), -1) for c in code[hit]]
                    good = hit & (sym >= 0)
                    done |= good
                    pos[good] += l
        out[:, k] = sym
    return bool(np.array_equal(out.reshape(-1), q_sym[: nb * BLOCK].astype(np.int64)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", nargs="*", default=[])
    a = ap.parse_args()
    g = gguf_read.read(a.gguf)
    rows, tot = (
        [],
        {
            "weights": 0,
            "stored_bits": 0,
            "q_entropy_bits": 0.0,
            "q_huffman_bits": 0,
            "index_bits": 0,
            "escapes": 0,
            "d_stored_bits": 0,
            "d_entropy_bits": 0.0,
            "d_highbyte_huffman_bits": 0,
            "d_full_huffman_bits": 0,
            "tables_bits": 0,
            "blocks_without_127": 0,
            "q8_blocks": 0,
        },
    )
    t0 = time.time()
    for t in g["tensors"]:
        if t["type_name"] != "Q8_0":
            continue
        d, q = gguf_read.q8_blocks(a.gguf, t)
        n = q.size
        sym = q.reshape(-1).view(np.uint8) ^ np.uint8(0x80)  # q + 128, 0..255
        cq = np.bincount(sym, minlength=256)
        lq = huffman_lengths(cq).astype(np.uint8)
        q_bits = int((cq * lq.astype(np.int64)).sum())
        nb = n // BLOCK
        block_bits = lq[sym[: nb * BLOCK]].reshape(nb, BLOCK).sum(1, dtype=np.int64)
        idx_bits, esc, minlen = index_cost(block_bits)
        dbits = d.view(np.uint16)
        cd = np.bincount(dbits, minlength=65536)
        hi = (dbits >> 8).astype(np.uint8)
        chi = np.bincount(hi, minlength=256)
        lhi = huffman_lengths(chi)
        d_hi_bits = int((chi * lhi).sum()) + 8 * len(dbits)
        ld = huffman_lengths(cd)
        d_full_bits = int((cd * ld).sum()) + 21 * int((cd > 0).sum())
        qmin, qmax = q.min(1).astype(np.int16), q.max(1).astype(np.int16)
        no127 = int((np.maximum(-qmin, qmax) != 127).sum())
        r = {
            "name": t["name"],
            "weights": n,
            "stored_bits": 8 * t["nbytes"],
            "q_entropy_bits_per_weight": entropy(cq),
            "q_huffman_bits_per_weight": q_bits / n,
            "q_max_code_length": int(lq.max()),
            "index_bits_per_weight": idx_bits / n,
            "escapes": esc,
            "block_bits_min": minlen,
            "block_bits_max": int(block_bits.max()),
            "d_entropy_bits_per_scale": entropy(cd),
            "d_distinct": int((cd > 0).sum()),
            "d_highbyte_huffman_bits_per_scale": d_hi_bits / len(dbits),
            "d_full_huffman_bits_per_scale": d_full_bits / len(dbits),
            "q8_blocks": len(dbits),
            "blocks_without_127": no127,
        }
        if t["name"] in a.verify:
            r["verified_lossless"] = verify(sym, lq)
        rows.append(r)
        tot["weights"] += n
        tot["stored_bits"] += 8 * t["nbytes"]
        tot["q_entropy_bits"] += entropy(cq) * n
        tot["q_huffman_bits"] += q_bits
        tot["index_bits"] += idx_bits
        tot["escapes"] += esc
        tot["d_stored_bits"] += 16 * len(dbits)
        tot["d_entropy_bits"] += entropy(cd) * len(dbits)
        tot["d_highbyte_huffman_bits"] += d_hi_bits
        tot["d_full_huffman_bits"] += d_full_bits
        tot["tables_bits"] += 2 * 256 * 5
        tot["blocks_without_127"] += no127
        tot["q8_blocks"] += len(dbits)
        print(
            f"{t['name']:28s} {n:>12,d}  H(q) {r['q_entropy_bits_per_weight']:.3f}  huff {r['q_huffman_bits_per_weight']:.3f}"
            f"  idx {r['index_bits_per_weight']:.3f} esc {esc}  d: H {r['d_entropy_bits_per_scale']:.2f}"
            f" hi-huff {r['d_highbyte_huffman_bits_per_scale']:.2f} full-huff {r['d_full_huffman_bits_per_scale']:.2f}  no127 {no127}"
            + (f"  verified {r['verified_lossless']}" if "verified_lossless" in r else ""),
            flush=True,
        )
    W = tot["weights"]
    d_best = min(tot["d_highbyte_huffman_bits"], tot["d_full_huffman_bits"])
    new_bits = tot["q_huffman_bits"] + tot["index_bits"] + d_best + tot["tables_bits"]
    s = {
        "file": a.gguf.split("/")[-1],
        "q8_tensors": len(rows),
        "weights": W,
        "stored_bits_per_weight": tot["stored_bits"] / W,
        "q_entropy_bits_per_weight": tot["q_entropy_bits"] / W,
        "q_huffman_bits_per_weight": tot["q_huffman_bits"] / W,
        "index_bits_per_weight": tot["index_bits"] / W,
        "escapes": tot["escapes"],
        "d_entropy_bits_per_weight": tot["d_entropy_bits"] / W,
        "d_highbyte_huffman_bits_per_weight": tot["d_highbyte_huffman_bits"] / W,
        "d_full_huffman_bits_per_weight": tot["d_full_huffman_bits"] / W,
        "d_scheme_used": "highbyte" if d_best == tot["d_highbyte_huffman_bits"] else "full",
        "tables_bits_per_weight": tot["tables_bits"] / W,
        "compressed_bits_per_weight": new_bits / W,
        "compressed_over_stored": new_bits / tot["stored_bits"],
        "q8_bytes_stored": tot["stored_bits"] // 8,
        "q8_bytes_compressed": math.ceil(new_bits / 8),
        "blocks_without_127": tot["blocks_without_127"],
        "q8_blocks": tot["q8_blocks"],
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(s, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": s, "tensors": rows}, f, indent=1)


if __name__ == "__main__":
    main()

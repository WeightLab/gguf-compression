"""Ternary weights as a zero mask plus a sign stream (IDEAS.md, 2026-10-22), per TQ2_0 tensor.

Scheme "split": one mask bit per weight (1 = non-zero), one sign bit per non-zero (1 = +1),
packed densely, and per block of B weights the offset of its first sign relative to the
superblock (SUPER blocks share a 32-bit absolute offset), w = bit_length(B * SUPER) bits.
Fixed width, no code table: a block decodes from its offset alone, the sign of weight i being
sign bit popcount(mask bits before i in the block). Measured per tensor:

- the split scheme's bits (mask + signs + offsets) for B in BLOCKS;
- the mask bytes (8 mask bits each, 256 symbols): entropy, a per-tensor Huffman code with its
  table (5 bits per symbol) and the idx8-style index over blocks of 64 and 256 mask bytes
  (kq_measure.index_bits / index_bits_fixed), i.e. the "idx8 on the mask file" variant;
- the sign bytes, the same way (the "idx8 on the sign file" variant);
- for --verify tensors, the roundtrip: the split streams are built and every block of 256
  weights decoded from its own absolute sign offset (computed by the encoder; the relative
  offsets counted above are not written), then compared with the trits; the coded-both
  variant (summarize) is counted, not encoded; --mutant flips one sign
  bit of the stream before decoding, to show the check can fail (NORMS 5.1).

    python ternary_split.py FILE.gguf --out results/ternary/split.json [--verify NAME ...] [--mutant]
"""

import argparse
import json
import math
import time

import numpy as np

import gguf_read
import kquants
from kq_measure import index_bits, index_bits_fixed
from q8_measure import SUPER, entropy, huffman_lengths

BLOCKS = (256, 1024)
MASK_BLOCKS = (32, 64, 256)  # mask bytes per index block: 256, 512, 2048 weights
ZERO = 1  # TQ2_0 code of weight 0 (codes 0, 1, 2 = -1, 0, +1)


def split(q):
    """mask (uint8 0/1 per weight), signs (uint8 0/1 per non-zero, in order)."""
    mask = (q != ZERO).astype(np.uint8)
    signs = (q[mask == 1] == 2).astype(np.uint8)
    return mask, signs


def offsets_bits(mask, B):
    """Bits of the per-block sign offsets for blocks of B weights (relative, w bits each)
    plus one 32-bit absolute offset per SUPER blocks; a short last block counts as a block."""
    nb = math.ceil(mask.size / B)
    w = (B * SUPER).bit_length()
    return nb * w + math.ceil(nb / SUPER) * 32, w


def bytes_code(bits):
    """Bits of a 0/1 array packed 8 per byte: entropy bits, Huffman bits with table, counts,
    lengths, the packed bytes."""
    packed = np.packbits(bits)  # MSB first; the last byte is padded with zeros
    c = np.bincount(packed, minlength=256)
    lengths = huffman_lengths(c)
    return (
        entropy(c) * packed.size,
        int((c * lengths).sum()) + 5 * 256,
        c,
        lengths,
        packed,
    )


def indexed(lengths, packed, nbytes_block):
    """Index sizes (idx8 8-bit field, fixed width) over blocks of nbytes_block coded bytes."""
    per = lengths[packed].astype(np.int64)
    pad = -per.size % nbytes_block
    bb = np.concatenate([per, np.zeros(pad, np.int64)]).reshape(-1, nbytes_block).sum(1)
    b8, esc = index_bits(bb)
    bf, w = index_bits_fixed(bb)
    return {"idx8_bits": b8, "idx8_escapes": esc, "fixed_bits": bf, "fixed_width": w}


def encode_split(q, B):
    """The split streams of a tensor: mask bytes, sign bytes, per-block absolute sign offsets."""
    mask, signs = split(q)
    nb = math.ceil(mask.size / B)
    pad = -mask.size % B
    counts = (
        np.concatenate([mask, np.zeros(pad, np.uint8)])
        .reshape(nb, B)
        .sum(1, dtype=np.int64)
    )
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return np.packbits(mask), np.packbits(signs), offsets


def decode_block(mask_bytes, sign_bytes, offset, start, B, n):
    """Weights [start, start + B) of a tensor of n weights from the streams and the block's
    sign offset alone: codes 0, 1, 2."""
    end = min(start + B, n)
    m = np.unpackbits(mask_bytes[start // 8 : math.ceil(end / 8)])[start % 8 :][
        : end - start
    ]
    k = int(m.sum())
    s = np.unpackbits(sign_bytes[offset // 8 : math.ceil((offset + k) / 8)])[
        offset % 8 :
    ][:k]
    pos = np.cumsum(m) - 1  # popcount of the mask bits before each weight
    out = np.full(end - start, ZERO, np.uint8)
    nz = m == 1
    out[nz] = np.where(s[pos[nz]] == 1, 2, 0)
    return out


def verify(q, B=256, flip_sign_bit=None):
    """Encode, decode every block from its offset alone, compare. flip_sign_bit corrupts one
    bit of the sign stream first (so that this check can be seen to fail)."""
    mask_bytes, sign_bytes, offsets = encode_split(q, B)
    if flip_sign_bit is not None:
        sign_bytes = sign_bytes.copy()
        flip_sign_bit %= 8 * sign_bytes.size  # inside the stream even for small tensors
        sign_bytes[flip_sign_bit // 8] ^= np.uint8(0x80 >> (flip_sign_bit % 8))
    n = q.size
    for b, off in enumerate(offsets):
        start = b * B
        if not np.array_equal(
            decode_block(mask_bytes, sign_bytes, int(off), start, B, n),
            q[start : start + B],
        ):
            return False
    return True


def measure(q, verify_it, mutant):
    n = q.size
    mask, signs = split(q)
    r = {
        "weights": n,
        "stored_bits": 2 * n + 16 * (n // 256),
        "zeros": int(n - signs.size),
        "plus": int(signs.sum()),
    }
    p0 = r["zeros"] / n
    hb = lambda p: (
        0.0 if p in (0.0, 1.0) else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
    )
    r["trit_entropy_bits"] = n * (hb(p0) + (1 - p0) * hb(r["plus"] / signs.size))
    r["mask_entropy_bits"] = n * hb(p0)
    r["raw_bits"] = n + signs.size  # mask + packed signs, no offsets
    r["p1_definition_bits"] = r["raw_bits"] + 16 * math.ceil(
        n / 256
    )  # as IDEAS.md P1 wrote it
    for B in BLOCKS:
        ob, w = offsets_bits(mask, B)
        r[f"split{B}_bits"], r[f"split{B}_offset_width"] = r["raw_bits"] + ob, w
    for name, bits in (("mask", mask), ("sign", signs)):
        e, h, _c, lengths, packed = bytes_code(bits)
        r[f"{name}_bytes"] = int(packed.size)
        r[f"{name}_bytes_entropy_bits"] = e
        r[f"{name}_bytes_huffman_bits"] = h
        for nbb in MASK_BLOCKS:
            for k, v in indexed(lengths, packed, nbb).items():
                r[f"{name}_index{nbb}_{k}"] = v
    if verify_it:
        r["verified_lossless"] = verify(q)
        if mutant:
            r["mutant_sign_bit_flipped_detected"] = not verify(q, flip_sign_bit=12345)
    return r


def summarize(rows):
    n = sum(r["weights"] for r in rows)
    s = {
        "tensors": len(rows),
        "weights": n,
        "zeros_share": sum(r["zeros"] for r in rows) / n,
    }
    tot = lambda k: sum(r[k] for r in rows)
    s["stored_bits_per_weight"] = tot("stored_bits") / n
    s["trit_entropy_bits_per_weight"] = tot("trit_entropy_bits") / n
    s["raw_bits_per_weight"] = tot("raw_bits") / n
    s["p1_definition_bits_per_weight"] = tot("p1_definition_bits") / n
    for B in BLOCKS:
        s[f"split{B}_bits_per_weight"] = tot(f"split{B}_bits") / n
    for name in ("mask", "sign"):
        nb = tot(f"{name}_bytes") * 8
        s[f"{name}_entropy_bits_per_bit"] = tot(f"{name}_bytes_entropy_bits") / nb
        s[f"{name}_huffman_bits_per_bit"] = tot(f"{name}_bytes_huffman_bits") / nb
        for nbb in MASK_BLOCKS:
            best = sum(
                min(
                    r[f"{name}_index{nbb}_idx8_bits"],
                    r[f"{name}_index{nbb}_fixed_bits"],
                )
                for r in rows
            )
            s[f"{name}_huffman_index{nbb}_bits_per_bit"] = (
                tot(f"{name}_bytes_huffman_bits") + best
            ) / nb
            s[f"{name}_index{nbb}_escapes"] = tot(f"{name}_index{nbb}_idx8_escapes")
    # the full "idx8 on both files" scheme: coded mask + coded signs (or raw when smaller) + index + split offsets
    for nbb in MASK_BLOCKS:
        bits = 0
        for r in rows:
            for name in ("mask", "sign"):
                coded = r[f"{name}_bytes_huffman_bits"] + min(
                    r[f"{name}_index{nbb}_idx8_bits"],
                    r[f"{name}_index{nbb}_fixed_bits"],
                )
                bits += min(coded, 8 * r[f"{name}_bytes"])
            bits += r["split1024_bits"] - r["raw_bits"]
        s[f"coded_both_index{nbb}_bits_per_weight"] = bits / n
    s["verified"] = {
        r["name"]: r["verified_lossless"] for r in rows if "verified_lossless" in r
    }
    s["mutant_detected"] = {
        r["name"]: r["mutant_sign_bit_flipped_detected"]
        for r in rows
        if "mutant_sign_bit_flipped_detected" in r
    }
    return s


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("gguf")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify", nargs="*", default=[])
    ap.add_argument("--mutant", action="store_true")
    a = ap.parse_args()
    g = gguf_read.read(a.gguf)
    t0 = time.time()
    rows = []
    for t in g["tensors"]:
        if t["type_name"] != "TQ2_0":
            continue
        raw, f = kquants.read_tensor(a.gguf, t)
        del raw
        q = f["q"].reshape(-1)
        r = {"name": t["name"], **measure(q, t["name"] in a.verify, a.mutant)}
        del f, q
        rows.append(r)
        w = r["weights"]
        print(
            f"{t['name']:28s} {w:>10,d}  p0 {r['zeros'] / w:.4f}  H {r['trit_entropy_bits'] / w:.4f}"
            f"  raw {r['raw_bits'] / w:.4f}  split256 {r['split256_bits'] / w:.4f}"
            f"  mask huff {r['mask_bytes_huffman_bits'] / (8 * r['mask_bytes']):.4f}"
            f"  sign huff {r['sign_bytes_huffman_bits'] / (8 * r['sign_bytes']):.4f}"
            + (
                f"  verified {r['verified_lossless']}"
                if "verified_lossless" in r
                else ""
            )
            + (
                f"  mutant detected {r['mutant_sign_bit_flipped_detected']}"
                if "mutant_sign_bit_flipped_detected" in r
                else ""
            ),
            flush=True,
        )
    summary = {"file": a.gguf.split("/")[-1], **summarize(rows)}
    summary["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(summary, indent=1))
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "tensors": rows}, f, indent=1)


if __name__ == "__main__":
    main()

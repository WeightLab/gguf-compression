"""Bits per value of F16 or BF16 tensors: whole value and splits, all from one 65,536-bin histogram read in chunks.

Replaces a first version that widened every field to int64 (10.5 GB for this tensor; the job was killed by the kernel
OOM killer on 2026-11-04). Usage: f16_split.py FILE.gguf F16|BF16
"""

import sys

import numpy as np

import gguf_read as g


def entropy(counts):
    n = counts.sum()
    p = counts[counts > 0] / n
    return float(-(p * np.log2(p)).sum())


def histogram(path, tensor, chunk=1 << 24):
    h = np.zeros(65536, np.int64)
    n = tensor["nbytes"] // 2
    for start in range(0, n, chunk):
        count = min(chunk, n - start)
        v = np.fromfile(path, "<u2", count=count, offset=tensor["abs_offset"] + 2 * start)
        assert v.size == count
        h += np.bincount(v, minlength=65536)
    return h


def marginal(h, key, size):
    out = np.zeros(size, np.int64)
    np.add.at(out, key(np.arange(65536)), h)
    return out


FIELDS = {
    # type: (first field, its size, second field, exponent, exponent size, raw bits beside the exponent)
    "F16": (
        lambda v: ((v >> 10) & 0x1F) << 3 | (v & 7),
        256,
        lambda v: (v >> 15) << 7 | ((v >> 3) & 0x7F),
        lambda v: (v >> 10) & 0x1F,
        32,
        11,
    ),
    "BF16": (lambda v: (v >> 7) & 0xFF, 256, lambda v: (v >> 15) << 7 | (v & 0x7F), lambda v: (v >> 7) & 0xFF, 256, 8),
}


def bits(h, typ):
    """Bits per value from a histogram of the 16-bit values: whole, first field, second field, exponent, raw bits."""
    first, n1, second, exponent, n_e, raw = FIELDS[typ]
    return (
        entropy(h),
        entropy(marginal(h, first, n1)),
        entropy(marginal(h, second, 256)),
        entropy(marginal(h, exponent, n_e)),
        raw,
    )


def report(path, typ):
    ts = [t for t in g.read(path)["tensors"] if t["type_name"] == typ]
    total = np.zeros(65536, np.int64)
    for t in ts:
        total += histogram(path, t)
    whole, q, sm, e, raw = bits(total, typ)
    print(
        f"{path.split('/')[-1]} {typ}: {len(ts)} tensors, {int(total.sum()):,} values (one histogram over all of them)"
    )
    print(f"  whole value {whole:.4f} bits")
    print(f"  split: first field {q:.4f} + sign and high mantissa {sm:.4f} = {q + sm:.4f}")
    print(f"  split with the second field raw: {q:.4f} + 8 = {q + 8:.4f}")
    print(f"  DF11 style: exponent {e:.4f} + {raw} raw = {e + raw:.4f}")


if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2])
